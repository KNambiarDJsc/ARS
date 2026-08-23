"""Anthropic Messages API adapter.

Plain `httpx` against `POST /v1/messages` rather than the `anthropic` SDK.
The SDK depends on `httpx2`, this repo depends on `httpx`, and importing
one call site is not worth resolving two HTTP stacks into one environment —
see `docs/decisions/006-phase-1-stack.md`, decision 1.

Note what this adapter does not expose: tools, function calling, or any
other way for a model response to cause an action. That is not an
oversight. `LLMProvider.generate` returns text; anything the system *does*
goes through the Policy Engine and Action Gate (Phase 5), never straight
out of a provider response.
"""

from __future__ import annotations

import asyncio
from typing import Any

import httpx

from core.config import Settings, get_settings
from core.exceptions import ConfigurationError, ProviderError
from core.telemetry import get_logger
from models.llm.base import LLMProvider

logger = get_logger(__name__)

_DEFAULT_BASE_URL = "https://api.anthropic.com/v1"
_API_VERSION = "2023-06-01"
_MAX_ATTEMPTS = 3
_BACKOFF_BASE_SECONDS = 0.75


class AnthropicLLMProvider(LLMProvider):
    name = "anthropic"

    def __init__(
        self, settings: Settings | None = None, *, client: httpx.AsyncClient | None = None
    ) -> None:
        self._settings = settings or get_settings()
        self.model = self._settings.resolved_llm_model
        self._client = client

        if not self._settings.llm_api_key:
            raise ConfigurationError(
                "LLM_PROVIDER=anthropic requires LLM_API_KEY. Set it, or set "
                "LLM_PROVIDER=extractive to answer from evidence spans with no "
                "network call."
            )

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url=self._settings.llm_base_url or _DEFAULT_BASE_URL,
                headers={
                    "x-api-key": self._settings.llm_api_key or "",
                    "anthropic-version": _API_VERSION,
                    "content-type": "application/json",
                },
                timeout=httpx.Timeout(self._settings.llm_timeout_ms / 1000.0),
            )
        return self._client

    async def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        **kwargs: Any,
    ) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
        }

        last_error: Exception | None = None
        for attempt in range(_MAX_ATTEMPTS):
            try:
                response = await self._get_client().post("/messages", json=payload)
            except httpx.HTTPError as exc:
                last_error = exc
            else:
                if response.status_code == 200:
                    return _extract_text(response.json())
                if response.status_code not in (429, 500, 502, 503, 504, 529):
                    raise ProviderError(
                        f"Anthropic generation failed: {response.status_code} {response.text[:400]}"
                    )
                last_error = ProviderError(f"Anthropic transient failure: {response.status_code}")

            if attempt < _MAX_ATTEMPTS - 1:
                delay = _BACKOFF_BASE_SECONDS * (2**attempt)
                logger.warning(
                    "arip.llm.anthropic.retry",
                    attempt=attempt + 1,
                    delay_seconds=delay,
                    error=str(last_error),
                )
                await asyncio.sleep(delay)

        raise ProviderError(
            f"Anthropic generation failed after {_MAX_ATTEMPTS} attempts: {last_error}"
        )

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None


def _extract_text(body: dict[str, Any]) -> str:
    blocks = body.get("content")
    if not isinstance(blocks, list):
        raise ProviderError("unexpected Anthropic response: no content blocks")
    text = "".join(
        block.get("text", "")
        for block in blocks
        if isinstance(block, dict) and block.get("type") == "text"
    )
    if not text.strip():
        raise ProviderError(f"Anthropic returned no text (stop_reason={body.get('stop_reason')!r})")
    return text
