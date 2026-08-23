"""OpenAI-compatible Chat Completions adapter.

Covers OpenAI itself and every server that speaks the same shape — vLLM,
llama.cpp's server, Ollama, LM Studio, OpenRouter, Together. That breadth
is the reason this adapter exists at all: `method.txt` requires local vLLM
to be a first-class option, and one wire format buys all of them.

`LLM_BASE_URL` is therefore required for anything other than OpenAI, and it
is the only thing that changes between them.
"""

from __future__ import annotations

import asyncio
from typing import Any

import httpx

from core.config import Settings, get_settings
from core.exceptions import ProviderError
from core.telemetry import get_logger
from models.llm.base import LLMProvider

logger = get_logger(__name__)

_DEFAULT_BASE_URL = "https://api.openai.com/v1"
_MAX_ATTEMPTS = 3
_BACKOFF_BASE_SECONDS = 0.75


class OpenAICompatibleLLMProvider(LLMProvider):
    name = "openai_compatible"

    def __init__(
        self, settings: Settings | None = None, *, client: httpx.AsyncClient | None = None
    ) -> None:
        self._settings = settings or get_settings()
        self.model = self._settings.resolved_llm_model
        self._client = client
        # No key check: a local vLLM or llama.cpp server accepts requests
        # without one, and demanding a key would rule out exactly the
        # local-first deployment this adapter is for.

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            headers = {"content-type": "application/json"}
            if self._settings.llm_api_key:
                headers["authorization"] = f"Bearer {self._settings.llm_api_key}"
            self._client = httpx.AsyncClient(
                base_url=self._settings.llm_base_url or _DEFAULT_BASE_URL,
                headers=headers,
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
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }

        last_error: Exception | None = None
        for attempt in range(_MAX_ATTEMPTS):
            try:
                response = await self._get_client().post("/chat/completions", json=payload)
            except httpx.HTTPError as exc:
                last_error = exc
            else:
                if response.status_code == 200:
                    return _extract_text(response.json())
                if response.status_code not in (429, 500, 502, 503, 504):
                    raise ProviderError(
                        f"chat completion failed: {response.status_code} {response.text[:400]}"
                    )
                last_error = ProviderError(f"transient failure: {response.status_code}")

            if attempt < _MAX_ATTEMPTS - 1:
                delay = _BACKOFF_BASE_SECONDS * (2**attempt)
                logger.warning(
                    "arip.llm.openai_compatible.retry",
                    attempt=attempt + 1,
                    delay_seconds=delay,
                    error=str(last_error),
                )
                await asyncio.sleep(delay)

        raise ProviderError(f"chat completion failed after {_MAX_ATTEMPTS} attempts: {last_error}")

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None


def _extract_text(body: dict[str, Any]) -> str:
    try:
        text = body["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ProviderError("unexpected chat completion response shape") from exc
    if not isinstance(text, str) or not text.strip():
        raise ProviderError("chat completion returned no text")
    return text
