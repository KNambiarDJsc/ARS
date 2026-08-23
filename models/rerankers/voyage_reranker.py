"""Voyage `rerank-2` adapter.

The no-torch alternative to `CrossEncoderReranker`, behind the same
interface. Useful where the deployment would rather spend an API call than
carry a local model, and where Voyage is already the embedding provider so
no new vendor relationship is involved.

`method.txt` requires that no Chinese-origin reranker be *mandatory*, and
that the interface accommodate future late-interaction and multi-vector
rerankers. Both hold: this is one of two interchangeable implementations,
and neither is baked into any caller.
"""

from __future__ import annotations

import httpx

from core.config import Settings, get_settings
from core.exceptions import ConfigurationError, ProviderError
from core.schemas.evidence import EvidenceCandidate
from models.rerankers.base import Reranker


class VoyageReranker(Reranker):
    def __init__(
        self,
        settings: Settings | None = None,
        *,
        model: str | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self.model = model or self._settings.voyage_rerank_model
        self.name = f"voyage:{self.model}"
        self._client = client

        if not self._settings.voyage_api_key:
            raise ConfigurationError(
                "RERANKER_PROVIDER=voyage requires VOYAGE_API_KEY. Set it, or use "
                "RERANKER_PROVIDER=cross_encoder for a local model, or "
                "RERANKER_PROVIDER=none."
            )

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url=self._settings.voyage_api_base,
                headers={
                    "Authorization": f"Bearer {self._settings.voyage_api_key}",
                    "Content-Type": "application/json",
                },
                timeout=httpx.Timeout(30.0),
            )
        return self._client

    async def rerank(
        self, query: str, candidates: list[EvidenceCandidate], top_k: int
    ) -> list[EvidenceCandidate]:
        if not candidates:
            return []

        payload = {
            "model": self.model,
            "query": query,
            "documents": [candidate.content for candidate in candidates],
            "top_k": min(top_k, len(candidates)),
        }

        try:
            response = await self._get_client().post("/rerank", json=payload)
        except httpx.HTTPError as exc:
            raise ProviderError(f"Voyage rerank request failed: {exc}") from exc

        if response.status_code != 200:
            raise ProviderError(
                f"Voyage rerank failed: {response.status_code} {response.text[:400]}"
            )

        try:
            rows = response.json()["data"]
        except (KeyError, TypeError, ValueError) as exc:
            raise ProviderError("unexpected Voyage rerank response shape") from exc

        reranked: list[EvidenceCandidate] = []
        for row in rows:
            try:
                position = int(row["index"])
                score = float(row["relevance_score"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ProviderError(f"unexpected Voyage rerank row: {row!r}") from exc
            if not 0 <= position < len(candidates):
                raise ProviderError(
                    f"Voyage rerank returned index {position} for {len(candidates)} candidates"
                )
            reranked.append(candidates[position].model_copy(update={"score": score}))

        return reranked[:top_k]

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None
