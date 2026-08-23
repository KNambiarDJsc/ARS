"""Voyage AI embedding adapters.

Talks to the documented REST endpoint over `httpx` rather than the
`voyageai` SDK — see `docs/decisions/006-phase-1-stack.md`, decision 1.

`input_type` is not cosmetic. Voyage embeds documents and queries into the
same space but with different instructions, and getting it backwards
degrades retrieval quietly rather than loudly. The interface makes it a
required argument for exactly that reason.
"""

from __future__ import annotations

import asyncio
from typing import Any, Literal

import httpx

from core.config import Settings, get_settings
from core.exceptions import ConfigurationError, ProviderError
from core.telemetry import get_logger
from models.embeddings.base import EmbeddingProvider

logger = get_logger(__name__)

# Voyage caps a single request; batching is ours to do. Conservative on
# purpose — a 429 costs more than an extra round trip.
_MAX_BATCH = 96
_MAX_ATTEMPTS = 4
_BACKOFF_BASE_SECONDS = 0.5


class VoyageEmbeddingProvider(EmbeddingProvider):
    """Generic Voyage adapter; model and dimension come from settings.

    The named subclasses below exist because `method.txt` names them, and
    because pinning a model in a class is the honest way to record which
    model an index generation was built with.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        model: str | None = None,
        dimension: int | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self.model = model or self._settings.voyage_embedding_model
        self.dimension = dimension or self._settings.voyage_embedding_dimension
        self.name = f"voyage:{self.model}"
        self._client = client

        if not self._settings.voyage_api_key:
            raise ConfigurationError(
                "EMBEDDING_PROVIDER=voyage requires VOYAGE_API_KEY. Set it, or set "
                "EMBEDDING_PROVIDER=hashing for an offline run. It is not defaulted "
                "because an index built with the wrong embedder is indistinguishable "
                "from a correct one until retrieval quality is measured."
            )

    @property
    def version(self) -> str:
        """Recorded on every chunk. Changing model or dimension must
        invalidate the index, so both belong in the version string."""

        return f"voyage/{self.model}/{self.dimension}"

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url=self._settings.voyage_api_base,
                headers={
                    "Authorization": f"Bearer {self._settings.voyage_api_key}",
                    "Content-Type": "application/json",
                },
                timeout=httpx.Timeout(60.0),
            )
        return self._client

    async def embed(
        self, texts: list[str], input_type: Literal["document", "query"]
    ) -> list[list[float]]:
        if not texts:
            return []

        vectors: list[list[float]] = []
        for start in range(0, len(texts), _MAX_BATCH):
            batch = texts[start : start + _MAX_BATCH]
            vectors.extend(await self._embed_batch(batch, input_type))

        if len(vectors) != len(texts):
            raise ProviderError(
                f"Voyage returned {len(vectors)} embeddings for {len(texts)} inputs"
            )
        return vectors

    async def _embed_batch(
        self, batch: list[str], input_type: Literal["document", "query"]
    ) -> list[list[float]]:
        payload: dict[str, Any] = {
            "model": self.model,
            "input": batch,
            "input_type": input_type,
            "output_dimension": self.dimension,
        }

        last_error: Exception | None = None
        for attempt in range(_MAX_ATTEMPTS):
            try:
                response = await self._get_client().post("/embeddings", json=payload)
            except httpx.HTTPError as exc:
                last_error = exc
            else:
                if response.status_code == 200:
                    return self._parse(response.json(), expected=len(batch))
                if response.status_code not in (429, 500, 502, 503, 504):
                    raise ProviderError(
                        f"Voyage embeddings failed: {response.status_code} {response.text[:400]}"
                    )
                last_error = ProviderError(
                    f"Voyage embeddings transient failure: {response.status_code}"
                )

            if attempt < _MAX_ATTEMPTS - 1:
                delay = _BACKOFF_BASE_SECONDS * (2**attempt)
                logger.warning(
                    "arip.embeddings.voyage.retry",
                    attempt=attempt + 1,
                    delay_seconds=delay,
                    error=str(last_error),
                )
                await asyncio.sleep(delay)

        raise ProviderError(
            f"Voyage embeddings failed after {_MAX_ATTEMPTS} attempts: {last_error}"
        )

    def _parse(self, body: dict[str, Any], expected: int) -> list[list[float]]:
        try:
            rows = body["data"]
        except (KeyError, TypeError) as exc:
            raise ProviderError(f"unexpected Voyage response shape: {body!r:.400}") from exc

        # Voyage returns an `index` per row; sorting by it rather than
        # trusting list order keeps chunk-to-vector alignment correct even
        # if that ever changes. Misalignment here would be silent and total.
        try:
            ordered = sorted(rows, key=lambda row: row["index"])
            vectors = [[float(value) for value in row["embedding"]] for row in ordered]
        except (KeyError, TypeError, ValueError) as exc:
            raise ProviderError(f"unexpected Voyage row shape: {rows!r:.400}") from exc

        if len(vectors) != expected:
            raise ProviderError(
                f"Voyage returned {len(vectors)} embeddings for a batch of {expected}"
            )
        for vector in vectors:
            if len(vector) != self.dimension:
                raise ProviderError(
                    f"Voyage returned dimension {len(vector)}, expected {self.dimension}"
                )
        return vectors

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None


class Voyage4LargeEmbeddingProvider(VoyageEmbeddingProvider):
    def __init__(self, settings: Settings | None = None, **kwargs: Any) -> None:
        kwargs.setdefault("model", "voyage-4-large")
        super().__init__(settings, **kwargs)


class Voyage4EmbeddingProvider(VoyageEmbeddingProvider):
    def __init__(self, settings: Settings | None = None, **kwargs: Any) -> None:
        kwargs.setdefault("model", "voyage-4")
        super().__init__(settings, **kwargs)


class Voyage4LiteEmbeddingProvider(VoyageEmbeddingProvider):
    def __init__(self, settings: Settings | None = None, **kwargs: Any) -> None:
        kwargs.setdefault("model", "voyage-4-lite")
        super().__init__(settings, **kwargs)
