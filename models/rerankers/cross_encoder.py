"""Local cross-encoder reranker.

`method.txt` names `CrossEncoderReranker` as the initial `Reranker`
implementation, so this is the default.

Why a cross-encoder beats the retrieval score it replaces: bi-encoders
(what dense retrieval uses) embed query and document *separately*, so the
model never sees them together and cannot notice that a passage mentioning
"latency" is about network latency rather than the storage latency asked
about. A cross-encoder scores the pair jointly. It is far too slow to run
over a corpus, which is exactly why it runs over a shortlist of thirty and
never over the index (`method.txt`: "Never rerank the entire corpus").

Model choice: `cross-encoder/ms-marco-MiniLM-L6-v2`, from the UKP/TU
Darmstadt Sentence-Transformers project. The obvious alternative,
`BAAI/bge-reranker-*`, is excluded on the same origin grounds that rules 13
and 14 of `method.txt` apply to embeddings.

`sentence-transformers` is an optional extra. When it is absent this class
raises at construction, and the pipeline records reranking as skipped
rather than passing fusion order off as reranked output.
"""

from __future__ import annotations

import asyncio
from typing import Any

from core.config import Settings, get_settings
from core.exceptions import ConfigurationError, ProviderError
from core.schemas.evidence import EvidenceCandidate
from models.rerankers.base import Reranker


class CrossEncoderReranker(Reranker):
    def __init__(self, settings: Settings | None = None, *, model: str | None = None) -> None:
        settings = settings or get_settings()
        self.model = model or settings.reranker_model
        self.name = f"cross_encoder:{self.model}"
        self._encoder: Any | None = None

    def _load(self) -> Any:
        if self._encoder is not None:
            return self._encoder
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise ConfigurationError(
                "RERANKER_PROVIDER=cross_encoder needs sentence-transformers. "
                'Install it with `uv pip install -e ".[rerank]"`, or set '
                "RERANKER_PROVIDER=voyage to rerank over the API, or "
                "RERANKER_PROVIDER=none to run without reranking."
            ) from exc
        self._encoder = CrossEncoder(self.model)
        return self._encoder

    async def rerank(
        self, query: str, candidates: list[EvidenceCandidate], top_k: int
    ) -> list[EvidenceCandidate]:
        if not candidates:
            return []

        try:
            # Off the event loop: scoring thirty pairs is hundreds of
            # milliseconds of blocking compute, and this runs inside a
            # request that has other work to finish.
            scores = await asyncio.to_thread(
                self._score, query, [candidate.content for candidate in candidates]
            )
        except ConfigurationError:
            raise
        except Exception as exc:
            raise ProviderError(f"cross-encoder reranking failed: {exc}") from exc

        reranked = sorted(
            zip(candidates, scores, strict=True),
            key=lambda row: (-row[1], row[0].chunk_id),
        )
        return [
            candidate.model_copy(update={"score": float(score)})
            for candidate, score in reranked[:top_k]
        ]

    def _score(self, query: str, documents: list[str]) -> list[float]:
        encoder = self._load()
        return [float(score) for score in encoder.predict([(query, doc) for doc in documents])]
