"""Dense (vector) retrieval branch.

Embeds the query, searches the vector store, and hydrates the winning chunk
IDs from the canonical `chunks` table.

The vector payload deliberately carries only what filtering needs —
tenant, workspace, document — and not the chunk text. Storing content in
both places would create a second source of truth that drifts silently: a
re-ingest updates the table, and every stale vector keeps serving the old
text under the right ID. The index is a projection; the table is the truth.

`input_type="query"` is not interchangeable with `"document"`. Voyage
embeds them with different instructions, and swapping them costs retrieval
quality without producing an error anywhere.
"""

from __future__ import annotations

import time

from sqlalchemy.orm import Session

from core.config import Settings, get_settings
from core.schemas.enums import RetrievalMethod
from core.schemas.evidence import EvidenceCandidate
from core.schemas.retrieval import RetrievalQuery, RetrievalResult
from models.embeddings.base import EmbeddingProvider
from retrieval.interfaces.retriever import Retriever
from storage.database import repositories
from storage.vector.base import VectorStore


def payload_for(chunk_id: str, document_id: str, tenant_id: str, workspace_id: str | None) -> dict:
    """The payload written alongside each vector at ingest time."""

    return {
        "chunk_id": chunk_id,
        "document_id": document_id,
        "tenant_id": tenant_id,
        "workspace_id": workspace_id or "",
    }


class DenseRetriever(Retriever):
    method = RetrievalMethod.DENSE

    def __init__(
        self,
        session: Session,
        embeddings: EmbeddingProvider,
        vector_store: VectorStore,
        settings: Settings | None = None,
        *,
        query_vector: list[float] | None = None,
    ) -> None:
        self._session = session
        self._embeddings = embeddings
        self._vector_store = vector_store
        self._settings = settings or get_settings()
        # The pipeline embeds the query once and hands the vector in, so
        # EMBEDDING appears as its own stage in the trace rather than
        # hiding inside dense retrieval's latency. Standalone use (tests,
        # Phase 2 experiments) omits it and this branch embeds for itself.
        self._query_vector = query_vector

    async def retrieve(self, query: RetrievalQuery, deadline_ms: float) -> RetrievalResult:
        import asyncio

        started = time.perf_counter()
        try:
            ranked = await asyncio.wait_for(self._search(query), timeout=deadline_ms / 1000.0)
        except TimeoutError:
            return RetrievalResult(
                retrieval_method=self.method,
                candidates=(),
                latency_ms=(time.perf_counter() - started) * 1000,
                succeeded=False,
                timed_out=True,
                error=f"dense retrieval exceeded its {deadline_ms:.0f}ms budget",
            )
        except Exception as exc:
            return RetrievalResult(
                retrieval_method=self.method,
                candidates=(),
                latency_ms=(time.perf_counter() - started) * 1000,
                succeeded=False,
                error=f"dense retrieval failed: {exc}",
            )

        chunks = repositories.get_chunks(
            self._session, [chunk_id for chunk_id, _ in ranked], query.access
        )
        candidates = tuple(
            EvidenceCandidate(
                chunk_id=chunk_id,
                document_id=chunks[chunk_id].document_id,
                content=chunks[chunk_id].content,
                score=score,
                retrieval_method=self.method,
                provenance=chunks[chunk_id].provenance,
                temporal_validity=chunks[chunk_id].temporal_validity,
            )
            for chunk_id, score in ranked
            if chunk_id in chunks
        )

        return RetrievalResult(
            retrieval_method=self.method,
            candidates=candidates,
            latency_ms=(time.perf_counter() - started) * 1000,
            succeeded=True,
        )

    async def _search(self, query: RetrievalQuery) -> list[tuple[str, float]]:
        if self._query_vector is not None:
            vectors = [self._query_vector]
        else:
            vectors = await self._embeddings.embed([query.text], input_type="query")
        if not vectors:
            return []

        filters: dict[str, object] = {"tenant_id": query.access.tenant_id}
        if query.access.workspace_id is not None:
            filters["workspace_id"] = query.access.workspace_id
        if query.filters.document_ids:
            filters["document_id"] = list(query.filters.document_ids)

        hits = await self._vector_store.search(
            collection=self._settings.qdrant_collection,
            vector=vectors[0],
            top_k=query.top_k,
            filters=filters,
        )
        return [(point_id, score) for point_id, score, _payload in hits]
