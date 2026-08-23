"""The ingestion pipeline: files in, an indexed corpus out.

    load -> parse -> normalize -> chunk -> persist -> embed -> vector index
                                                           -> sparse index

The ordering is not arbitrary. Persistence happens *before* indexing
because the `chunks` table is the source of truth and both indexes are
projections of it — build the index first and a crash leaves vectors
pointing at chunks that were never stored. Doing it this way, a crash
leaves a corpus that is merely un-indexed, which `arip index` fixes without
re-parsing anything.

An index generation row is written per run so that every answer can name
the corpus state it was produced from. Without it, "retrieval got worse" is
unattributable: the chunker, the embedder, and the corpus itself all
changed between two runs and nothing recorded which.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy.orm import Session

from core.config import Settings, get_settings
from core.exceptions import DocumentParsingError
from core.schemas.common import AccessScope
from core.schemas.document import Chunk
from core.schemas.experiment import IndexGenerationStatus
from core.telemetry import get_logger
from ingestion.chunking.recursive import RecursiveChunker
from ingestion.loaders import load_paths
from ingestion.normalization import normalize
from ingestion.parsers import resolve_parser
from models.embeddings.base import EmbeddingProvider
from retrieval.dense.dense import payload_for
from retrieval.sparse import index as sparse_index
from storage.database import repositories
from storage.database.models import IndexGenerationORM
from storage.vector.base import VectorStore

logger = get_logger(__name__)

# Embedding APIs are billed and rate-limited per request, so chunks go up
# in batches rather than one at a time.
_EMBED_BATCH = 64


@dataclass
class IngestReport:
    documents: int = 0
    chunks: int = 0
    embedded: int = 0
    skipped_files: tuple[tuple[Path, str], ...] = field(default_factory=tuple)
    failed: list[tuple[Path, str]] = field(default_factory=list)
    index_generation_id: str | None = None
    duration_ms: float = 0.0

    @property
    def succeeded(self) -> bool:
        return self.documents > 0 and not self.failed


class IngestionPipeline:
    def __init__(
        self,
        session: Session,
        embeddings: EmbeddingProvider,
        vector_store: VectorStore,
        settings: Settings | None = None,
    ) -> None:
        self._session = session
        self._embeddings = embeddings
        self._vector_store = vector_store
        self._settings = settings or get_settings()
        self._chunker = RecursiveChunker(self._settings)

    async def ingest(self, path: Path, access: AccessScope) -> IngestReport:
        started = time.perf_counter()
        loaded = load_paths(path)
        report = IngestReport(skipped_files=loaded.skipped)

        if not loaded.files:
            report.duration_ms = (time.perf_counter() - started) * 1000
            return report

        all_chunks: list[Chunk] = []

        for source in loaded.files:
            try:
                chunks = self._ingest_one(source, access)
            except DocumentParsingError as exc:
                # One unparsable file must not abandon the rest of the
                # corpus. The failure is collected and reported; the run
                # continues.
                logger.warning("arip.ingest.parse_failed", path=str(source), error=str(exc))
                report.failed.append((source, str(exc)))
                continue

            report.documents += 1
            report.chunks += len(chunks)
            all_chunks.extend(chunks)

        self._session.commit()

        if all_chunks:
            report.embedded = await self._index_dense(all_chunks, access)
            self._index_sparse(access)
            report.index_generation_id = self._record_generation()
            self._session.commit()

        report.duration_ms = (time.perf_counter() - started) * 1000
        return report

    def _ingest_one(self, source: Path, access: AccessScope) -> list[Chunk]:
        parser = resolve_parser(source)
        parsed = parser.parse(source)
        document, sections = normalize(parsed, access=access)
        chunks = self._chunker.chunk(document, sections)
        repositories.save_document(self._session, document, sections, chunks)
        logger.info(
            "arip.ingest.document",
            path=str(source),
            document_id=document.id,
            sections=len(sections),
            chunks=len(chunks),
            parser=parser.name,
        )
        return chunks

    async def _index_dense(self, chunks: list[Chunk], access: AccessScope) -> int:
        collection = self._settings.qdrant_collection
        await self._vector_store.ensure_collection(collection, self._embeddings.dimension)

        embedded = 0
        for start in range(0, len(chunks), _EMBED_BATCH):
            batch = chunks[start : start + _EMBED_BATCH]
            vectors = await self._embeddings.embed(
                [chunk.content for chunk in batch], input_type="document"
            )
            await self._vector_store.upsert(
                collection=collection,
                ids=[chunk.id for chunk in batch],
                vectors=vectors,
                payloads=[
                    payload_for(chunk.id, chunk.document_id, access.tenant_id, access.workspace_id)
                    for chunk in batch
                ],
            )
            embedded += len(batch)

        return embedded

    def _index_sparse(self, access: AccessScope) -> None:
        # Rebuilt from every visible chunk rather than from this run's
        # chunks alone: BM25 scoring depends on corpus-wide document
        # frequencies, so an incremental append would leave older documents
        # scored against a corpus that no longer exists.
        corpus = repositories.iter_chunks(self._session, access)
        artifact = sparse_index.build(corpus, access.tenant_id, access.workspace_id)
        path = sparse_index.index_path(
            self._settings.index_root, access.tenant_id, access.workspace_id
        )
        sparse_index.write(artifact, path)
        from retrieval.sparse.bm25 import clear_cache

        clear_cache()
        logger.info("arip.ingest.sparse_index", path=str(path), chunks=len(artifact))

    def _record_generation(self) -> str:
        from core.provenance import new_trace_id

        generation_id = new_trace_id()
        self._session.add(
            IndexGenerationORM(
                id=generation_id,
                created_at=datetime.now(UTC),
                # PUBLISHED, not a free-form string: `IndexGenerationStatus`
                # is the vocabulary, and Phase 2 filters experiments by it.
                status=IndexGenerationStatus.PUBLISHED.value,
                chunker_version=self._chunker.version,
                embedding_version=self._embeddings.version,
                parser_version=None,  # per-document; recorded on each chunk
                notes="phase 1 ingest",
            )
        )
        return generation_id
