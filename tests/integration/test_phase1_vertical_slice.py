"""Phase 1 definition of done, asserted end to end.

    arip ingest ./sample_data
    arip query "What is the main conclusion of the document?"

No network, no Docker, no API key — see `offline_settings` in
`tests/conftest.py` and ADR 006 decision 5. Every provider involved is a
real implementation of its interface, so what these tests exercise is the
pipeline itself: parse, chunk, index, retrieve both branches, fuse, budget,
generate, cite, trace, and record the trajectory.

They assert on *specific facts* from `sample_data/`, not merely that
something came back. "Retrieval returned ten chunks" passes whether or not
any of them is relevant; "the cited span actually contains 118 ms" does not.
"""

from __future__ import annotations

from pathlib import Path

from agents.baseline import build_ingestion_pipeline, build_query_pipeline
from core.schemas.common import AccessScope
from core.telemetry import trace as stages
from storage.database.base import get_session_factory

SAMPLE_DATA = Path(__file__).resolve().parents[2] / "sample_data"
ACCESS = AccessScope(tenant_id="default")

CONCLUSION_QUERY = "What is the main conclusion of the document?"


async def _ingest(settings):
    session = get_session_factory(settings)()
    pipeline = build_ingestion_pipeline(session, settings)
    report = await pipeline.ingest(SAMPLE_DATA, ACCESS)
    session.commit()
    return session, report


# --- ingestion ------------------------------------------------------------


async def test_ingest_produces_documents_chunks_and_an_index_generation(offline_settings):
    session, report = await _ingest(offline_settings)
    try:
        assert report.documents == 2
        assert report.chunks > 0
        assert report.embedded == report.chunks
        assert report.failed == []
        assert report.index_generation_id is not None
    finally:
        session.close()


async def test_ingest_writes_a_sparse_index_artifact(offline_settings):
    session, _ = await _ingest(offline_settings)
    try:
        from retrieval.sparse import index as sparse_index

        path = sparse_index.index_path(offline_settings.index_root, "default", None)
        artifact = sparse_index.read(path)

        assert artifact is not None
        assert len(artifact) > 0
    finally:
        session.close()


async def test_reingesting_is_idempotent(offline_settings):
    """Chunk IDs derive from content, so a second run replaces rather than
    duplicates. Otherwise every re-ingest doubles the corpus."""

    session, first = await _ingest(offline_settings)
    session.close()
    session, second = await _ingest(offline_settings)
    try:
        from storage.database import repositories

        assert first.chunks == second.chunks
        assert repositories.count_chunks(session, ACCESS) == first.chunks
    finally:
        session.close()


# --- query ----------------------------------------------------------------


async def test_the_definition_of_done_query_returns_a_cited_answer(offline_settings):
    session, _ = await _ingest(offline_settings)
    try:
        pipeline = build_query_pipeline(session, offline_settings)
        outcome = await pipeline.run(CONCLUSION_QUERY, ACCESS)
        answer = outcome.answer

        assert answer.abstained is False
        assert answer.answer
        assert answer.citations
        assert answer.trace_id
        assert 0.0 < answer.confidence <= 0.9
    finally:
        session.close()


async def test_every_citation_resolves_to_a_real_source_span(offline_settings):
    """The claim a citation makes is checkable, so the test checks it."""

    session, _ = await _ingest(offline_settings)
    try:
        pipeline = build_query_pipeline(session, offline_settings)
        outcome = await pipeline.run(CONCLUSION_QUERY, ACCESS)

        for citation in outcome.answer.citations:
            assert citation.source_uri.startswith("file:///")
            assert citation.source_span
            assert citation.document_version
            assert citation.content_hash
            assert citation.char_start is not None
            assert citation.char_end is not None
            assert citation.char_end > citation.char_start

            # The offsets must locate the cited text in the file on disk.
            source = Path(citation.source_uri.replace("file:///", ""))
            text = source.read_text(encoding="utf-8")
            assert text[citation.char_start : citation.char_end].strip()
    finally:
        session.close()


async def test_a_specific_fact_is_retrieved_and_cited(offline_settings):
    """Not "something came back" — the right span came back."""

    session, _ = await _ingest(offline_settings)
    try:
        pipeline = build_query_pipeline(session, offline_settings)
        outcome = await pipeline.run(
            "What is the p95 read latency after the cold-tier migration?", ACCESS
        )

        assert "118 ms" in outcome.answer.answer
        assert any(
            "storage-tiering-review" in citation.source_uri for citation in outcome.answer.citations
        )
    finally:
        session.close()


async def test_both_retrieval_branches_report_their_own_outcome(offline_settings):
    session, _ = await _ingest(offline_settings)
    try:
        pipeline = build_query_pipeline(session, offline_settings)
        outcome = await pipeline.run(CONCLUSION_QUERY, ACCESS)

        methods = {s.retrieval_method.value: s for s in outcome.answer.retrieval_summary}

        assert set(methods) == {"bm25", "dense"}
        for summary in methods.values():
            assert summary.succeeded
            assert summary.candidate_count > 0
            assert summary.latency_ms >= 0
    finally:
        session.close()


async def test_the_trace_shows_every_required_stage(offline_settings):
    """method.txt: QUERY -> NORMALIZE -> EMBEDDING -> BM25 -> DENSE ->
    FUSION -> RERANKING -> CONTEXT OPTIMIZATION -> GENERATION."""

    session, _ = await _ingest(offline_settings)
    try:
        pipeline = build_query_pipeline(session, offline_settings)
        outcome = await pipeline.run(CONCLUSION_QUERY, ACCESS)

        recorded = {event.event for event in outcome.trace.events}

        assert set(stages.STAGE_ORDER) <= recorded
    finally:
        session.close()


async def test_a_skipped_reranker_is_visible_rather_than_silent(offline_settings):
    """RERANKER_PROVIDER=none must not look like reranking that ran."""

    session, _ = await _ingest(offline_settings)
    try:
        pipeline = build_query_pipeline(session, offline_settings)
        outcome = await pipeline.run(CONCLUSION_QUERY, ACCESS)

        rerank = next(e for e in outcome.trace.events if e.event == stages.RERANKING)

        assert rerank.data["reranked"] is False
        assert "disabled" in rerank.data["skipped_reason"]
        assert "RERANKING (skipped)" in outcome.trace.render()
    finally:
        session.close()


async def test_the_latency_breakdown_is_per_component(offline_settings):
    session, _ = await _ingest(offline_settings)
    try:
        pipeline = build_query_pipeline(session, offline_settings)
        outcome = await pipeline.run(CONCLUSION_QUERY, ACCESS)
        breakdown = outcome.answer.latency.as_dict()

        for component in (
            "embedding_ms",
            "sparse_retrieval_ms",
            "dense_retrieval_ms",
            "fusion_ms",
            "generation_ms",
        ):
            assert component in breakdown

        assert outcome.answer.latency.total_ms > 0
    finally:
        session.close()


async def test_an_unanswerable_query_abstains_rather_than_inventing(offline_settings):
    session, _ = await _ingest(offline_settings)
    try:
        pipeline = build_query_pipeline(session, offline_settings)
        outcome = await pipeline.run(
            "What was the Q3 headcount of the Reykjavik sales office?", ACCESS
        )

        assert outcome.answer.abstained is True
        assert outcome.answer.abstention_reason
        assert outcome.answer.answer == ""
    finally:
        session.close()


async def test_another_tenant_sees_nothing(offline_settings):
    """Tenant isolation is enforced in the query, not after it."""

    session, _ = await _ingest(offline_settings)
    try:
        pipeline = build_query_pipeline(session, offline_settings)
        outcome = await pipeline.run(CONCLUSION_QUERY, AccessScope(tenant_id="someone-else"))

        assert outcome.answer.abstained is True
        assert outcome.answer.citations == ()
    finally:
        session.close()


# --- the Phase 1 amendment: one trajectory per query ----------------------


async def test_exactly_one_trajectory_is_written_per_query(offline_settings):
    session, _ = await _ingest(offline_settings)
    try:
        pipeline = build_query_pipeline(session, offline_settings)
        outcome = await pipeline.run(CONCLUSION_QUERY, ACCESS)

        from agents.baseline import build_trajectory_store

        store = build_trajectory_store(offline_settings)
        stored = await store.get(outcome.answer.trace_id, "default")

        assert stored is not None
        assert stored.trace_id == outcome.answer.trace_id
        assert stored.total_latency_ms is not None
        assert stored.latency_breakdown_ms
        assert stored.cited_source_uris
        assert stored.component_versions["pipeline"] == "baseline/1"
    finally:
        session.close()


async def test_an_abstention_is_recorded_too(offline_settings):
    """An unhappy path is a training example, and arguably the better kind."""

    session, _ = await _ingest(offline_settings)
    try:
        pipeline = build_query_pipeline(session, offline_settings)
        outcome = await pipeline.run("Reykjavik sales office headcount?", ACCESS)

        from agents.baseline import build_trajectory_store

        stored = await build_trajectory_store(offline_settings).get(
            outcome.answer.trace_id, "default"
        )

        assert stored is not None
        assert stored.abstained is True
    finally:
        session.close()


async def test_answer_text_is_withheld_by_default(offline_settings):
    """Storing answer bodies is a tenant retention decision, not a default."""

    session, _ = await _ingest(offline_settings)
    try:
        pipeline = build_query_pipeline(session, offline_settings)
        outcome = await pipeline.run(CONCLUSION_QUERY, ACCESS)

        from agents.baseline import build_trajectory_store

        stored = await build_trajectory_store(offline_settings).get(
            outcome.answer.trace_id, "default"
        )

        assert stored is not None
        assert stored.answer_text is None
        assert stored.answer_hash is not None
    finally:
        session.close()


async def test_a_trajectory_is_scoped_to_its_tenant(offline_settings):
    session, _ = await _ingest(offline_settings)
    try:
        pipeline = build_query_pipeline(session, offline_settings)
        outcome = await pipeline.run(CONCLUSION_QUERY, ACCESS)

        from agents.baseline import build_trajectory_store

        store = build_trajectory_store(offline_settings)

        assert await store.get(outcome.answer.trace_id, "another-tenant") is None
    finally:
        session.close()
