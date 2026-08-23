"""SQLAlchemy ORM models for the canonical local data plane.

These mirror `core.schemas.document` / `core.schemas.experiment` and are
the persisted source of truth. Vector/sparse/graph/temporal indexes are
rebuildable projections derived FROM these tables, never the reverse.

Document/DocumentSection/Chunk/IndexGeneration are the Phase 0 core;
Experiment/EvaluationResult land with the Retrieval Laboratory in Phase 2.
Claims/Entities/Relationships/Conflicts/EvidenceLedger tables land in
Phase 3/6 once the knowledge-extraction and evidence-ledger code exists to
populate them.

The learning-ledger tables (`learning_trajectories`, `feedback_events`,
`learned_policies`) are the exception: they are modeled now even though the
learning loop is Phase 10, because Phase 1 must start *writing* trajectories
immediately. A learning loop can only be as good as the history captured
before anyone tried to learn from it, and that history cannot be
backfilled — see `docs/self-learning.md`.
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from storage.database.base import Base


class DocumentORM(Base):
    __tablename__ = "documents"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    source_uri: Mapped[str] = mapped_column(Text)
    filename: Mapped[str] = mapped_column(String(512))
    mime_type: Mapped[str] = mapped_column(String(128))
    title: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    # When ARIP ingested it, as opposed to when the source was authored.
    # Both are needed: temporal reasoning cares about the source date,
    # provenance cares about when we took the copy we are quoting.
    ingested_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    parser_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    version: Mapped[str] = mapped_column(String(64))
    content_hash: Mapped[str] = mapped_column(String(64), index=True)
    tenant_id: Mapped[str] = mapped_column(String(128), index=True)
    workspace_id: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    permissions: Mapped[list] = mapped_column(JSON, default=list)
    metadata_: Mapped[dict] = mapped_column("metadata", JSON, default=dict)
    structure: Mapped[dict] = mapped_column(JSON, default=dict)

    sections: Mapped[list[DocumentSectionORM]] = relationship(
        back_populates="document", cascade="all, delete-orphan"
    )
    chunks: Mapped[list[ChunkORM]] = relationship(
        back_populates="document", cascade="all, delete-orphan"
    )


class DocumentSectionORM(Base):
    __tablename__ = "document_sections"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    document_id: Mapped[str] = mapped_column(String(64), ForeignKey("documents.id"), index=True)
    parent_id: Mapped[str | None] = mapped_column(
        String(64), ForeignKey("document_sections.id"), nullable=True
    )
    title: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    path: Mapped[str | None] = mapped_column(Text, nullable=True)
    level: Mapped[int] = mapped_column(Integer, default=0)
    order: Mapped[int] = mapped_column(Integer, default=0)
    page_start: Mapped[int | None] = mapped_column(Integer, nullable=True)
    page_end: Mapped[int | None] = mapped_column(Integer, nullable=True)
    char_start: Mapped[int | None] = mapped_column(Integer, nullable=True)
    char_end: Mapped[int | None] = mapped_column(Integer, nullable=True)
    content: Mapped[str] = mapped_column(Text)

    document: Mapped[DocumentORM] = relationship(back_populates="sections")


class ChunkORM(Base):
    __tablename__ = "chunks"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    document_id: Mapped[str] = mapped_column(String(64), ForeignKey("documents.id"), index=True)
    section_id: Mapped[str | None] = mapped_column(
        String(64), ForeignKey("document_sections.id"), nullable=True
    )
    parent_chunk_id: Mapped[str | None] = mapped_column(
        String(64), ForeignKey("chunks.id"), nullable=True
    )
    content: Mapped[str] = mapped_column(Text)
    # Denormalized from the owning section so rendering a citation label
    # never needs a recursive walk up `document_sections.parent_id`.
    section_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    chunk_type: Mapped[str] = mapped_column(String(64))
    chunking_strategy: Mapped[str] = mapped_column(String(64))
    chunking_version: Mapped[str] = mapped_column(String(64))
    token_count: Mapped[int] = mapped_column(Integer)
    page_start: Mapped[int | None] = mapped_column(Integer, nullable=True)
    page_end: Mapped[int | None] = mapped_column(Integer, nullable=True)
    char_start: Mapped[int | None] = mapped_column(Integer, nullable=True)
    char_end: Mapped[int | None] = mapped_column(Integer, nullable=True)
    content_hash: Mapped[str] = mapped_column(String(64), index=True)
    valid_from: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    valid_to: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    source_timestamp: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    tenant_id: Mapped[str] = mapped_column(String(128), index=True)
    workspace_id: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    permissions: Mapped[list] = mapped_column(JSON, default=list)
    metadata_: Mapped[dict] = mapped_column("metadata", JSON, default=dict)

    embedding_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    parser_version: Mapped[str | None] = mapped_column(String(64), nullable=True)

    document: Mapped[DocumentORM] = relationship(back_populates="chunks")


class IndexGenerationORM(Base):
    __tablename__ = "index_generations"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    status: Mapped[str] = mapped_column(String(32))
    chunker_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    embedding_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    parser_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)


class ExperimentORM(Base):
    """One laboratory configuration, identified by its content hash.

    `id` is derived from the configuration (see `ExperimentConfig.id`), so
    re-running a configuration updates one row rather than accumulating
    near-duplicates nobody can tell apart. Changing any parameter produces
    a different id automatically, which is what stops a report silently
    comparing two different setups.
    """

    __tablename__ = "experiments"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(256), index=True)
    dataset: Mapped[str] = mapped_column(String(128), index=True)
    chunker: Mapped[str | None] = mapped_column(String(64), nullable=True)
    embedding: Mapped[str | None] = mapped_column(String(64), nullable=True)
    retriever: Mapped[str | None] = mapped_column(String(64), nullable=True)
    reranker: Mapped[str | None] = mapped_column(String(64), nullable=True)
    controller: Mapped[str | None] = mapped_column(String(64), nullable=True)
    parameters: Mapped[dict] = mapped_column(JSON, default=dict)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)


class EvaluationResultORM(Base):
    """One run of one experiment.

    Separate from `experiments` because a configuration is run more than
    once -- after a code change, against a new index generation, on a
    different machine. Overwriting the previous numbers would destroy the
    only evidence that something regressed.

    `dataset_version` and `component_versions` are stored on the *result*,
    not the experiment: they describe what was true when it ran, and both
    can change under a configuration whose name did not.
    """

    __tablename__ = "evaluation_results"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    experiment_id: Mapped[str] = mapped_column(String(64), ForeignKey("experiments.id"), index=True)
    dataset_name: Mapped[str] = mapped_column(String(128), index=True)
    dataset_version: Mapped[str] = mapped_column(String(64), index=True)
    index_generation_id: Mapped[str | None] = mapped_column(
        String(64), ForeignKey("index_generations.id"), nullable=True
    )

    component_versions: Mapped[dict] = mapped_column(JSON, default=dict)
    metrics: Mapped[dict] = mapped_column(JSON, default=dict)
    latency_ms: Mapped[dict] = mapped_column(JSON, default=dict)
    failure_counts: Mapped[dict] = mapped_column(JSON, default=dict)
    per_item: Mapped[list] = mapped_column(JSON, default=list)

    item_count: Mapped[int] = mapped_column(Integer, default=0)
    unsatisfiable_expectations: Mapped[int] = mapped_column(Integer, default=0)
    cost_usd: Mapped[float | None] = mapped_column(Float, nullable=True)
    duration_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)


class LearningTrajectoryORM(Base):
    """Append-only Layer-1 learning ledger: one row per finished request.

    Columns are the fields we expect to filter and stratify training sets
    on; everything else (per-step decisions, latency breakdown, version
    maps) stays in JSON so adding a captured field never needs a migration.
    """

    __tablename__ = "learning_trajectories"

    trace_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    tenant_id: Mapped[str] = mapped_column(String(128), index=True)
    workspace_id: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)

    query_type: Mapped[str] = mapped_column(String(32), index=True)
    risk_level: Mapped[str] = mapped_column(String(16), index=True)
    controller: Mapped[str] = mapped_column(String(32), index=True)
    index_generation_id: Mapped[str | None] = mapped_column(
        String(64), ForeignKey("index_generations.id"), nullable=True, index=True
    )

    contract: Mapped[dict] = mapped_column(JSON, default=dict)
    component_versions: Mapped[dict] = mapped_column(JSON, default=dict)
    policy_versions: Mapped[dict] = mapped_column(JSON, default=dict)
    decisions: Mapped[list] = mapped_column(JSON, default=list)
    tool_calls: Mapped[list] = mapped_column(JSON, default=list)
    cache_hit: Mapped[bool] = mapped_column(Boolean, default=False)
    cache_key: Mapped[str | None] = mapped_column(String(128), nullable=True)

    evidence_item_ids: Mapped[list] = mapped_column(JSON, default=list)
    claim_ids: Mapped[list] = mapped_column(JSON, default=list)
    cited_source_uris: Mapped[list] = mapped_column(JSON, default=list)
    verification: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    abstained: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    failure_labels: Mapped[list] = mapped_column(JSON, default=list)

    answer_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)
    answer_text: Mapped[str | None] = mapped_column(Text, nullable=True)

    model: Mapped[str | None] = mapped_column(String(128), nullable=True)
    context_tokens: Mapped[int] = mapped_column(Integer, default=0)
    total_latency_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    latency_breakdown_ms: Mapped[dict] = mapped_column(JSON, default=dict)
    cost_usd: Mapped[float | None] = mapped_column(Float, nullable=True)


class FeedbackEventORM(Base):
    """Signals arriving after the request finished.

    Kept in a separate table rather than mutating the trajectory: what the
    system did is fixed history, what we think of it is not.
    """

    __tablename__ = "feedback_events"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    trace_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("learning_trajectories.trace_id"), index=True
    )
    tenant_id: Mapped[str] = mapped_column(String(128), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    source: Mapped[str] = mapped_column(String(32), index=True)
    strength: Mapped[str] = mapped_column(String(16), index=True)

    value: Mapped[float | None] = mapped_column(Float, nullable=True)
    target_evidence_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    target_claim_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    correction: Mapped[str | None] = mapped_column(Text, nullable=True)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)


class LearnedPolicyORM(Base):
    """The policy registry: immutable artifacts, status moved by promotion.

    A retrained policy is a new row, never an UPDATE to an existing one —
    that is what makes rollback a pointer move and keeps every served
    answer attributable to an exact artifact.
    """

    __tablename__ = "learned_policies"

    policy_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    policy_type: Mapped[str] = mapped_column(String(48), index=True)
    status: Mapped[str] = mapped_column(String(16), index=True)
    learning_layer: Mapped[str] = mapped_column(String(32))
    tenant_id: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)

    training_data_version: Mapped[str] = mapped_column(String(64))
    features_version: Mapped[str] = mapped_column(String(64))
    artifact_uri: Mapped[str | None] = mapped_column(Text, nullable=True)
    artifact_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)

    baseline_policy_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    candidate_strategies: Mapped[list] = mapped_column(JSON, default=list)
    objective: Mapped[dict] = mapped_column(JSON, default=dict)
    constraints: Mapped[dict] = mapped_column(JSON, default=dict)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    approved_by: Mapped[str | None] = mapped_column(String(128), nullable=True)
    approved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    rollback_to_policy_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    promotion_report: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
