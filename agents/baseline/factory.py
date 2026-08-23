"""Composition root for the Phase 1 pipelines.

Every dependency is constructed here and injected downward. Nothing deeper
in the stack calls `get_settings()` to decide which provider to use, which
is what keeps a test able to hand the pipeline an in-memory vector store
and an extractive model without touching an environment variable.

Provider selection never falls back silently. If the configuration asks for
Voyage and no key is present, construction raises — see
`docs/decisions/006-phase-1-stack.md`, decision 5, for why an index built
with an unintended embedder is worse than no index at all.
"""

from __future__ import annotations

from sqlalchemy.orm import Session

from agents.baseline.pipeline import BaselineQueryPipeline
from agents.generation.grounded import GroundedGenerator
from core.config import Settings, get_settings
from ingestion.pipeline import IngestionPipeline
from learning.ledger.base import TrajectoryStore
from learning.ledger.sqlalchemy_store import SqlAlchemyTrajectoryStore
from models.embeddings import build_embedding_provider
from models.llm import build_llm_provider
from models.rerankers import build_reranker
from storage.database.base import get_session_factory
from storage.vector import build_vector_store


def build_trajectory_store(settings: Settings | None = None) -> TrajectoryStore:
    settings = settings or get_settings()
    return SqlAlchemyTrajectoryStore(get_session_factory(settings), settings)


def build_ingestion_pipeline(
    session: Session, settings: Settings | None = None
) -> IngestionPipeline:
    settings = settings or get_settings()
    return IngestionPipeline(
        session=session,
        embeddings=build_embedding_provider(settings),
        vector_store=build_vector_store(settings),
        settings=settings,
    )


def build_query_pipeline(
    session: Session, settings: Settings | None = None
) -> BaselineQueryPipeline:
    settings = settings or get_settings()
    return BaselineQueryPipeline(
        session=session,
        embeddings=build_embedding_provider(settings),
        vector_store=build_vector_store(settings),
        generator=GroundedGenerator(build_llm_provider(settings), settings),
        reranker=build_reranker(settings),
        trajectory_store=build_trajectory_store(settings),
        settings=settings,
    )
