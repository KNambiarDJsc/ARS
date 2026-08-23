"""Central application configuration.

Single source of truth for runtime configuration. Every other module reads
settings from here via `get_settings()` — never from `os.environ` directly.
"""

from __future__ import annotations

from enum import StrEnum
from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Environment(StrEnum):
    DEVELOPMENT = "development"
    TEST = "test"
    STAGING = "staging"
    PRODUCTION = "production"


class LearningMode(StrEnum):
    """How much authority learned policies have over the request path.

    DETERMINISTIC is the default and the fallback: the hand-written policy
    decides, and learned artifacts are ignored even if the registry has an
    active one. Raising this is an explicit operational decision, never a
    side effect of training something.
    """

    DETERMINISTIC = "deterministic"
    SHADOW = "shadow"
    CANARY = "canary"
    ACTIVE = "active"


class Settings(BaseSettings):
    """Environment-driven configuration.

    Values map 1:1 to the env vars documented in `.env.example`. Field names
    are lower_snake in Python but read from the UPPER_SNAKE env vars via
    `validation_alias` where they'd otherwise mismatch.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    arip_env: Environment = Field(default=Environment.DEVELOPMENT)

    # Phase 1 has no authentication, so CLI and API requests run under this
    # tenant unless one is given explicitly. It is a real tenant boundary
    # in the data model from day one — every document, chunk, index, and
    # trajectory is scoped to it — so that adding auth in Phase 11 is a
    # matter of resolving the caller, not of retrofitting isolation.
    default_tenant_id: str = Field(default="default")
    default_workspace_id: str | None = Field(default=None)

    # --- Canonical data plane ---
    database_url: str = Field(default="sqlite:///./data/arip.db")
    qdrant_url: str = Field(default="http://localhost:6333")
    qdrant_api_key: str | None = Field(default=None)

    # --- Vector store ---
    # "qdrant" needs a running Qdrant; "memory" is a real cosine-similarity
    # store for tests and laptops. Never auto-substituted (ADR 006).
    vector_store: str = Field(default="qdrant")
    qdrant_collection: str = Field(default="arip_chunks")

    # --- Embeddings ---
    # "voyage" is the production provider; "hashing" is the deterministic
    # offline provider. Selecting "voyage" without a key is a hard error,
    # because an index built with the wrong embedder is undetectable later.
    embedding_provider: str = Field(default="voyage")
    voyage_api_key: str | None = Field(default=None)
    voyage_api_base: str = Field(default="https://api.voyageai.com/v1")
    voyage_embedding_model: str = Field(default="voyage-4-large")
    voyage_embedding_dimension: int = Field(default=1024)

    # --- Reranking ---
    # "cross_encoder" (local, needs the `rerank` extra), "voyage" (API), or
    # "none". A reranker that cannot load is reported in the trace, never
    # silently replaced by fusion order.
    reranker_provider: str = Field(default="cross_encoder")
    reranker_model: str = Field(default="cross-encoder/ms-marco-MiniLM-L6-v2")
    voyage_rerank_model: str = Field(default="rerank-2")

    # --- LLM provider ---
    # "anthropic", "openai_compatible" (incl. local vLLM), or "extractive"
    # (offline: answers verbatim from the evidence packet).
    llm_provider: str = Field(default="anthropic")
    llm_model: str | None = Field(default=None)
    llm_base_url: str | None = Field(default=None)
    llm_api_key: str | None = Field(default=None)
    llm_max_tokens: int = Field(default=1024, gt=0)
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    llm_timeout_ms: int = Field(default=60_000, gt=0)

    # --- Ingestion / chunking ---
    chunk_target_tokens: int = Field(default=512, gt=0)
    chunk_overlap_tokens: int = Field(default=64, ge=0)
    index_root: Path = Field(default=Path("./data/indexes"))

    # --- Object storage ---
    object_store_root: Path = Field(default=Path("./data/objects"))

    # --- Bounded agent budgets ---
    max_hops: int = Field(default=5, gt=0)
    max_actions: int = Field(default=6, gt=0)
    max_latency_ms: int = Field(default=10_000, gt=0)

    # --- Evidence-delta stopping policy ---
    evidence_delta_threshold: float = Field(default=0.03, ge=0.0)
    evidence_delta_patience: int = Field(default=2, gt=0)

    # --- Retrieval defaults ---
    retrieval_top_k: int = Field(default=20, gt=0)
    rerank_top_k: int = Field(default=10, gt=0)
    fusion_top_k: int = Field(default=30, gt=0)
    rrf_k: int = Field(default=60, gt=0)
    retrieval_branch_timeout_ms: int = Field(default=3_000, gt=0)
    context_max_tokens: int = Field(default=6_000, gt=0)

    # --- Observability ---
    otel_exporter_otlp_endpoint: str | None = Field(default=None)
    log_level: str = Field(default="INFO")
    log_format: str = Field(default="console")

    # --- Self-learning plane (docs/self-learning.md) ---
    # The ledger is on by default because trajectories cannot be backfilled;
    # learned policies are off by default because they change answers.
    learning_ledger_enabled: bool = Field(default=True)
    learning_trajectory_retention_days: int = Field(default=90, gt=0)
    learning_store_answer_text: bool = Field(default=False)
    learning_mode: LearningMode = Field(default=LearningMode.DETERMINISTIC)
    learning_canary_traffic_fraction: float = Field(default=0.0, ge=0.0, le=1.0)
    learning_min_samples_for_adaptation: int = Field(default=200, gt=0)

    @property
    def learned_policies_serve_traffic(self) -> bool:
        """True only when a learned policy may actually change an answer."""

        return self.learning_mode in (LearningMode.CANARY, LearningMode.ACTIVE)

    @property
    def resolved_llm_model(self) -> str:
        """The model name to send, defaulted per provider.

        Kept out of the field default so that `LLM_MODEL` stays meaningful
        across providers whose model namespaces do not overlap.
        """

        if self.llm_model:
            return self.llm_model
        return {
            "anthropic": "claude-opus-5",
            "openai_compatible": "gpt-4o-mini",
            "extractive": "extractive",
        }.get(self.llm_provider, "unknown")

    @property
    def is_production(self) -> bool:
        return self.arip_env is Environment.PRODUCTION

    @property
    def is_test(self) -> bool:
        return self.arip_env is Environment.TEST


@lru_cache
def get_settings() -> Settings:
    """Cached settings singleton.

    Use `get_settings.cache_clear()` in tests that need to reload env vars.
    """

    return Settings()
