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

    # --- Canonical data plane ---
    database_url: str = Field(default="sqlite:///./data/arip.db")
    qdrant_url: str = Field(default="http://localhost:6333")
    qdrant_api_key: str | None = Field(default=None)

    # --- Embeddings ---
    voyage_api_key: str | None = Field(default=None)
    voyage_embedding_model: str = Field(default="voyage-4-large")
    voyage_embedding_dimension: int = Field(default=1024)

    # --- LLM provider ---
    llm_provider: str = Field(default="anthropic")
    llm_model: str | None = Field(default=None)
    llm_base_url: str | None = Field(default=None)
    llm_api_key: str | None = Field(default=None)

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

    # --- Observability ---
    otel_exporter_otlp_endpoint: str | None = Field(default=None)
    log_level: str = Field(default="INFO")
    log_format: str = Field(default="console")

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
