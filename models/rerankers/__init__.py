"""Rerankers and the factory that selects one."""

from __future__ import annotations

from core.config import Settings, get_settings
from core.exceptions import ConfigurationError
from models.rerankers.base import Reranker
from models.rerankers.cross_encoder import CrossEncoderReranker
from models.rerankers.voyage_reranker import VoyageReranker

__all__ = [
    "CrossEncoderReranker",
    "Reranker",
    "VoyageReranker",
    "build_reranker",
]


def build_reranker(settings: Settings | None = None) -> Reranker | None:
    """Construct the configured reranker, or None when disabled.

    `None` means "reranking is off", and the pipeline records that in the
    trace as a skipped stage. It never means "reranking failed but we
    carried on quietly" — a construction failure (missing library, missing
    key) raises `ConfigurationError`, because the operator asked for
    reranking and is not getting it.
    """

    settings = settings or get_settings()
    choice = settings.reranker_provider.strip().lower()

    if choice in ("none", "", "off", "disabled"):
        return None
    if choice == "cross_encoder":
        return CrossEncoderReranker(settings)
    if choice == "voyage":
        return VoyageReranker(settings)

    raise ConfigurationError(
        f"unknown RERANKER_PROVIDER={settings.reranker_provider!r}; "
        "expected 'cross_encoder', 'voyage', or 'none'"
    )
