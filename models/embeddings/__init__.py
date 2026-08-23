"""Embedding providers and the factory that selects one."""

from __future__ import annotations

from core.config import Settings, get_settings
from core.exceptions import ConfigurationError
from models.embeddings.base import EmbeddingProvider
from models.embeddings.hashing import HashingEmbeddingProvider
from models.embeddings.voyage import (
    Voyage4EmbeddingProvider,
    Voyage4LargeEmbeddingProvider,
    Voyage4LiteEmbeddingProvider,
    VoyageEmbeddingProvider,
)

__all__ = [
    "EmbeddingProvider",
    "HashingEmbeddingProvider",
    "Voyage4EmbeddingProvider",
    "Voyage4LargeEmbeddingProvider",
    "Voyage4LiteEmbeddingProvider",
    "VoyageEmbeddingProvider",
    "build_embedding_provider",
]


def build_embedding_provider(settings: Settings | None = None) -> EmbeddingProvider:
    """Construct the configured embedding provider.

    Raises rather than falling back. A pipeline that quietly swaps Voyage
    for hashed bag-of-words still produces an index, still answers queries,
    and is wrong in a way nothing downstream can detect.
    """

    settings = settings or get_settings()
    choice = settings.embedding_provider.strip().lower()

    if choice == "hashing":
        return HashingEmbeddingProvider(settings)
    if choice == "voyage":
        return VoyageEmbeddingProvider(settings)

    raise ConfigurationError(
        f"unknown EMBEDDING_PROVIDER={settings.embedding_provider!r}; "
        "expected 'voyage' or 'hashing'"
    )
