"""Vector store implementations and the factory that selects one."""

from __future__ import annotations

from core.config import Settings, get_settings
from core.exceptions import ConfigurationError
from storage.vector.base import VectorStore
from storage.vector.local import InMemoryVectorStore, LocalVectorStore

__all__ = [
    "InMemoryVectorStore",
    "LocalVectorStore",
    "VectorStore",
    "build_vector_store",
]


def build_vector_store(settings: Settings | None = None) -> VectorStore:
    """Construct the configured vector store.

    Never falls back. If `VECTOR_STORE=qdrant` and Qdrant is unreachable,
    the failure surfaces on first use as a `ProviderError` — quietly
    switching to the local store would produce an empty index that looks
    exactly like a working one.
    """

    settings = settings or get_settings()
    choice = settings.vector_store.strip().lower()

    if choice in ("memory", "local"):
        # File-backed, because `arip ingest` and `arip query` are separate
        # processes. `InMemoryVectorStore()` is the process-local variant
        # tests construct directly.
        return LocalVectorStore(
            settings.index_root / "vectors" / f"{settings.qdrant_collection}.json"
        )
    if choice == "qdrant":
        from storage.vector.qdrant_store import QdrantVectorStore

        return QdrantVectorStore(settings)

    raise ConfigurationError(
        f"unknown VECTOR_STORE={settings.vector_store!r}; expected 'qdrant' or 'memory'"
    )
