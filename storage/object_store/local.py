"""Local-filesystem ObjectStore.

The only concrete ObjectStore implementation in Phase 0. Content-addressed:
callers may pass any key, but `put_content_addressed` derives the key from
the content hash itself, which is how the ingestion pipeline stores raw
documents and parsed output.
"""

from __future__ import annotations

from pathlib import Path

from core.exceptions import ARIPError
from core.provenance import content_hash_bytes
from core.security import safe_join
from storage.object_store.base import ObjectStore


class LocalFileSystemObjectStore(ObjectStore):
    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def put(self, key: str, data: bytes) -> str:
        path = safe_join(self.root, key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return content_hash_bytes(data)

    def put_content_addressed(self, data: bytes, suffix: str = "") -> tuple[str, str]:
        """Store `data` keyed by its own content hash. Returns (key, hash)."""

        digest = content_hash_bytes(data)
        key = f"{digest[:2]}/{digest}{suffix}"
        self.put(key, data)
        return key, digest

    def get(self, key: str) -> bytes:
        path = safe_join(self.root, key)
        if not path.exists():
            raise ARIPError(f"object not found: {key}")
        return path.read_bytes()

    def exists(self, key: str) -> bool:
        return safe_join(self.root, key).exists()

    def delete(self, key: str) -> None:
        path = safe_join(self.root, key)
        path.unlink(missing_ok=True)
