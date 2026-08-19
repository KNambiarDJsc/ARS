"""ObjectStore interface.

Backs the content-addressed file layer (raw documents + parsed structured
output). Local filesystem is the Phase 0 implementation; S3/MinIO adapters
plug in later without callers changing.
"""

from __future__ import annotations

from abc import ABC, abstractmethod


class ObjectStore(ABC):
    @abstractmethod
    def put(self, key: str, data: bytes) -> str:
        """Store `data` under `key` and return the content hash."""

    @abstractmethod
    def get(self, key: str) -> bytes:
        """Retrieve the bytes stored under `key`."""

    @abstractmethod
    def exists(self, key: str) -> bool: ...

    @abstractmethod
    def delete(self, key: str) -> None: ...
