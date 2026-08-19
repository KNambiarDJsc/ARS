"""Content-hashing helpers for provenance and content-addressed storage.

sha256 is used everywhere a `content_hash` field is required (Document,
Chunk, Provenance) and for the content-addressed file store's keys.
"""

from __future__ import annotations

import hashlib


def content_hash_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def content_hash_text(text: str) -> str:
    return content_hash_bytes(text.encode("utf-8"))
