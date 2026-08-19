from __future__ import annotations

import pytest

from core.exceptions import ARIPError, PathTraversalError
from storage.object_store import LocalFileSystemObjectStore


@pytest.fixture
def store(tmp_path):
    return LocalFileSystemObjectStore(tmp_path)


def test_put_get_roundtrip(store):
    digest = store.put("docs/a.txt", b"hello world")
    assert store.get("docs/a.txt") == b"hello world"
    assert len(digest) == 64  # sha256 hex


def test_content_addressed_put_is_deterministic(store):
    key1, hash1 = store.put_content_addressed(b"same content")
    key2, hash2 = store.put_content_addressed(b"same content")
    assert key1 == key2
    assert hash1 == hash2
    assert store.get(key1) == b"same content"


def test_get_missing_raises(store):
    with pytest.raises(ARIPError):
        store.get("does/not/exist.txt")


@pytest.mark.parametrize(
    "malicious_key",
    ["../escape.txt", "../../etc/passwd", "a/../../escape.txt"],
)
def test_path_traversal_blocked(store, malicious_key):
    with pytest.raises(PathTraversalError):
        store.put(malicious_key, b"pwned")


def test_absolute_path_blocked(store, tmp_path):
    with pytest.raises(PathTraversalError):
        store.put(str(tmp_path / "outside.txt"), b"pwned")
