"""Sparse (lexical) retrieval: BM25 over a persisted, rebuildable index."""

from __future__ import annotations

from retrieval.sparse.bm25 import BM25Retriever, clear_cache
from retrieval.sparse.index import BM25Artifact, build, index_path, read, tokenize, write

__all__ = [
    "BM25Artifact",
    "BM25Retriever",
    "build",
    "clear_cache",
    "index_path",
    "read",
    "tokenize",
    "write",
]
