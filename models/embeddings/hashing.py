"""Deterministic offline embedding provider (hashed bag-of-words).

This is a real embedding function, not a mock: it maps text into a fixed
vector space where documents sharing vocabulary land near each other under
cosine similarity. Two paraphrases with no words in common land nowhere
near each other, which is precisely the semantic ability it does not have.

Why it exists: Phase 1 has to prove that ingestion, indexing, fusion,
citation, and trace plumbing work. That proof needs vectors, not
*good* vectors. Using this provider means `make test` runs with no API key
and no network, and a failing retrieval assertion means the pipeline is
broken rather than that an API was slow.

Do not use it to build an index anyone will query for real. It is selected
only by `EMBEDDING_PROVIDER=hashing`, never automatically — see
`docs/decisions/006-phase-1-stack.md`, decision 5.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Literal

from core.config import Settings, get_settings
from models.embeddings.base import EmbeddingProvider

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Bigrams give the space a little word-order sensitivity, which is what
# keeps "cache hit rate" from scoring identically to "hit cache rate".
_USE_BIGRAMS = True


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _features(text: str) -> list[str]:
    tokens = _tokenize(text)
    if not _USE_BIGRAMS or len(tokens) < 2:
        return tokens
    return tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:], strict=False)]


def _bucket(feature: str, dimension: int) -> tuple[int, float]:
    """Signed hashing: the sign bit stops unrelated features from only ever
    adding to each other when they collide."""

    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    value = int.from_bytes(digest, "big")
    return value % dimension, 1.0 if (value >> 63) & 1 else -1.0


class HashingEmbeddingProvider(EmbeddingProvider):
    name = "hashing"

    def __init__(self, settings: Settings | None = None, *, dimension: int | None = None) -> None:
        settings = settings or get_settings()
        self.dimension = dimension or settings.voyage_embedding_dimension

    @property
    def version(self) -> str:
        return f"hashing/bow-bigram/{self.dimension}"

    async def embed(
        self, texts: list[str], input_type: Literal["document", "query"]
    ) -> list[list[float]]:
        # `input_type` is genuinely irrelevant here: documents and queries
        # are embedded by the same function. Accepting and ignoring it is
        # honest; pretending to use it would not be.
        return [self._embed_one(text) for text in texts]

    def _embed_one(self, text: str) -> list[float]:
        vector = [0.0] * self.dimension
        counts: dict[str, int] = {}
        for feature in _features(text):
            counts[feature] = counts.get(feature, 0) + 1

        for feature, count in counts.items():
            index, sign = _bucket(feature, self.dimension)
            # Sublinear term frequency: a word repeated twenty times should
            # not dominate the vector twenty times over.
            vector[index] += sign * (1.0 + math.log(count))

        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0.0:
            return vector
        return [value / norm for value in vector]
