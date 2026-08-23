"""The five component registries `method.txt` asks for, in one place.

They live in `evaluation/` rather than beside each component because they
exist *for* the laboratory: production code resolves its components through
the composition root in `agents/baseline/factory.py`, which reads settings
and needs no name lookup at all. Only an experiment turns a string from a
config file into a component.

Keeping them here also keeps the import direction clean — `evaluation`
depends on `ingestion`, `retrieval`, and `models`; none of them depends on
`evaluation`.

Registration is at import time and eager: `import evaluation.registries`
populates all five. A registry that fills itself lazily would report
`unknown chunker 'sentence'` purely because nothing had imported the
module that registers it, which is a maddening class of bug in exactly the
place where reproducibility matters most.
"""

from __future__ import annotations

from core.config import Settings, get_settings
from core.registry import Registry
from ingestion.chunking.base import Chunker
from ingestion.chunking.recursive import RecursiveChunker
from models.embeddings.base import EmbeddingProvider
from models.embeddings.hashing import HashingEmbeddingProvider
from models.embeddings.voyage import (
    Voyage4EmbeddingProvider,
    Voyage4LargeEmbeddingProvider,
    Voyage4LiteEmbeddingProvider,
)
from models.rerankers.base import Reranker
from models.rerankers.cross_encoder import CrossEncoderReranker
from models.rerankers.voyage_reranker import VoyageReranker

CHUNKERS: Registry[Chunker] = Registry("chunker")
EMBEDDINGS: Registry[EmbeddingProvider] = Registry("embedding")
RETRIEVERS: Registry[str] = Registry("retriever")
RERANKERS: Registry[Reranker] = Registry("reranker")
CONTROLLERS: Registry[str] = Registry("controller")


# --- chunkers -------------------------------------------------------------

CHUNKERS.register(
    "recursive",
    lambda settings=None, **kwargs: RecursiveChunker(settings or get_settings(), **kwargs),
)


# --- embeddings -----------------------------------------------------------

EMBEDDINGS.register(
    "hashing",
    lambda settings=None, **kwargs: HashingEmbeddingProvider(settings or get_settings(), **kwargs),
)
EMBEDDINGS.register(
    "voyage-4-large",
    lambda settings=None, **kwargs: Voyage4LargeEmbeddingProvider(
        settings or get_settings(), **kwargs
    ),
)
EMBEDDINGS.register(
    "voyage-4",
    lambda settings=None, **kwargs: Voyage4EmbeddingProvider(settings or get_settings(), **kwargs),
)
EMBEDDINGS.register(
    "voyage-4-lite",
    lambda settings=None, **kwargs: Voyage4LiteEmbeddingProvider(
        settings or get_settings(), **kwargs
    ),
)


# --- rerankers ------------------------------------------------------------

RERANKERS.register(
    "cross_encoder",
    lambda settings=None, **kwargs: CrossEncoderReranker(settings or get_settings(), **kwargs),
)
RERANKERS.register(
    "voyage",
    lambda settings=None, **kwargs: VoyageReranker(settings or get_settings(), **kwargs),
)


# --- retrieval strategies -------------------------------------------------
#
# These name a *branch combination*, not a class, because that is what an
# experiment actually varies: "bm25" and "hybrid" both end up as a
# `HybridRetriever`, differing only in which branches it runs. Registering
# the class would force every experiment to also specify the branch list,
# which is the thing the name is supposed to stand for.

RETRIEVAL_STRATEGIES: dict[str, tuple[str, ...]] = {
    "bm25": ("bm25",),
    "dense": ("dense",),
    "hybrid": ("bm25", "dense"),
}

for _name in RETRIEVAL_STRATEGIES:
    RETRIEVERS.register(_name, (lambda name=_name, **_kwargs: name))


# --- controllers ----------------------------------------------------------
#
# Only one exists. Phase 4 registers `fast_path`, `adaptive`, and
# `deep_reasoning` here; naming the current one honestly now means the
# experiment configs written in Phase 2 keep working when it does.

CONTROLLERS.register("baseline", lambda **_kwargs: "baseline")


def resolve_branches(retriever_name: str) -> tuple[str, ...]:
    """Branches a named retrieval strategy runs."""

    from core.exceptions import ConfigurationError

    key = retriever_name.strip().lower()
    if key not in RETRIEVAL_STRATEGIES:
        raise ConfigurationError(
            f"unknown retriever {retriever_name!r}; known: "
            f"{', '.join(sorted(RETRIEVAL_STRATEGIES))}"
        )
    return RETRIEVAL_STRATEGIES[key]


def describe(settings: Settings | None = None) -> dict[str, list[str]]:
    """Every registered name, for `arip experiment list` and reports."""

    return {
        "chunker": CHUNKERS.names(),
        "embedding": EMBEDDINGS.names(),
        "retriever": RETRIEVERS.names(),
        "reranker": RERANKERS.names(),
        "controller": CONTROLLERS.names(),
    }
