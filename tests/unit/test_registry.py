"""The component registry, and the five instances built on it."""

from __future__ import annotations

import pytest

from core.exceptions import ConfigurationError
from core.registry import Registry


def test_registered_factories_are_constructed_by_name() -> None:
    registry: Registry[str] = Registry("widget")
    registry.register("alpha", lambda **kwargs: f"alpha:{kwargs.get('size', 0)}")

    assert registry.create("alpha", size=3) == "alpha:3"


def test_lookup_is_case_and_whitespace_insensitive() -> None:
    registry: Registry[str] = Registry("widget")
    registry.register("Alpha", lambda: "made")

    assert registry.create("  ALPHA ") == "made"


def test_duplicate_registration_is_an_error_not_a_silent_overwrite() -> None:
    """Last-one-wins would silently change what an experiment measured."""

    registry: Registry[str] = Registry("widget")
    registry.register("alpha", lambda: "first")

    with pytest.raises(ConfigurationError, match="already registered"):
        registry.register("alpha", lambda: "second")


def test_an_unknown_name_lists_the_known_ones() -> None:
    """Experiment configs are hand-written; a typo should say what was
    meant, not raise a KeyError three frames deep."""

    registry: Registry[str] = Registry("chunker")
    registry.register("recursive", lambda: "r")
    registry.register("sentence", lambda: "s")

    with pytest.raises(ConfigurationError) as exc:
        registry.create("recursiv")

    message = str(exc.value)
    assert "unknown chunker" in message
    assert "recursive" in message and "sentence" in message


def test_empty_names_are_refused() -> None:
    registry: Registry[str] = Registry("widget")

    with pytest.raises(ConfigurationError, match="empty name"):
        registry.register("   ", lambda: "x")


# --- the real registries --------------------------------------------------


def test_every_registry_is_populated_at_import() -> None:
    """A registry that fills itself lazily reports `unknown chunker` purely
    because nothing imported the registering module yet."""

    from evaluation.registries import CHUNKERS, CONTROLLERS, EMBEDDINGS, RERANKERS, RETRIEVERS

    assert "recursive" in CHUNKERS
    assert {"hashing", "voyage-4-large"} <= set(EMBEDDINGS.names())
    assert set(RETRIEVERS.names()) == {"bm25", "dense", "hybrid"}
    assert {"cross_encoder", "voyage"} <= set(RERANKERS.names())
    assert "baseline" in CONTROLLERS


def test_retrieval_strategies_name_branch_combinations() -> None:
    from evaluation.registries import resolve_branches

    assert resolve_branches("bm25") == ("bm25",)
    assert resolve_branches("hybrid") == ("bm25", "dense")


def test_an_unknown_retrieval_strategy_is_reported() -> None:
    from evaluation.registries import resolve_branches

    with pytest.raises(ConfigurationError, match="unknown retriever"):
        resolve_branches("colbert")
