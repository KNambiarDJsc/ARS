"""The offline providers, tested as real implementations rather than mocks.

ADR 006, decision 5: these are honest implementations of their interfaces
with worse quality, not fakes. That claim is only worth anything if it is
checked, so these tests assert the properties the claim rests on.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from core.exceptions import ARIPError
from core.text import estimate_tokens, truncate_to_tokens
from models.embeddings.hashing import HashingEmbeddingProvider
from models.llm.extractive import ExtractiveLLMProvider
from storage.vector.local import InMemoryVectorStore, LocalVectorStore

# --- HashingEmbeddingProvider ---------------------------------------------


async def test_hashed_embeddings_are_deterministic() -> None:
    provider = HashingEmbeddingProvider(dimension=128)

    first = await provider.embed(["read-path latency"], input_type="document")
    second = await provider.embed(["read-path latency"], input_type="query")

    assert first == second


async def test_hashed_embeddings_place_shared_vocabulary_nearby() -> None:
    """The one retrieval property this provider actually has."""

    provider = HashingEmbeddingProvider(dimension=512)
    vectors = await provider.embed(
        [
            "p95 read latency rose to 118 ms after the migration",
            "read latency measured at 118 ms following migration",
            "the batch export path is excluded from the cache rollout",
        ],
        input_type="document",
    )

    def cosine(a: list[float], b: list[float]) -> float:
        return sum(x * y for x, y in zip(a, b, strict=True))

    related = cosine(vectors[0], vectors[1])
    unrelated = cosine(vectors[0], vectors[2])

    assert related > unrelated


async def test_hashed_embeddings_have_the_configured_dimension() -> None:
    provider = HashingEmbeddingProvider(dimension=64)
    vectors = await provider.embed(["anything"], input_type="document")

    assert len(vectors[0]) == 64
    assert "64" in provider.version


# --- LocalVectorStore -----------------------------------------------------


async def test_local_store_ranks_by_cosine_similarity() -> None:
    store = InMemoryVectorStore()
    await store.ensure_collection("c", 3)
    await store.upsert(
        "c",
        ids=["near", "far"],
        vectors=[[1.0, 0.1, 0.0], [0.0, 0.0, 1.0]],
        payloads=[{"tenant_id": "t1"}, {"tenant_id": "t1"}],
    )

    hits = await store.search("c", [1.0, 0.0, 0.0], top_k=2)

    assert [point_id for point_id, _, _ in hits] == ["near", "far"]


async def test_local_store_filters_before_taking_top_k() -> None:
    store = InMemoryVectorStore()
    await store.ensure_collection("c", 2)
    await store.upsert(
        "c",
        ids=["mine", "theirs"],
        vectors=[[0.1, 1.0], [1.0, 0.0]],
        payloads=[{"tenant_id": "t1"}, {"tenant_id": "t2"}],
    )

    hits = await store.search("c", [1.0, 0.0], top_k=5, filters={"tenant_id": "t1"})

    assert [point_id for point_id, _, _ in hits] == ["mine"]


async def test_reusing_a_collection_at_a_different_dimension_is_refused() -> None:
    """Searching a 1024-dim query against a 512-dim index returns plausible
    nonsense, which is worse than an error."""

    store = InMemoryVectorStore()
    await store.ensure_collection("c", 128)

    with pytest.raises(ARIPError, match="dimension"):
        await store.ensure_collection("c", 256)


async def test_file_backed_store_survives_a_new_process(tmp_path: Path) -> None:
    """`arip ingest` and `arip query` are separate processes."""

    path = tmp_path / "vectors.json"
    writer = LocalVectorStore(path)
    await writer.ensure_collection("c", 2)
    await writer.upsert("c", ["a"], [[1.0, 0.0]], [{"tenant_id": "t1"}])

    reader = LocalVectorStore(path)
    hits = await reader.search("c", [1.0, 0.0], top_k=1)

    assert [point_id for point_id, _, _ in hits] == ["a"]
    assert await reader.count("c") == 1


async def test_in_memory_variant_writes_nothing(tmp_path: Path) -> None:
    store = InMemoryVectorStore()
    await store.ensure_collection("c", 2)
    await store.upsert("c", ["a"], [[1.0, 0.0]], [{}])

    assert list(tmp_path.iterdir()) == []


# --- ExtractiveLLMProvider ------------------------------------------------

PROMPT = """Question: What was the p95 read latency after the migration?

Evidence:

[E1] source: file:///a.md | Conclusion
Monthly storage cost fell from 38,500 dollars to 24,200 dollars.

[E2] source: file:///b.md | Latency
The p95 read latency is now 118 ms, up from the 96 ms recorded earlier.
"""


async def test_extractive_provider_answers_from_the_right_evidence() -> None:
    answer = await ExtractiveLLMProvider().generate("system", PROMPT)

    assert "118 ms" in answer
    assert "[E2]" in answer


async def test_extractive_provider_only_ever_quotes_the_evidence() -> None:
    """Stricter than any LLM on faithfulness, which is the point."""

    answer = await ExtractiveLLMProvider().generate("system", PROMPT)
    stripped = answer.replace("[E1]", "").replace("[E2]", "").strip()

    for sentence in stripped.split(". "):
        cleaned = sentence.strip().rstrip(".")
        if cleaned:
            assert cleaned in " ".join(PROMPT.split())


async def test_extractive_provider_abstains_with_no_evidence() -> None:
    answer = await ExtractiveLLMProvider().generate("system", "Question: anything?\n\nEvidence:\n")

    assert "don't have evidence" in answer


# --- token estimation -----------------------------------------------------


def test_estimate_tokens_is_zero_for_empty_text() -> None:
    assert estimate_tokens("") == 0


def test_estimate_tokens_grows_with_length() -> None:
    assert estimate_tokens("word " * 100) > estimate_tokens("word " * 10)


def test_estimate_tokens_handles_special_token_text() -> None:
    """A document containing the literal `<|endoftext|>` must be counted,
    not raise — real corpora contain stranger things."""

    assert estimate_tokens("prefix <|endoftext|> suffix") > 0


def test_truncate_to_tokens_respects_the_budget() -> None:
    text = "sentence " * 500

    assert estimate_tokens(truncate_to_tokens(text, 20)) <= 20
    assert truncate_to_tokens(text, 0) == ""
