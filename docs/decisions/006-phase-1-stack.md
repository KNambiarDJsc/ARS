# ADR 006 — Phase 1 stack: parsing, embeddings, reranking, LLM, tokenization

Status: accepted
Date: 2026-08-23
Extends: ADR 001 (repo layout and tooling), ADR 002 (canonical data plane).

## Context

Phase 1 is the first phase that talks to the outside world: it parses real
files, calls an embedding API, writes to Qdrant, calls an LLM. `method.txt`
fixes some of these choices and leaves others open. This ADR records every
open one, because each is a dependency that is expensive to reverse once
ingestion has run over a corpus.

Constraints inherited from `method.txt`:

- Docling for document parsing; structure must survive parsing (STEP 8/9).
- Voyage-4-large as the primary embedding model, via the official Voyage
  API, dimension configurable, `input_type` distinguishing document from
  query.
- No Qwen, no Chinese-origin embedding models (rules 13/14).
- `CrossEncoderReranker` as the initial `Reranker` implementation; no
  Chinese-origin reranker may be *mandatory*.
- No fake implementations. A capability either works, has a clean interface
  for later, or is explicitly reported as not implemented.

Constraints inherited from this environment: no `.env`, no running Docker
engine, and a test suite that ADR 002 promised would never require Qdrant
or network access.

## Decisions

### 1. Call vendor HTTP APIs with `httpx`, not vendor SDKs

Voyage (embeddings + rerank) and Anthropic (generation) are reached through
their documented REST endpoints using the `httpx` client already in
`dependencies`, not through the `voyageai` and `anthropic` packages.

Reasons, in order of weight:

1. **A real conflict.** `anthropic` 1.0.0 depends on `httpx2` (>=2.0.0,<3),
   not `httpx`. This repo pins `httpx>=0.28`, and Starlette's `TestClient`
   already warns about the split. Adding the SDK means either resolving two
   HTTP stacks into one environment or migrating the whole repo to `httpx2`
   for the sake of one call site.
2. Both SDKs are thin wrappers over a single POST. Embedding is
   `POST /v1/embeddings` with `{model, input, input_type}`; generation is
   `POST /v1/messages`. Neither justifies a transitive dependency tree.
3. `LLMProvider` and `EmbeddingProvider` already exist as interfaces
   precisely so that no vendor type leaks into retrieval or generation code
   (PRINCIPLE 7). Using an SDK inside the adapter would not weaken that,
   but it would not buy anything either.

Cost accepted: we own retry, backoff, and error mapping. That is roughly
forty lines per adapter, and it is the same code a self-hosted vLLM
endpoint would need regardless.

### 2. Docling is a real dependency, imported lazily, with a native Markdown parser alongside it

`docling` goes into `dependencies`. It pulls `torch` and `transformers` —
the layout and table models are how PDF page provenance is produced, and
page provenance is a Phase 1 definition-of-done item (the trace must show
"page number where available").

Two consequences are handled deliberately:

- **The import is lazy.** `DoclingParser` imports `docling` inside its
  first parse call, never at module import. `import ingestion` must not
  cost a torch load, or every unit test and `arip health` pays for it.
- **Markdown does not go through Docling.** `MarkdownParser` is a real
  heading-tree parser for `.md` and `.txt`, selected by extension. This is
  not a stub or a fallback: for a format whose structure is already
  explicit in the source bytes, a layout model adds latency and a failure
  mode without adding information. Docling owns PDF/DOCX/PPTX/HTML, where
  structure has to be *inferred*.

Rejected: `docling-slim[standard]`. It still pulls torch (verified against
PyPI metadata on 2026-08-23), so it buys packaging tidiness rather than
weight, and it defers model acquisition to first run.

Measured cost, resolved on 2026-08-23: adding `docling` takes the
environment from 30-odd packages to 153 resolved / 75 installed, including
`torch` 2.13, `torchvision`, `transformers` 5.15, and the `tree-sitter`
family. It also pins `typer` back from 0.27.1 to 0.26.8 and `websockets`
from 17.0.1 to 16.1.1. Those downgrades are within our declared ranges and
harmless today, but they are the first sign of Docling constraining the
rest of the tree — worth re-checking if either package starts mattering.

### 3. Reranking ships two adapters; `CrossEncoderReranker` is the default

`method.txt` names `CrossEncoderReranker` as the initial implementation, so
that is the default and it is local:
`cross-encoder/ms-marco-MiniLM-L6-v2` via `sentence-transformers`.

Model-origin note: rules 13/14 ban Chinese-origin embedding models, and the
same reasoning applies to rerankers — which rules out the otherwise obvious
`BAAI/bge-reranker-*` family. The `ms-marco-MiniLM` cross-encoders are
UKP/TU-Darmstadt-trained and carry no such issue.

`sentence-transformers` is an **optional** extra (`.[rerank]`), not a core
dependency, and `VoyageReranker` (`rerank-2`, over `httpx`) implements the
same interface for deployments that would rather spend an API call than
carry a local model. `RERANKER_PROVIDER` selects between them.

When neither is available the pipeline does **not** quietly pass the fusion
order through as though it had been reranked. It emits a `rerank` trace
event carrying `skipped_reason`, and the answer's latency breakdown shows
the stage as skipped. A missing reranker has to be visible as a missing
reranker.

### 4. `tiktoken` for token counting, named as an estimate

Chunk sizing, the context-optimizer budget, and `EvidencePacket.token_count`
all need a token count before any model is called. `tiktoken`
(`cl100k_base`) is added: small, pure-Rust wheel, no ML stack.

It is the *wrong* tokenizer for both Voyage and Anthropic, and that is
accepted deliberately. The count is used for budgeting, never for billing
and never as an exactness claim, so a consistent, fast, offline
approximation beats a per-vendor exact count that would need a network call
at chunk time. The function is called `estimate_tokens` for that reason,
and a character-based fallback keeps the pipeline working when `tiktoken`
is unavailable.

### 5. Every external dependency has a real, non-network counterpart

Not a mock — a working implementation of the same interface:

| Interface | Networked | Offline |
|---|---|---|
| `VectorStore` | `QdrantVectorStore` | `LocalVectorStore` (exact cosine similarity, file-backed) |
| `EmbeddingProvider` | `VoyageEmbeddingProvider` | `HashingEmbeddingProvider` (deterministic hashed bag-of-words) |
| `LLMProvider` | `AnthropicLLMProvider`, `OpenAICompatibleLLMProvider` | `ExtractiveLLMProvider` (returns cited spans verbatim) |
| `Reranker` | `CrossEncoderReranker`, `VoyageReranker` | explicit skip, recorded in the trace |

These are honest implementations with genuinely worse retrieval quality,
not fakes wearing the interface. `LocalVectorStore` computes exact cosine
similarity and persists to a file, because `arip ingest` and `arip query`
are separate processes. `HashingEmbeddingProvider` really does
place similar bags of words near each other; `ExtractiveLLMProvider` really
does answer only from the evidence packet and cite what it used. That is
what makes them safe to test against: a citation assertion that passes
against the extractive provider is asserting the *plumbing*, and the
plumbing is what Phase 1 owes. Retrieval *quality* is Phase 2's question,
and Phase 2 is where a benchmark exists to ask it.

They are selected by configuration and never auto-substituted. If
`EMBEDDING_PROVIDER=voyage` and `VOYAGE_API_KEY` is unset, ingestion fails
loudly rather than silently degrading to hashed vectors — an index built
with the wrong embedder is worse than no index, because nothing downstream
can tell.

### 6. Phase 1 persists the learning trajectory, not the trace

`arip trace <id>` lands in Phase 4 with the controller architecture. Phase 1
builds `RetrievalTrace` in memory and prints it, and **persists the
`LearningTrajectory`** (per the Phase 1 amendment in Addendum A of
`method.txt`).

This looks backwards for about ten seconds and then does not. A trace is
reconstructable from structured logs; a trajectory is a training example,
and a request answered before capture exists is a training example
permanently lost. The trajectory already carries the durable subset —
decisions, latency breakdown, cited sources, component versions, cache
outcome — so Phase 4 adds trace *querying*, not trace *capture*.

## Consequences

- `uv pip install -e ".[dev]"` gets heavier: torch arrives with Docling.
  Reranking does not add to that, since `.[rerank]` is opt-in.
- No Phase 1 test requires Qdrant, Docker, or a network call. `make test`
  works on a laptop with no `.env`.
- Moving to `httpx2` later is a two-adapter change, not a repo migration.
- If the Voyage API shape changes we find out in our adapter rather than in
  a pinned SDK. Accepted, and the reason those adapters get their own tests
  against recorded response shapes.

## Revisit when

- Phase 2's benchmark harness can measure whether the local cross-encoder
  or `rerank-2` actually wins on this corpus. Until then the choice follows
  the spec rather than evidence, and it should be re-decided with numbers.
- The repo acquires an independent reason to move to `httpx2`, at which
  point the Anthropic SDK becomes free and decision 1 is worth revisiting.
