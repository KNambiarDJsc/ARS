# Handoff — resume ARIP here

Written 2026-08-19 at the end of the Phase 0 build session; updated
2026-08-23 when the self-learning plane was added to the foundation and
again the same day when Phases 1 and 2 landed. Read this first when picking the
project back up on a new device or session, then `docs/architecture.md`
(phase-by-phase status), `docs/decisions/` (why each non-obvious call was
made), and `method.txt` (the full canonical spec this project is being
built against — Addendum A at the end covers self-learning).

## Where things stand

**Phase 0 (Foundation) is complete and verified.**

**Phase 1 (working baseline RAG) and Phase 2 (Retrieval Laboratory) are
complete on the offline provider path and unverified on the networked
one.** That distinction is the single most important thing in this
document, so it gets its own section below.

`pytest -q` → 197/197 passing. `ruff check .`, `ruff format --check .`,
and `mypy core storage retrieval ingestion agents models apps learning` all
clean. `alembic upgrade head` applies all four migrations to a fresh
SQLite DB. `arip ingest ./sample_data` then `arip query "..."` returns a
cited answer with a full trace, and `arip experiment run` produces a
comparison table with a Pareto frontier.

## What Phases 1 and 2 actually proved, and what they did not

Both phases were built and run on the offline providers:

```bash
VECTOR_STORE=memory EMBEDDING_PROVIDER=hashing \
RERANKER_PROVIDER=none LLM_PROVIDER=extractive
```

Those are real implementations of their interfaces, not mocks — a
file-backed exact-cosine vector store, a hashed bag-of-words embedder, and
a generator that answers by quoting evidence spans verbatim
(`docs/decisions/006-phase-1-stack.md`, decision 5). So the *pipeline* is
genuinely proven: parse, chunk, index, retrieve on two branches
concurrently, fuse, budget, generate, cite back to exact source offsets,
trace every stage, write the trajectory.

What is **not** proven, and must not be assumed:

| Component | State |
|---|---|
| `VoyageEmbeddingProvider`, `VoyageReranker` | written, typed, never called — no `VOYAGE_API_KEY` here |
| `AnthropicLLMProvider`, `OpenAICompatibleLLMProvider` | same — no `LLM_API_KEY` |
| `QdrantVectorStore` | written, never called — Docker CLI present (v28.4.0), engine not running |
| `DoclingParser`, and therefore PDF page provenance | written, never called — `docling` is declared in `pyproject.toml` but not installed here (it pulls torch, a multi-gigabyte download) |

Each of those is one adapter behind an interface the pipeline already uses,
so wiring them up is a config change plus a first real run — not new
architecture. But the first real run *will* surface response-shape
mismatches, and that is expected work rather than a defect.

**Clear these before drawing any conclusion about retrieval quality.**
Phase 2 built the apparatus, and the apparatus is already saying so: on the
offline stack BM25 beats hybrid and dense, which is not a finding about
retrieval architecture but the laboratory correctly reporting that
`HashingEmbeddingProvider` is a bad embedder. Every report captions itself
with that warning when it detects an offline component.

## How to resume on a fresh machine

```bash
git clone https://github.com/KNambiarDJsc/ARS.git
cd ARS
uv venv .venv
uv pip install -e ".[dev]" --python .venv
.venv/Scripts/python.exe -m alembic upgrade head   # .venv/bin/python on macOS/Linux
.venv/Scripts/python.exe -m pytest -q
```

That should pass with zero errors on a clean checkout. If it doesn't,
something in this handoff is stale — fix the drift before adding new code.
(`make dev && make test` is the same thing where `make` exists; it wasn't
available in the sandbox this was built in, a plain Windows box with no
WSL/MSYS make on PATH, so everything was verified by running the underlying
`uv`/`alembic`/`pytest` commands directly.)

Note that the install now pulls `docling`, and `docling` pulls torch. On a
slow connection that is a long first install. Local cross-encoder reranking
is a separate opt-in extra: `uv pip install -e ".[rerank]"`.

## First things to do next session

1. **Put real keys in `.env`** (`VOYAGE_API_KEY`, `LLM_API_KEY`), start
   Docker Desktop, `docker compose up -d qdrant`, then run the same two
   commands against the networked providers:
   ```bash
   arip ingest ./sample_data
   arip query "What is the main conclusion of the document?"
   ```
   Expect to fix response-shape details in the Voyage and Anthropic
   adapters on the first run. They were written against the documented API
   shapes, not against a live response.
2. **Add a small text-native PDF to `sample_data/`** and re-run. This is
   the only way the Docling path and page-level provenance get exercised.
   See `docs/sample-corpus.md` for what the corpus is for and why the
   README explaining it lives in `docs/` rather than beside the documents.
3. **Re-run `arip experiment run` on the networked stack.** The
   laboratory is built and the questions are queued: local cross-encoder
   vs. Voyage `rerank-2` (B4 has never run -- it needs
   `uv pip install -e ".[rerank]"`), RRF `k`, chunk size, whether the
   recursive chunker beats a markdown-aware one. Every one of those is now
   a config file and a command rather than an argument.
4. **Then Phase 3** (Knowledge Workspace: wiki compiler, entities, claims,
   relationships, conflicts). Note that `sample_data/` already contains a
   temporal supersession -- the p95 figure moves from 96 ms to 118 ms --
   and the benchmark dataset has a `latency-conflict` item waiting for
   conflict detection to exist.

## Decisions already made (don't re-litigate — see `docs/decisions/`)

- Repo root **is** the project root — no nested `adaptive-rag/` folder.
- Package manager `uv`, build backend `hatchling`, CLI framework `typer`.
- SQLite for dev/test, models written Postgres-clean so switching
  `DATABASE_URL` is a config change.
- LangGraph (Phase 4+) is orchestration only. The Policy Kernel
  (`core/policies/`, Phase 5) is plain deterministic Python with no
  LangGraph or LLM dependency (ADR 003).
- ARS learns parameters and strategy selection, never its own source code
  and never its security posture. The learnable surface is exactly the
  `LearnedPolicyType` enum; `IMMUTABLE_CONTROLS` in `learning/boundary.py`
  is the never-learnable list. Widening either is an ADR-worthy decision,
  not a code change (ADR 005).
- **Vendor HTTP APIs are called with `httpx` directly, not with vendor
  SDKs** (ADR 006, decision 1). This is not stylistic: `anthropic` 1.0.0
  depends on `httpx2` while this repo depends on `httpx`. Adding the SDK
  means migrating the whole repo's HTTP stack for one call site. The
  `StarletteDeprecationWarning` in the test output is the same split
  showing through; it is known and harmless.
- **Markdown does not go through Docling** (ADR 006, decision 2). Docling
  earns its cost where structure must be *inferred* from layout. In
  Markdown the structure is already in the bytes.
- **Benchmark ground truth is a quoted span, not a chunk ID** (ADR 007).
  Chunk IDs derive from content, so a chunk-ID dataset would be valid for
  exactly one chunking configuration and would report Recall = 0 for any
  experiment that varied chunk size.
- **Every chunk's `content` is the exact substring of the document text at
  its `char_start`/`char_end`.** This is the property the entire citation
  chain rests on, and `test_chunk_content_is_an_exact_substring_at_its_offsets`
  asserts it directly. Do not add a chunker that normalizes, re-joins, or
  rewrites text without preserving it.
- **Nothing is ever auto-substituted for a configured provider** (ADR 006,
  decision 5). An index built with an unintended embedder is
  indistinguishable from a correct one until someone measures retrieval
  quality, which is precisely when it is most expensive to discover.
- User has opted to have Claude look up current framework docs and versions
  itself before writing integration code against a new framework, rather
  than being asked each time — carry this forward.
- method.txt is the canonical source of truth over the four reference PDFs
  in the repo root — only consult those PDFs if method.txt has a gap.

## Everything important lives in the repo, not in the chat

Task list, file contents, ADR reasoning — all committed. This doc only
orients a new session quickly; it is not a substitute for reading
`docs/architecture.md`, `docs/phase-1-plan.md`, and `method.txt`.
