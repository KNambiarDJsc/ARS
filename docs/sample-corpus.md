# Sample corpus (`sample_data/`)

The corpus behind the Phase 1 definition of done:

```bash
arip ingest ./sample_data
arip query "What is the main conclusion of the document?"
```

This file lives in `docs/` rather than in `sample_data/` on purpose: a
corpus directory should contain corpus. A README sitting next to the
documents gets ingested along with them, and then a query about "the main
conclusion" retrieves the README explaining what the corpus is for — which
is a real answer to the wrong question, and exactly the kind of noise that
makes a retrieval assertion untrustworthy.

These documents are small and deliberately boring, because their job is to
make retrieval assertions *checkable*. Each carries a distinct, verifiable
fact so an integration test can assert that the right span was retrieved
and cited — not merely that some text came back.

| File | Why it is here |
|---|---|
| `edge-cache-rollout.md` | A single unambiguous conclusion, stated once, in a named section. The baseline "did the pipeline work at all" document. |
| `storage-tiering-review.md` | Overlaps `edge-cache-rollout.md` on p95 latency but reports a **different, later** number. Exercises multi-document retrieval now, and temporal supersession / conflict detection in Phase 8. |

## Known gap: no PDF here yet

Phase 1's stated path is `UPLOAD PDF → DOCLING → STRUCTURED DOCUMENT`, and
Markdown does not exercise Docling's PDF layout, table, or page-number
extraction — which is exactly where page-level provenance comes from.

Add a small text-native (not scanned) PDF to `sample_data/` before calling Phase 1 done.
The four blueprint PDFs in the repo root work as an ad-hoc check
(`arip ingest ./Adaptive_Retrieval_Intelligence_Platform.pdf`) but are too
large and too unstable to assert against in tests.

Do not commit large or licensed PDFs to it — a page or two of text-native content
is enough to prove page provenance end to end.
