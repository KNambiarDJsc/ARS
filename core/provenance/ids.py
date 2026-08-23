"""Deterministic identifiers for documents, sections, and chunks.

Every ID is a UUID5 derived from stable content, which buys three things
at once:

1. **Re-ingesting the same file produces the same IDs.** Ingestion becomes
   idempotent without a lookup table, and a re-run updates rows instead of
   duplicating a corpus.
2. **IDs are valid Qdrant point IDs.** Qdrant accepts UUIDs or unsigned
   ints, so this avoids a translation layer between the `chunks` table and
   the vector payload — the same string identifies a row in both.
3. **A changed chunk gets a changed ID.** Chunk IDs derive from the content
   hash, so editing a document does not leave a stale vector wearing the ID
   of text that no longer exists.

Point 3 has a consequence worth stating: chunk IDs are *not* stable across
a re-chunk. That is intended. An evidence citation refers to specific text;
if the text moved, the citation should not silently follow it.
"""

from __future__ import annotations

import uuid

# One fixed namespace per entity kind, so a document and a chunk derived
# from the same string can never collide.
_NAMESPACE_ARIP = uuid.UUID("6f9619ff-8b86-d011-b42d-00cf4fc964ff")
_NS_DOCUMENT = uuid.uuid5(_NAMESPACE_ARIP, "document")
_NS_SECTION = uuid.uuid5(_NAMESPACE_ARIP, "section")
_NS_CHUNK = uuid.uuid5(_NAMESPACE_ARIP, "chunk")
_NS_EVIDENCE = uuid.uuid5(_NAMESPACE_ARIP, "evidence")


def document_id(tenant_id: str, source_uri: str) -> str:
    """Stable across versions of the same source.

    Derived from the URI rather than the content, so that re-ingesting an
    edited file updates the existing document row rather than creating a
    second document that happens to have the same name.
    """

    return str(uuid.uuid5(_NS_DOCUMENT, f"{tenant_id}\x00{source_uri}"))


def section_id(document_id_: str, section_path: str, order: int) -> str:
    return str(uuid.uuid5(_NS_SECTION, f"{document_id_}\x00{section_path}\x00{order}"))


def chunk_id(document_id_: str, content_hash: str, order: int) -> str:
    """Includes `order` so that a document repeating a paragraph verbatim
    produces two distinct chunks rather than one that overwrites itself."""

    return str(uuid.uuid5(_NS_CHUNK, f"{document_id_}\x00{content_hash}\x00{order}"))


def evidence_id(trace_id: str, chunk_id_: str) -> str:
    """Scoped to the trace: the same chunk retrieved by two queries is two
    pieces of evidence, each with its own score and rank."""

    return str(uuid.uuid5(_NS_EVIDENCE, f"{trace_id}\x00{chunk_id_}"))


def new_trace_id() -> str:
    """Random, not derived — two identical queries are two separate events."""

    return str(uuid.uuid4())
