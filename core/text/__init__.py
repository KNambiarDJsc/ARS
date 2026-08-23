"""Text utilities shared by ingestion, retrieval, and generation.

Nothing here knows about documents, chunks, or evidence — these are the
primitives those layers are built from. The one exception is
`evidence_format`, which lives here because three layers must agree on it.
"""

from __future__ import annotations

from core.text.tokens import estimate_tokens, truncate_to_tokens

__all__ = ["estimate_tokens", "truncate_to_tokens"]
