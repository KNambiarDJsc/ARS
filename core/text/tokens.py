"""Token estimation for chunk sizing and context budgeting.

Deliberately called *estimate*. This uses `cl100k_base`, which is the
tokenizer of neither Voyage nor Anthropic, and the difference is real: the
count here can be off by a few percent against what either provider
actually bills.

That is accepted because of what the number is used for. Chunk boundaries
and the context budget need a count that is fast, offline, deterministic,
and identical across the ingest path and the query path. An exact
per-vendor count would need a network call at chunk time and would change
chunk boundaries whenever the model changed — which would silently
invalidate every index built before the switch.

If exact accounting is ever needed (billing, a hard context limit), get it
from the provider response, not from here. See
`docs/decisions/006-phase-1-stack.md`, decision 4.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Any

# Rough average for English prose under BPE tokenizers. Only ever reached
# when tiktoken is unavailable; kept as a named constant so nobody reads it
# as a tuned value.
_FALLBACK_CHARS_PER_TOKEN = 4.0

_ENCODING_NAME = "cl100k_base"


@lru_cache(maxsize=1)
def _encoder() -> Any | None:
    """The tiktoken encoding, or None if tiktoken is not installed.

    Cached because loading the BPE ranks is the expensive part and the
    ingest path calls this once per chunk boundary.
    """

    try:
        import tiktoken
    except ImportError:  # pragma: no cover - exercised only without tiktoken
        return None
    try:
        return tiktoken.get_encoding(_ENCODING_NAME)
    except Exception:  # pragma: no cover - corrupt/unavailable rank files
        return None


def estimate_tokens(text: str) -> int:
    """Estimated token count for `text`. Never negative; empty text is 0."""

    if not text:
        return 0
    encoder = _encoder()
    if encoder is not None:
        # disallowed_special=() so that a document containing the literal
        # text "<|endoftext|>" is counted rather than raising.
        return len(encoder.encode(text, disallowed_special=()))
    return max(1, math.ceil(len(text) / _FALLBACK_CHARS_PER_TOKEN))


def truncate_to_tokens(text: str, max_tokens: int) -> str:
    """Return the longest prefix of `text` within `max_tokens`.

    Used by the context optimizer as a last-resort guard. Preferring to
    drop a whole evidence item over truncating one is the optimizer's job;
    by the time this is called, the decision to cut mid-item has been made
    deliberately.
    """

    if max_tokens <= 0:
        return ""
    encoder = _encoder()
    if encoder is not None:
        tokens = encoder.encode(text, disallowed_special=())
        if len(tokens) <= max_tokens:
            return text
        return encoder.decode(tokens[:max_tokens])

    max_chars = int(max_tokens * _FALLBACK_CHARS_PER_TOKEN)
    return text if len(text) <= max_chars else text[:max_chars]
