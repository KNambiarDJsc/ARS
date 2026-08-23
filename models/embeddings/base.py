"""EmbeddingProvider interface.

Provider-agnostic by design (PRINCIPLE 7): retrieval logic depends only on
this interface, never on a specific vendor SDK. Initial adapters
(Voyage4Large/Voyage4/Voyage4Lite, optional Jina) are added in Phase 1;
Qwen and other Chinese-origin embedding models are explicitly disallowed by
project policy — see docs/decisions.

`input_type` must be "document" when embedding chunks and "query" when
embedding a user query — Voyage's API distinguishes these for asymmetric
retrieval quality.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Literal


class EmbeddingProvider(ABC):
    name: str
    dimension: int

    @property
    @abstractmethod
    def version(self) -> str:
        """Identifier recorded on every chunk this provider embeds.

        Must change whenever the produced vectors would change — model or
        dimension. This is what lets an index generation be checked for
        consistency instead of assumed to be consistent.
        """

    @abstractmethod
    async def embed(
        self, texts: list[str], input_type: Literal["document", "query"]
    ) -> list[list[float]]:
        """Embed a batch of texts and return one vector per input, in order.

        Order is a hard contract: callers zip the result against their
        chunk list. A provider that reorders or drops rows silently
        misattributes every downstream citation."""
