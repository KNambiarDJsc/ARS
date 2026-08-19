"""LLMProvider interface.

Supports OpenAI-compatible, Anthropic-compatible, and local vLLM-compatible
backends behind one interface. Generation code (Grounded Generator,
controllers) must never import a vendor SDK directly — only this
interface — so the active model is swappable via config alone
(PRINCIPLE 7).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class LLMProvider(ABC):
    name: str
    model: str

    @abstractmethod
    async def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        **kwargs: Any,
    ) -> str:
        """Generate a completion. Implementations must NOT expose tool-use /
        function-calling here — the LLM proposes text/structured output
        only; execution always goes through the Policy Engine + Action
        Gate, never directly from a provider response."""
