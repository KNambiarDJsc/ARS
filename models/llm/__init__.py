"""LLM providers and the factory that selects one."""

from __future__ import annotations

from core.config import Settings, get_settings
from core.exceptions import ConfigurationError
from models.llm.anthropic_provider import AnthropicLLMProvider
from models.llm.base import LLMProvider
from models.llm.extractive import ExtractiveLLMProvider
from models.llm.openai_compatible import OpenAICompatibleLLMProvider

__all__ = [
    "AnthropicLLMProvider",
    "ExtractiveLLMProvider",
    "LLMProvider",
    "OpenAICompatibleLLMProvider",
    "build_llm_provider",
]


def build_llm_provider(settings: Settings | None = None) -> LLMProvider:
    settings = settings or get_settings()
    choice = settings.llm_provider.strip().lower()

    if choice == "extractive":
        return ExtractiveLLMProvider()
    if choice == "anthropic":
        return AnthropicLLMProvider(settings)
    if choice in ("openai_compatible", "openai", "vllm"):
        return OpenAICompatibleLLMProvider(settings)

    raise ConfigurationError(
        f"unknown LLM_PROVIDER={settings.llm_provider!r}; expected 'anthropic', "
        "'openai_compatible', or 'extractive'"
    )
