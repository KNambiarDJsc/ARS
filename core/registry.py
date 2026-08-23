"""A named registry of component factories.

`method.txt` asks for five registries — chunking, embedding, retriever,
reranker, controller. They are all the same structure, so the structure
lives here once and each package registers into its own instance.

Why a registry rather than a factory function with an `if` chain: an
experiment config is data (`{"chunker": "recursive", "parameters": {...}}`),
and the runner has to turn that data into components without knowing what
components exist. An `if` chain would put every experiment-time choice into
the composition root, which is the thing that has to stay small.

Two properties the laboratory depends on:

- **Registration is explicit and duplicate-free.** Two implementations
  claiming the same name is a programming error, not a last-one-wins race,
  because it would silently change what an experiment measured.
- **An unknown name lists what *is* known.** Experiment configs are
  hand-written; a typo should say `unknown chunker 'recursiv' (known:
  recursive, sentence)` rather than raising a bare KeyError three frames
  deep.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

from core.exceptions import ConfigurationError


class Registry[T]:
    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._factories: dict[str, Callable[..., T]] = {}

    def register(self, name: str, factory: Callable[..., T]) -> Callable[..., T]:
        """Register `factory` under `name`. Usable as a decorator."""

        key = name.strip().lower()
        if not key:
            raise ConfigurationError(f"cannot register a {self.kind} with an empty name")
        if key in self._factories:
            raise ConfigurationError(
                f"{self.kind} {key!r} is already registered by "
                f"{self._factories[key]!r}; two implementations under one name would "
                f"silently change what an experiment measured"
            )
        self._factories[key] = factory
        return factory

    def create(self, name: str, /, **kwargs: Any) -> T:
        key = name.strip().lower()
        factory = self._factories.get(key)
        if factory is None:
            raise ConfigurationError(
                f"unknown {self.kind} {name!r}; known: {', '.join(self.names()) or '(none)'}"
            )
        return factory(**kwargs)

    def names(self) -> list[str]:
        return sorted(self._factories)

    def __contains__(self, name: str) -> bool:
        return name.strip().lower() in self._factories

    def __iter__(self) -> Iterator[str]:
        return iter(self.names())

    def __len__(self) -> int:
        return len(self._factories)
