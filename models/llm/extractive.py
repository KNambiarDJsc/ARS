"""Extractive generator: answers by quoting the evidence, with no network.

This is a real grounded generator, not a mock. It reads the evidence blocks
out of the prompt, scores each sentence against the question, and returns
the best-supported sentences verbatim with their `[E]` citations attached.
Its answers are stilted and it cannot synthesize across two sources — but
every sentence it emits actually appears in the evidence, and every
citation it attaches actually supports the sentence it is attached to. On
faithfulness it is stricter than any LLM.

What it exists for: `make test` and `arip query` must work with no
`LLM_API_KEY`, and Phase 1 owes a working pipeline rather than a good
writer. A citation test that passes here is testing the plumbing —
retrieval, evidence assembly, citation parsing, trace — which is precisely
what Phase 1 is responsible for. Fluency arrives with a real model and is
measured in Phase 2.

Selected with `LLM_PROVIDER=extractive`. Never substituted automatically.
"""

from __future__ import annotations

import re
from typing import Any

from core.text.evidence_format import parse_blocks, parse_question
from models.llm.base import LLMProvider

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_WORD_RE = re.compile(r"[a-z0-9]+(?:[.\-_][a-z0-9]+)*")

# Words carrying no topical signal. Kept short on purpose: an aggressive
# stopword list would strip "no", "not", and "before", which change what a
# sentence means.
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
        "has", "have", "how", "in", "is", "it", "its", "of", "on", "or",
        "that", "the", "this", "to", "was", "were", "what", "when",
        "where", "which", "who", "why", "with",
    }
)  # fmt: skip

_MAX_SENTENCES = 3


class ExtractiveLLMProvider(LLMProvider):
    name = "extractive"
    model = "extractive"

    async def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        **kwargs: Any,
    ) -> str:
        blocks = parse_blocks(user_prompt)
        if not blocks:
            return "I don't have evidence to answer that."

        question_terms = _terms(parse_question(user_prompt))

        scored: list[tuple[float, int, int, str]] = []
        for block in blocks:
            for position, sentence in enumerate(_sentences(block.text)):
                score = _score(sentence, question_terms)
                if score > 0:
                    scored.append((score, block.index, position, sentence))

        if not scored:
            return "I don't have evidence to answer that."

        # Sort by score, then by evidence rank, then by position — so a tie
        # resolves toward better-ranked evidence and earlier text rather
        # than arbitrarily.
        scored.sort(key=lambda row: (-row[0], row[1], row[2]))

        chosen: list[tuple[int, str]] = []
        seen: set[str] = set()
        for _score_value, block_index, _position, sentence in scored:
            key = sentence.lower().strip()
            if key in seen:
                continue
            seen.add(key)
            chosen.append((block_index, sentence))
            if len(chosen) >= _MAX_SENTENCES:
                break

        return " ".join(f"{sentence.strip()} [E{block_index}]" for block_index, sentence in chosen)


def _sentences(text: str) -> list[str]:
    # Collapse the newlines Markdown leaves inside a paragraph, so a
    # sentence split across two source lines is scored as one sentence.
    flattened = " ".join(text.split())
    return [part.strip() for part in _SENTENCE_SPLIT.split(flattened) if part.strip()]


def _terms(text: str) -> set[str]:
    return {word for word in _WORD_RE.findall(text.lower()) if word not in _STOPWORDS}


def _score(sentence: str, question_terms: set[str]) -> float:
    if not question_terms:
        return 0.0
    sentence_terms = _terms(sentence)
    if not sentence_terms:
        return 0.0
    overlap = len(sentence_terms & question_terms)
    if overlap == 0:
        return 0.0
    # Normalized by question coverage, then lightly penalized for length,
    # so a rambling sentence containing every term does not beat a precise
    # one that answers the question.
    coverage = overlap / len(question_terms)
    return coverage / (1.0 + len(sentence_terms) / 100.0)
