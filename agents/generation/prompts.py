"""Prompts for grounded generation.

The system prompt does one job: make the model's only permitted source of
fact the evidence in front of it, and make abstention a normal outcome
rather than a failure. Most hallucination in a RAG system is not the model
inventing things from nothing — it is the model filling a gap in the
evidence with something it knows, because nothing told it that leaving the
gap was allowed.

Note what is *not* in the prompt: no instruction to be helpful, no
persona, no encouragement to be comprehensive. Each of those competes with
faithfulness, and faithfulness is the one property Phase 6's verifier will
have to check mechanically.
"""

from __future__ import annotations

from core.schemas.evidence import EvidencePacket
from core.text.evidence_format import (
    EVIDENCE_HEADER,
    QUESTION_PREFIX,
    render_block,
    render_evidence,
)

SYSTEM_PROMPT = """You answer questions strictly from the evidence provided.

Rules:
1. Use only the evidence given. If the evidence does not answer the
   question, say so plainly and stop. Do not use outside knowledge, and do
   not guess.
2. Cite every factual sentence with the marker of the evidence that
   supports it, like [E1]. A sentence supported by two pieces of evidence
   carries both, like [E1][E3].
3. Never cite an evidence marker that is not in the evidence below.
4. Quote figures, names, and dates exactly as the evidence states them.
5. If two pieces of evidence disagree, say that they disagree and cite
   both. Do not silently pick one.
6. Be brief. Answer the question asked, and nothing adjacent to it.

If you cannot answer from the evidence, reply with exactly:
INSUFFICIENT EVIDENCE: <one sentence saying what is missing>"""

ABSTENTION_MARKER = "INSUFFICIENT EVIDENCE:"


def build_user_prompt(packet: EvidencePacket) -> str:
    """Render the question and evidence in the shared wire format.

    Question first, then evidence. A model that reads the question before
    the evidence attends to the evidence differently — and it means the
    extractive provider can recover the question without a second field.
    """

    blocks = [
        render_block(index, item.source_uri, item.source_span, item.content)
        for index, item in enumerate(packet.items, start=1)
    ]
    return f"{QUESTION_PREFIX}{packet.query}\n\n{EVIDENCE_HEADER}\n\n{render_evidence(blocks)}"
