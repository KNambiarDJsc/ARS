"""Grounded generation (BOUNDARY 7): EvidencePacket in, cited answer out."""

from __future__ import annotations

from agents.generation.citations import CitationResolution, resolve
from agents.generation.grounded import GenerationOutcome, GroundedGenerator
from agents.generation.prompts import ABSTENTION_MARKER, SYSTEM_PROMPT, build_user_prompt

__all__ = [
    "ABSTENTION_MARKER",
    "CitationResolution",
    "GenerationOutcome",
    "GroundedGenerator",
    "SYSTEM_PROMPT",
    "build_user_prompt",
    "resolve",
]
