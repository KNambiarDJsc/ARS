"""ARIP exception hierarchy.

Catch `ARIPError` at API/CLI boundaries; catch specific subclasses in
policy/retrieval/verification code so failures are handled deliberately
rather than papered over with a bare `except Exception`.
"""

from __future__ import annotations


class ARIPError(Exception):
    """Base class for all ARIP-raised exceptions."""


class ConfigurationError(ARIPError):
    """Invalid or missing configuration."""


class PermissionDeniedError(ARIPError):
    """A request tried to access data outside its tenant/workspace scope."""


class PathTraversalError(ARIPError):
    """A file path attempted to escape its allowed root."""


class PolicyRejectedError(ARIPError):
    """The Policy Engine rejected a proposed action."""


class ActionGateDeniedError(ARIPError):
    """The Action Gate refused to authorize an action the policy allowed
    (e.g. state changed between decision and execution)."""


class RetrievalBranchError(ARIPError):
    """A single retrieval branch failed. Callers must record this in the
    trace, not silently interpret it as an empty result."""


class RetrievalTimeoutError(RetrievalBranchError):
    """A retrieval branch exceeded its latency budget and was cancelled."""


class VerificationFailedError(ARIPError):
    """Deterministic evidence verification failed past the recovery budget."""


class BudgetExhaustedError(ARIPError):
    """A bounded-agent budget (hops, actions, latency, context tokens) was
    exhausted before the answer contract was satisfied."""


class IndexGenerationError(ARIPError):
    """Index build/validate/benchmark/publish failed."""


class DocumentParsingError(ARIPError):
    """Document parsing/ingestion failed."""


class ProviderError(ARIPError):
    """An external model/embedding/rerank provider failed or returned a
    response we could not interpret.

    Distinct from `ConfigurationError` (missing key, unknown provider name),
    which is the caller getting it wrong rather than the provider."""
