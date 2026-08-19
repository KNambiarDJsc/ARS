"""Request-scoped tenant/workspace/permission context.

PRINCIPLE 5: permissions are enforced before retrieval, not after. Every
retrieval/storage call that touches tenant-scoped data should read the
active `TenantContext` rather than trusting a caller-supplied tenant_id
buried in a query string.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from core.exceptions import PermissionDeniedError
from core.schemas.common import AccessScope

_current_scope: ContextVar[AccessScope | None] = ContextVar("_current_scope", default=None)


@contextmanager
def use_access_scope(scope: AccessScope) -> Iterator[AccessScope]:
    token = _current_scope.set(scope)
    try:
        yield scope
    finally:
        _current_scope.reset(token)


def current_access_scope() -> AccessScope:
    scope = _current_scope.get()
    if scope is None:
        raise PermissionDeniedError("no access scope set for this request")
    return scope


def require_permission(permission: str) -> None:
    scope = current_access_scope()
    if permission not in scope.permissions:
        raise PermissionDeniedError(f"tenant {scope.tenant_id!r} lacks permission {permission!r}")
