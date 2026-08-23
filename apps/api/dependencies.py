"""Shared FastAPI dependencies.

The access scope is resolved here and nowhere else. Phase 1 has no
authentication, so it comes from headers with a configured default — but it
is resolved *once*, at the boundary, and passed down as a typed
`AccessScope`. When Phase 11 adds real authentication, the change is
confined to this function: nothing downstream reads a header, and nothing
downstream defaults a tenant.

`X-Tenant-Id` is trusted here precisely because it is not trusted anywhere
else. Every query, index, and ledger write is already scoped by the value
this returns, so the only thing Phase 11 has to add is proving the caller
is who the header says.
"""

from __future__ import annotations

from collections.abc import Iterator

from fastapi import Header
from sqlalchemy.orm import Session

from core.config import get_settings
from core.schemas.common import AccessScope
from storage.database.base import get_session_factory


def get_db_session() -> Iterator[Session]:
    session = get_session_factory()()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_access_scope(
    x_tenant_id: str | None = Header(default=None),
    x_workspace_id: str | None = Header(default=None),
) -> AccessScope:
    settings = get_settings()
    return AccessScope(
        tenant_id=x_tenant_id or settings.default_tenant_id,
        workspace_id=x_workspace_id or settings.default_workspace_id,
    )
