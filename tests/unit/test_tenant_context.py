from __future__ import annotations

import pytest

from core.exceptions import PermissionDeniedError
from core.schemas.common import AccessScope
from core.security import current_access_scope, require_permission, use_access_scope


def test_no_scope_raises():
    with pytest.raises(PermissionDeniedError):
        current_access_scope()


def test_scope_is_scoped_to_context_manager():
    scope = AccessScope(tenant_id="acme", permissions=("read_documents",))
    with use_access_scope(scope):
        assert current_access_scope().tenant_id == "acme"
        require_permission("read_documents")

    with pytest.raises(PermissionDeniedError):
        current_access_scope()


def test_require_permission_denies_missing_permission():
    scope = AccessScope(tenant_id="acme", permissions=("read_documents",))
    with use_access_scope(scope), pytest.raises(PermissionDeniedError):
        require_permission("execute_action")
