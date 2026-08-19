# 004 — Observability and security foundations

Status: Accepted (Phase 0)

## Decision

- **Logging**: `structlog` wrapping the stdlib `logging` module via
  `ProcessorFormatter`, configured once in `core/telemetry/logging.py`.
  Console renderer in dev (`LOG_FORMAT=console`), JSON renderer in
  prod/CI (`LOG_FORMAT=json`). Every module calls `get_logger(__name__)`
  — never `print()` or a bare `logging.getLogger()`.
- **Tracing**: OpenTelemetry SDK configured in `core/telemetry/tracing.py`.
  No exporter is attached unless `OTEL_EXPORTER_OTLP_ENDPOINT` is set, so
  `make test`/`make dev` never depend on a running collector. Prometheus/
  Grafana wiring is explicitly Phase 11 (production hardening), not built
  now.
- **Path safety**: `core/security/path_safety.safe_join` is the only
  sanctioned way to turn a caller-influenced string into a filesystem path
  under the object store root. It rejects `..`, NUL bytes, and absolute
  path components, then re-validates the resolved path is still under
  root. `LocalFileSystemObjectStore` uses it for every read/write.
- **Tenant context**: `core/security/tenant_context.py` provides a
  contextvar-based `AccessScope` (`use_access_scope` / `current_access_scope`
  / `require_permission`) so retrieval/storage code can assert tenant scope
  without threading a parameter through every call — but every
  `Document`/`Chunk` schema still carries its own `AccessScope` explicitly
  (defense in depth; the contextvar is a convenience, not the sole
  enforcement point).

## Why

Skill requirement: "structured logging", "OpenTelemetry foundation", and
"security primitives" are explicit Phase 0 deliverables, and the skill's
non-negotiable rules require tenant/permission enforcement *before*
retrieval and treat retrieved documents as untrusted data (path traversal
via document filenames/URIs is a concrete instance of that).

## Consequences

- Adding Prometheus metrics later is additive (a second OTel exporter),
  not a rewrite.
- Any future code that builds a filesystem path from document/user input
  must route through `safe_join` — flagged in code review, not just here.
