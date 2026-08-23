"""Document ingestion endpoint.

Ingests a server-side path rather than an upload. That is a deliberate
Phase 1 limitation, not an oversight: accepting uploads means owning
upload size limits, content-type sniffing, virus scanning, and a quarantine
path, none of which Phase 1 has and all of which are worse to add
retroactively than to defer. The path is still resolved through
`core.security.path_safety`, so this endpoint cannot be used to read an
arbitrary file off the host.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from agents.baseline import build_ingestion_pipeline
from apps.api.dependencies import get_access_scope, get_db_session
from core.config import get_settings
from core.exceptions import ARIPError
from core.schemas.common import AccessScope

router = APIRouter(prefix="/api/v1", tags=["documents"])


class IngestRequest(BaseModel):
    path: str = Field(min_length=1, description="Server-side path to a file or directory.")


class IngestResponse(BaseModel):
    documents: int
    chunks: int
    embedded: int
    skipped: list[str]
    failed: list[str]
    index_generation_id: str | None
    duration_ms: float


@router.post("/documents", response_model=IngestResponse)
async def ingest_documents(
    request: IngestRequest,
    session: Annotated[Session, Depends(get_db_session)],
    access: Annotated[AccessScope, Depends(get_access_scope)],
) -> IngestResponse:
    settings = get_settings()
    try:
        pipeline = build_ingestion_pipeline(session, settings)
        report = await pipeline.ingest(Path(request.path), access)
    except ARIPError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return IngestResponse(
        documents=report.documents,
        chunks=report.chunks,
        embedded=report.embedded,
        skipped=[f"{path}: {reason}" for path, reason in report.skipped_files],
        failed=[f"{path}: {reason}" for path, reason in report.failed],
        index_generation_id=report.index_generation_id,
        duration_ms=report.duration_ms,
    )
