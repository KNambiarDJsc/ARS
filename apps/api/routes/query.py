"""Query endpoint.

BOUNDARY 1: an external request enters here and immediately becomes typed
domain objects. No business logic lives in this module — it resolves the
access scope, hands off to the pipeline, and shapes the response.

The response returns the `GroundedAnswer` as-is rather than a hand-rolled
dict. Every field a caller needs is already on it, with validators that
guarantee a substantive answer carries citations; re-flattening it here
would be a second place for that contract to drift.
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from agents.baseline import build_query_pipeline
from apps.api.dependencies import get_access_scope, get_db_session
from core.config import get_settings
from core.exceptions import ARIPError
from core.schemas.answer import GroundedAnswer
from core.schemas.common import AccessScope

router = APIRouter(prefix="/api/v1", tags=["query"])


class QueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=8000)
    include_trace: bool = False


class QueryResponse(BaseModel):
    answer: GroundedAnswer
    trace: list[dict[str, Any]] | None = None


@router.post("/query", response_model=QueryResponse)
async def run_query(
    request: QueryRequest,
    session: Annotated[Session, Depends(get_db_session)],
    access: Annotated[AccessScope, Depends(get_access_scope)],
) -> QueryResponse:
    settings = get_settings()
    try:
        pipeline = build_query_pipeline(session, settings)
        outcome = await pipeline.run(request.query, access)
    except ARIPError as exc:
        # 503 rather than 500: these are configuration and upstream-provider
        # failures (no index, no API key, provider down), all of which are
        # about the service's dependencies rather than the caller's request.
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return QueryResponse(
        answer=outcome.answer,
        trace=(
            [event.model_dump(mode="json") for event in outcome.trace.events]
            if request.include_trace
            else None
        ),
    )
