"""FastAPI application entrypoint (BOUNDARY 1: External request -> API
Gateway).

Phase 1 exposes `/api/v1/health`, `/api/v1/query`, and `/api/v1/documents`.
The rest of the surface listed in method.txt (traces, evaluations,
experiments, wiki) lands with the phases that implement their backing
services — see docs/architecture.md for the phase-by-phase status.
"""

from __future__ import annotations

import time
from contextlib import asynccontextmanager

from fastapi import FastAPI

from apps.api.routes import documents, query
from core.config import get_settings
from core.telemetry import configure_logging, configure_tracing, get_logger

_start_time = time.monotonic()


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    configure_logging(settings)
    configure_tracing(settings)
    get_logger(__name__).info("arip.api.startup", env=settings.arip_env.value)
    yield


app = FastAPI(
    title="ARIP API",
    description="Adaptive Retrieval Intelligence Platform",
    version="0.1.0",
    lifespan=lifespan,
)


app.include_router(query.router)
app.include_router(documents.router)


@app.get("/api/v1/health")
async def health() -> dict:
    settings = get_settings()
    return {
        "status": "ok",
        "env": settings.arip_env.value,
        "uptime_seconds": round(time.monotonic() - _start_time, 3),
    }
