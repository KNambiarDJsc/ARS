"""FastAPI application entrypoint (BOUNDARY 1: External request -> API
Gateway).

Phase 0 exposes only `/api/v1/health`. The rest of the API surface listed
in method.txt (documents, query, traces, evaluations, experiments, wiki)
lands with the phases that implement their backing services — see
docs/architecture.md for the phase-by-phase status.
"""

from __future__ import annotations

import time
from contextlib import asynccontextmanager

from fastapi import FastAPI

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


@app.get("/api/v1/health")
async def health() -> dict:
    settings = get_settings()
    return {
        "status": "ok",
        "env": settings.arip_env.value,
        "uptime_seconds": round(time.monotonic() - _start_time, 3),
    }
