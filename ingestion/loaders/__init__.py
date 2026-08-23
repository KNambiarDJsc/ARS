"""Source loaders: what to ingest, never how."""

from __future__ import annotations

from ingestion.loaders.filesystem import LoadResult, load_paths

__all__ = ["LoadResult", "load_paths"]
