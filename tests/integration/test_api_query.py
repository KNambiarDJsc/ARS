"""API surface for Phase 1: /documents and /query.

BOUNDARY 1 — a request enters, becomes typed domain objects, and the
response is the `GroundedAnswer` itself rather than a hand-rolled dict that
could drift from it.
"""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from apps.api.main import app

SAMPLE_DATA = Path(__file__).resolve().parents[2] / "sample_data"


def test_ingest_then_query_over_http(offline_settings) -> None:
    with TestClient(app) as client:
        ingested = client.post("/api/v1/documents", json={"path": str(SAMPLE_DATA)})
        assert ingested.status_code == 200, ingested.text

        body = ingested.json()
        assert body["documents"] == 2
        assert body["chunks"] > 0
        assert body["failed"] == []

        answered = client.post(
            "/api/v1/query",
            json={"query": "What is the main conclusion of the document?"},
        )
        assert answered.status_code == 200, answered.text

        answer = answered.json()["answer"]
        assert answer["abstained"] is False
        assert answer["citations"]
        assert answer["trace_id"]
        assert answer["latency"]["total_ms"] > 0
        assert {s["retrieval_method"] for s in answer["retrieval_summary"]} == {"bm25", "dense"}


def test_the_trace_is_opt_in(offline_settings) -> None:
    """A trace is large and mostly useful when debugging; it should not be
    on every response by default."""

    with TestClient(app) as client:
        client.post("/api/v1/documents", json={"path": str(SAMPLE_DATA)})

        without = client.post("/api/v1/query", json={"query": "conclusion"})
        assert without.json()["trace"] is None

        with_trace = client.post(
            "/api/v1/query", json={"query": "conclusion", "include_trace": True}
        )
        events = with_trace.json()["trace"]
        assert events
        assert {event["event"] for event in events} >= {"query", "generation"}


def test_a_tenant_header_scopes_the_query(offline_settings) -> None:
    with TestClient(app) as client:
        client.post("/api/v1/documents", json={"path": str(SAMPLE_DATA)})

        other = client.post(
            "/api/v1/query",
            json={"query": "What is the main conclusion of the document?"},
            headers={"X-Tenant-Id": "someone-else"},
        )

        assert other.status_code == 200
        assert other.json()["answer"]["abstained"] is True


def test_a_bad_ingest_path_is_a_client_error(offline_settings) -> None:
    with TestClient(app) as client:
        response = client.post("/api/v1/documents", json={"path": "./does-not-exist"})

        assert response.status_code == 400
        assert "does not exist" in response.json()["detail"]


def test_an_empty_query_is_rejected_before_it_reaches_the_pipeline(offline_settings) -> None:
    with TestClient(app) as client:
        assert client.post("/api/v1/query", json={"query": ""}).status_code == 422
