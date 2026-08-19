"""OpenTelemetry foundation.

Provides a process-wide `TracerProvider`. Exports to OTLP when
`OTEL_EXPORTER_OTLP_ENDPOINT` is set; otherwise spans are recorded
in-process only (no-op exporter) so `make dev`/`make test` never depend on
a running collector. Prometheus/Grafana wiring is future work (Phase 11).
"""

from __future__ import annotations

from opentelemetry import trace
from opentelemetry.sdk.resources import SERVICE_NAME, Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor

from core.config import Settings, get_settings

_configured = False


def configure_tracing(settings: Settings | None = None) -> None:
    global _configured
    if _configured:
        return
    settings = settings or get_settings()

    provider = TracerProvider(resource=Resource.create({SERVICE_NAME: "arip"}))

    if settings.otel_exporter_otlp_endpoint:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        provider.add_span_processor(
            SimpleSpanProcessor(OTLPSpanExporter(endpoint=settings.otel_exporter_otlp_endpoint))
        )

    trace.set_tracer_provider(provider)
    _configured = True


def get_tracer(name: str = "arip") -> trace.Tracer:
    if not _configured:
        configure_tracing()
    return trace.get_tracer(name)
