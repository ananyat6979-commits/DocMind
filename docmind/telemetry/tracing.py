"""Optional OpenTelemetry export of request traces and request durations.

Off unless OTEL_EXPORTER_OTLP_ENDPOINT is set. While off, the OpenTelemetry
packages in locks/telemetry.txt are not needed. Questions, document text and
user names are never recorded.
"""
import logging
import os
import uuid
from contextlib import contextmanager
from functools import lru_cache
from typing import Any, Iterator, NamedTuple

logger = logging.getLogger(__name__)


class _Exporters(NamedTuple):
    tracer: Any
    duration: Any


@lru_cache(maxsize=1)
def _exporters() -> _Exporters | None:
    if not os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT"):
        return None
    try:
        from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.metrics import MeterProvider
        from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
    except ImportError:
        logger.warning("Telemetry export is off: install locks/telemetry.txt")
        return None
    # Each API process reports separately, so equal series do not overwrite each other.
    resource = Resource.create({"service.name": "docmind", "service.instance.id": uuid.uuid4().hex})
    traces = TracerProvider(resource=resource)
    traces.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    metrics = MeterProvider(resource=resource, metric_readers=[
        PeriodicExportingMetricReader(OTLPMetricExporter(), export_interval_millis=5000)])
    duration = metrics.get_meter("docmind").create_histogram(
        "docmind.request.duration", unit="s", description="Time from request to reply",
        explicit_bucket_boundaries_advisory=[.05, .1, .25, .5, 1, 2, 4, 8, 15, 30, 60])
    return _Exporters(traces.get_tracer("docmind"), duration)


@contextmanager
def span(name: str, kind: str = "internal", **attributes: str | int | float | bool) -> Iterator[Any]:
    """Time a step. Yields the span, or None when export is off."""
    exporters = _exporters()
    if exporters is None:
        yield None
        return
    from opentelemetry.trace import SpanKind
    with exporters.tracer.start_as_current_span(name, kind=SpanKind[kind.upper()], attributes=attributes) as current:
        yield current


def trace_headers() -> dict[str, str]:
    """Headers that let the next service continue this trace."""
    if _exporters() is None:
        return {}
    from opentelemetry.propagate import inject
    headers: dict[str, str] = {}
    inject(headers)
    return headers


def record_request(route: str, status: int, seconds: float) -> None:
    exporters = _exporters()
    if exporters is not None:
        exporters.duration.record(seconds, {"route": route, "status": str(status)})
