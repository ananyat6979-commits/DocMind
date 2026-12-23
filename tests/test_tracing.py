"""Spans are collected in memory. Nothing is exported over a network."""
import httpx
import pytest
from fastapi.testclient import TestClient

from docmind.agent.reader import CitedReader
from docmind.api import main
from docmind.config import CONFIG
from docmind.llm.gateway import GatewayLLM
from docmind.retrieval.hybrid import HybridRetriever
from docmind.telemetry import tracing
from tests.conftest import ALPHA

HEADERS = {"X-API-Key": "key-for-tests"}


def test_without_an_endpoint_nothing_is_recorded(monkeypatch):
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    tracing._exporters.cache_clear()
    with tracing.span("step") as current:
        assert current is None
        assert tracing.trace_headers() == {}


def test_one_question_is_one_trace_that_reaches_the_gateway(monkeypatch):
    sdk = pytest.importorskip("opentelemetry.sdk.trace")
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    memory = InMemorySpanExporter()
    provider = sdk.TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(memory))
    durations = []

    class Duration:
        def record(self, seconds, labels):
            durations.append(labels)
    exporters = tracing._Exporters(provider.get_tracer("test"), Duration())
    monkeypatch.setattr(tracing, "_exporters", lambda: exporters)

    sent = []

    def gateway(request):
        sent.append(request.headers["traceparent"])
        content = '{"abstained":true,"short_answer":"","claims":[]}'
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})
    monkeypatch.setattr(CONFIG.llm, "gateway_url", "http://gateway")
    monkeypatch.setattr(CONFIG.llm, "groq_model", "small")
    monkeypatch.setenv("DOCMIND_API_KEY", "key-for-tests")
    with TestClient(main.app) as client:
        reader = CitedReader(HybridRetriever(main.get_store()), GatewayLLM(transport=httpx.MockTransport(gateway)))
        monkeypatch.setattr(main, "get_agent", lambda: reader)
        client.post("/upload", files={"file": ("a.txt", ALPHA.encode(), "text/plain")}, headers=HEADERS)
        memory.clear()
        durations.clear()
        assert client.post("/query", json={"question": "coolant limit"}, headers=HEADERS).status_code == 200
        assert client.get("/secret-path", headers=HEADERS).status_code == 404

    spans = {s.name: s for s in memory.get_finished_spans()}
    question = spans["POST /query"]
    for step in ("retrieve", "generate", "check_quotes", "save_draft"):
        assert spans[step].context.trace_id == question.context.trace_id
        assert spans[step].parent.span_id == question.context.span_id
    assert sent[0].split("-")[1:3] == [f"{spans['generate'].context.trace_id:032x}",
                                       f"{spans['generate'].context.span_id:016x}"]
    assert durations == [{"route": "/query", "status": "200"}, {"route": "unmatched", "status": "404"}]
