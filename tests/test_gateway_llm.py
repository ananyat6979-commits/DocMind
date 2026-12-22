"""The gateway is simulated in memory; these tests never use a network."""
import asyncio
import json
import time

import httpx
import pytest

from docmind.config import CONFIG
from docmind.llm.execution import CapacityExceeded, CompletionSession, DeadlineExceeded, ProviderUnavailable
from docmind.llm.gateway import GatewayLLM
from docmind.llm.groq_client import EmptyCompletion, ModelUnavailable, get_llm

MESSAGES = [{"role": "system", "content": "rules"}, {"role": "user", "content": "question"}]


def reply(content="answer", usage=None):
    return {"choices": [{"message": {"role": "assistant", "content": content}}], "usage": usage}


@pytest.fixture
def ask(monkeypatch):
    monkeypatch.setattr(CONFIG.llm, "gateway_url", "http://gateway:8080")
    monkeypatch.setattr(CONFIG.llm, "gateway_token", "ia-docmind")
    monkeypatch.setattr(CONFIG.llm, "groq_model", "small")

    def run(handler, seconds=5.0):
        llm = GatewayLLM(transport=httpx.MockTransport(handler))
        session = CompletionSession(llm, time.monotonic() + seconds)

        async def call():
            try:
                return await session.complete(MESSAGES, temperature=0, max_tokens=9)
            finally:
                await llm.aclose()
        return session, lambda: asyncio.run(call())
    return run


def test_request_keeps_roles_and_reply_is_accounted(ask):
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json=reply(usage={"prompt_tokens": 7, "completion_tokens": 2}))
    session, call = ask(handler)
    assert call() == "answer"
    assert json.loads(seen[0].content) == {
        "model": "small", "messages": MESSAGES, "temperature": 0, "max_tokens": 9}
    assert seen[0].headers["authorization"] == "Bearer ia-docmind"
    assert session.usage() == {"prompt_tokens": 7, "completion_tokens": 2, "usage_unknown_calls": 0}


def test_missing_usage_is_unknown_not_zero(ask):
    session, call = ask(lambda request: httpx.Response(200, json=reply()))
    call()
    assert session.usage()["usage_unknown_calls"] == 1


def test_a_full_gateway_is_reported_with_its_retry_time_and_not_retried(ask):
    session, call = ask(lambda request: httpx.Response(429, headers={"Retry-After": "3"}))
    with pytest.raises(CapacityExceeded) as caught:
        call()
    assert caught.value.retry_after == 3
    assert session.calls == 1 and session.records[0]["status"] == "error"


@pytest.mark.parametrize("response, error", [
    (httpx.Response(502, json={"error": "worker unreachable"}), ProviderUnavailable),
    (httpx.Response(504), DeadlineExceeded),
    (httpx.Response(200, text="not json"), ProviderUnavailable),
    (httpx.Response(200, json={"choices": []}), ProviderUnavailable),
    (httpx.Response(200, json=reply(content="")), EmptyCompletion),
])
def test_failed_replies_are_typed(ask, response, error):
    _, call = ask(lambda request: response)
    with pytest.raises(error):
        call()


def test_unreachable_gateway_is_typed(ask):
    def refuse(request):
        raise httpx.ConnectError("refused")
    _, call = ask(refuse)
    with pytest.raises(ProviderUnavailable):
        call()


def test_a_silent_gateway_is_cut_off_at_the_query_deadline(ask):
    async def hang(request):
        await asyncio.sleep(30)
    _, call = ask(hang, seconds=0.05)
    started = time.monotonic()
    with pytest.raises(DeadlineExceeded):
        call()
    assert time.monotonic() - started < 5


def test_factory_needs_an_address(monkeypatch):
    monkeypatch.setattr(CONFIG.llm, "provider", "gateway")
    monkeypatch.setattr(CONFIG.llm, "groq_model", "small")
    monkeypatch.setattr(CONFIG.llm, "gateway_url", "")
    assert not CONFIG.llm.configured
    with pytest.raises(ModelUnavailable):
        get_llm()


def test_api_tells_the_caller_when_to_retry(monkeypatch):
    from fastapi.testclient import TestClient

    from docmind.api import main

    class Busy:
        class retriever:
            is_empty = staticmethod(lambda: False)

        async def arun(self, question, file_ids=None):
            error = CapacityExceeded("full")
            error.retry_after = 3
            raise error
    monkeypatch.setenv("DOCMIND_API_KEY", "key-for-tests")
    monkeypatch.setattr(main, "get_agent", Busy)
    with TestClient(main.app) as client:
        response = client.post("/query", json={"question": "q"}, headers={"X-API-Key": "key-for-tests"})
    assert response.status_code == 503
    assert response.headers["retry-after"] == "3"
