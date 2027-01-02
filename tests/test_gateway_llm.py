"""The gateway is simulated in memory, except where a test needs a listener that closes."""
import asyncio
import json
import time

import httpx
import pytest

from docmind import liveness
from docmind.config import CONFIG
from docmind.llm import gateway
from docmind.llm.execution import CapacityExceeded, CompletionSession, DeadlineExceeded, ProviderUnavailable
from docmind.llm.gateway import GatewayLLM
from docmind.llm.groq_client import EmptyCompletion, ModelUnavailable, get_llm

MESSAGES = [{"role": "system", "content": "rules"}, {"role": "user", "content": "question"}]


def reply(content="answer", usage=None):
    return {"choices": [{"message": {"role": "assistant", "content": content}}], "usage": usage}


@pytest.fixture
def ask(monkeypatch):
    gateway._gateway.cache_clear()
    monkeypatch.setattr(CONFIG.llm, "gateway_url", "http://gateway:8080")
    monkeypatch.setattr(CONFIG.llm, "gateway_token", "ia-docmind")
    monkeypatch.setattr(CONFIG.llm, "groq_model", "small")

    def run(handler, seconds=5.0):
        llm = GatewayLLM(transport=httpx.MockTransport(handler))
        session = CompletionSession(llm, time.monotonic() + seconds)

        async def call():
            try:
                return await session.complete(MESSAGES, temperature=0, max_tokens=9, presence_penalty=0)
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
        "model": "small", "messages": MESSAGES, "temperature": 0, "max_tokens": 9, "presence_penalty": 0}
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


@pytest.fixture
def ask_two(ask, monkeypatch):
    """Two gateways. The first does as told, the second always answers."""
    monkeypatch.setattr(CONFIG.llm, "gateway_url", "http://first:8080, http://second:8080/")

    def run(first, seconds=5.0):
        async def handler(request):
            if request.url.host == "second":
                return httpx.Response(200, json=reply("from second"))
            return await first(request)
        return ask(handler, seconds)
    return run


@pytest.mark.parametrize("failure, attempts", [
    (httpx.ConnectError("refused"), 2), (httpx.ReadError("reset"), 2), (httpx.ConnectTimeout("no route"), 2),
    (httpx.Response(503, headers={"Retry-After": "2"}), 2), (httpx.Response(502, headers={"Retry-After": "2"}), 2),
    (httpx.Response(200, json=reply("from first")), 1)])
def test_the_next_gateway_answers_when_one_is_lost(ask_two, failure, attempts):
    async def first(request):
        if isinstance(failure, Exception):
            raise failure
        return failure
    session, call = ask_two(first)
    assert call() == ("from first" if attempts == 1 else "from second")
    assert session.calls == attempts


@pytest.mark.parametrize("status, error", [(429, CapacityExceeded), (502, ProviderUnavailable)])
def test_a_refusal_or_a_failed_generation_is_not_sent_to_another_gateway(ask_two, status, error):
    async def first(request):
        return httpx.Response(status)
    session, call = ask_two(first)
    with pytest.raises(error):
        call()
    assert session.calls == 1


def test_a_question_leaves_a_gateway_that_freezes(ask_two):
    async def freeze(request):
        gateway._gateway("http://first:8080").report(answers=False)
        await asyncio.sleep(30)
    _, call = ask_two(freeze)
    assert call() == "from second"


def test_a_gateway_that_stops_in_good_order_finishes_its_questions(monkeypatch):
    monkeypatch.setattr(liveness, "CHECK_EVERY_SECONDS", 0.005)
    for module in (liveness, gateway):  # Windows reports a refused connection after two seconds.
        monkeypatch.setattr(module, "SILENT_AFTER_SECONDS", 8)
    monkeypatch.setattr(CONFIG.llm, "provider", "gateway")
    monkeypatch.setattr(CONFIG.llm, "groq_model", "small")

    async def scenario():
        async def serve(reader, writer):
            asked = (await reader.readuntil(b"\r\n\r\n")).startswith(b"POST")
            if asked:
                server.close()  # No new connections from here on.
                while not gateway._gateway(url).lost:
                    await asyncio.sleep(0.005)
                await asyncio.sleep(0.05)
            body = json.dumps(reply("finished")).encode()
            writer.write(b"HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
            await writer.drain()
            writer.close()
        server = await asyncio.start_server(serve, "127.0.0.1", 0)
        url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
        monkeypatch.setattr(CONFIG.llm, "gateway_url", url)
        watch = asyncio.create_task(gateway.watch_gateways())
        answer = await GatewayLLM().acomplete(MESSAGES, deadline=time.monotonic() + 10)
        watch.cancel()
        return answer
    assert asyncio.run(scenario()) == "finished"


def test_no_question_is_sent_to_a_lost_gateway(ask):
    async def lose_and_ask():
        gateway._gateway("http://gateway:8080").report(answers=False)
        return await GatewayLLM().acomplete(MESSAGES)
    with pytest.raises(ProviderUnavailable) as caught:
        asyncio.run(lose_and_ask())
    assert caught.value.retry_after == gateway.RETRY_AFTER_SECONDS


def test_factory_needs_an_address(monkeypatch):
    monkeypatch.setattr(CONFIG.llm, "provider", "gateway")
    monkeypatch.setattr(CONFIG.llm, "groq_model", "small")
    monkeypatch.setattr(CONFIG.llm, "gateway_url", "")
    assert not CONFIG.llm.configured
    with pytest.raises(ModelUnavailable):
        get_llm()


def ask_with(monkeypatch, failure):
    """What the API replies when answering a question ends in this failure."""
    from fastapi.testclient import TestClient

    from docmind.api import main

    class Failing:
        class retriever:
            is_empty = staticmethod(lambda: False)

        async def arun(self, question, file_ids=None):
            raise failure
    monkeypatch.setenv("DOCMIND_API_KEY", "key-for-tests")
    monkeypatch.setattr(main, "get_agent", Failing)
    with TestClient(main.app, raise_server_exceptions=False) as client:
        return client.post("/query", json={"question": "q"}, headers={"X-API-Key": "key-for-tests"})


@pytest.mark.parametrize("failure", [CapacityExceeded("full"), ProviderUnavailable("no worker")])
def test_api_tells_the_caller_when_to_retry(monkeypatch, failure):
    failure.retry_after = 3
    response = ask_with(monkeypatch, failure)
    assert response.status_code == 503
    assert response.headers["retry-after"] == "3"


@pytest.mark.parametrize("status, retry_after", [(503, 1), (502, 1), (None, gateway.RETRY_AFTER_SECONDS)])
def test_a_question_that_no_worker_started_says_when_to_retry(ask, status, retry_after):
    def handler(request):
        if status is None:
            raise httpx.ConnectError("refused")
        return httpx.Response(status, headers={"Retry-After": "1"})
    _, call = ask(handler)
    with pytest.raises(ProviderUnavailable) as caught:
        call()
    assert caught.value.retry_after == retry_after


def test_question_over_the_limit_is_refused_at_once(monkeypatch):
    from docmind.api import main

    monkeypatch.setenv("DOCMIND_MAX_ACTIVE_QUERIES", "1")
    monkeypatch.setattr(main, "_active_queries", 1)
    monkeypatch.setattr(main, "_usual_seconds", 20.3)
    response = ask_with(monkeypatch, AssertionError("must not reach the reader"))
    assert response.status_code == 503
    assert response.headers["retry-after"] == "20"
    assert main._active_queries == 1


def test_finished_question_frees_its_place(monkeypatch):
    from docmind.api import main

    assert ask_with(monkeypatch, RuntimeError("bug")).status_code == 500
    assert main._active_queries == 0


def test_lost_database_is_a_refusal_and_not_an_error(monkeypatch):
    psycopg = pytest.importorskip("psycopg")
    for failure in (psycopg.OperationalError("connection refused"), psycopg.errors.TooManyConnections("full")):
        response = ask_with(monkeypatch, failure)
        assert response.status_code == 503
        assert response.headers["retry-after"] == "5"
    assert ask_with(monkeypatch, psycopg.errors.QueryCanceled("statement timeout")).status_code == 500
