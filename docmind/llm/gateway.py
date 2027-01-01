"""Reader calls through an OpenAI-compatible inference gateway such as Stratum.

The gateway owns queueing, routing and retries, so this client asks one gateway,
within the query deadline, and reports a refusal as what it is. It turns to the
next gateway only when one is lost or has no worker.
"""
import asyncio
import json
import ssl
import time
from functools import lru_cache, partial
from typing import Any

import httpx

from docmind.config import CONFIG
from docmind.liveness import SILENT_AFTER_SECONDS, Service, ServiceClosed, ServiceLost
from docmind.llm.base import BaseLLM
from docmind.llm.execution import CapacityExceeded, DeadlineExceeded, ProviderUnavailable
from docmind.llm.groq_client import EmptyCompletion, ModelUnavailable, _retry_after, clean_completion
from docmind.telemetry.tracing import trace_headers

DEFAULT_TIMEOUT_SECONDS = 30.0
CONNECT_TIMEOUT_SECONDS = 2.0
RETRY_AFTER_SECONDS = 5.0


class GatewayLost(ProviderUnavailable):
    """This gateway returned no answer. A generation changes nothing, so another may be asked."""
    retry_after = RETRY_AFTER_SECONDS


def _urls() -> list[str]:
    return [url.strip().rstrip("/") for url in CONFIG.llm.gateway_url.split(",") if url.strip()]


@lru_cache(maxsize=16)
def _gateway(url: str) -> Service:
    return Service(f"Gateway {url}")


@lru_cache(maxsize=1)
def _tls() -> ssl.SSLContext:
    """Shared, because loading the certificates takes about 30 ms for every new client."""
    return httpx.create_ssl_context(trust_env=False)


def _refused(exc: BaseException | None) -> bool:
    while exc is not None and not isinstance(exc, ConnectionRefusedError):
        exc = exc.__cause__ or exc.__context__
    return exc is not None


async def watch_gateways() -> None:
    """Check every configured gateway until cancelled. Any reply counts as an answer."""
    if CONFIG.llm.provider != "gateway":
        return
    async with httpx.AsyncClient(verify=_tls(), trust_env=False, timeout=SILENT_AFTER_SECONDS) as client:
        async def check(url: str) -> None:
            try:
                await client.get(f"{url}/health")
            except httpx.ConnectError as exc:
                raise ServiceClosed(url) if _refused(exc) else exc
        await asyncio.gather(*(_gateway(url).watch(partial(check, url)) for url in _urls()))


class GatewayLLM(BaseLLM):
    """One instance belongs to one query session."""

    def __init__(self, model: str | None = None, transport: httpx.AsyncBaseTransport | None = None):
        self._model = model or CONFIG.llm.groq_model
        if not CONFIG.llm.gateway_url or not self._model:
            raise ModelUnavailable("Set DOCMIND_GATEWAY_URL and DOCMIND_LLM_MODEL before querying")
        headers = {"Authorization": f"Bearer {CONFIG.llm.gateway_token}"} if CONFIG.llm.gateway_token else {}
        # The gateway is a private service, so proxy settings meant for the internet do not apply.
        self._client = httpx.AsyncClient(headers=headers, transport=transport, verify=_tls(), trust_env=False)
        self.last_usage: dict[str, int | None] = {"input_tokens": None, "output_tokens": None}
        self.call_records: list[dict[str, Any]] = []

    async def acomplete(self, messages, stop=None, deadline=None, **kwargs) -> str:
        if deadline is None:
            deadline = time.monotonic() + DEFAULT_TIMEOUT_SECONDS
        request = {"model": self._model, "messages": messages,
                   "temperature": kwargs.get("temperature", CONFIG.llm.temperature),
                   "max_tokens": kwargs.get("max_tokens", CONFIG.llm.max_tokens)}
        if stop:
            request["stop"] = stop
        if "presence_penalty" in kwargs:  # Otherwise the server uses the one that came with the model.
            request["presence_penalty"] = kwargs["presence_penalty"]
        if kwargs.get("response_format"):
            request["response_format"] = kwargs["response_format"]
        if CONFIG.llm.reasoning_effort:
            request["reasoning_effort"] = CONFIG.llm.reasoning_effort
        failure = GatewayLost("No inference gateway is answering")
        for url in _urls():
            if _gateway(url).lost:
                continue
            try:
                return await self._ask(url, request, deadline)
            except GatewayLost as exc:
                failure = exc
        raise failure

    async def _ask(self, url: str, request: dict[str, Any], deadline: float) -> str:
        started = time.monotonic()
        remaining = deadline - started
        if remaining <= 0:
            raise DeadlineExceeded("Query deadline exceeded")
        self.last_usage = {"input_tokens": None, "output_tokens": None}
        status = "error"
        try:
            async with asyncio.timeout(remaining), _gateway(url).needed():
                response = await self._client.post(
                    f"{url}/v1/chat/completions", json=request, headers=trace_headers(),
                    timeout=httpx.Timeout(remaining, connect=CONNECT_TIMEOUT_SECONDS))
            text = self._read(response)
            status = "completed"
            return text
        except (ServiceLost, httpx.ConnectTimeout) as exc:
            raise GatewayLost("Inference gateway stopped answering") from exc
        except (TimeoutError, httpx.TimeoutException) as exc:
            raise DeadlineExceeded("Query deadline exceeded") from exc
        except httpx.TransportError as exc:
            raise GatewayLost("Inference gateway is unreachable") from exc
        finally:
            self.call_records.append({**self.last_usage, "status": status,
                                      "elapsed_seconds": time.monotonic() - started})

    def _read(self, response: httpx.Response) -> str:
        retry_after = _retry_after(httpx.HTTPStatusError("", request=response.request, response=response))
        # A 502 that names a time means that no worker could be reached. Without one, a generation failed.
        if response.status_code in (429, 503) or (response.status_code == 502 and retry_after is not None):
            refusal = CapacityExceeded("Inference gateway is at capacity") if response.status_code == 429 \
                else GatewayLost("Inference gateway has no worker available")
            refusal.retry_after = retry_after
            raise refusal
        if response.status_code == 504:
            raise DeadlineExceeded("Inference gateway ran out of time")
        if response.status_code != 200:
            raise ProviderUnavailable(f"Inference gateway returned status {response.status_code}")
        try:
            body = response.json()
            content = body["choices"][0]["message"]["content"]
            usage = body.get("usage") or {}
        except (json.JSONDecodeError, KeyError, IndexError, TypeError) as exc:
            raise ProviderUnavailable("Inference gateway returned an unreadable reply") from exc
        self.last_usage = {"input_tokens": usage.get("prompt_tokens"),
                           "output_tokens": usage.get("completion_tokens")}
        text = clean_completion(content or "")
        if not text:
            raise EmptyCompletion("Gateway returned no visible answer")
        return text

    def complete(self, messages, stop=None, **kwargs) -> str:
        """For scripts without an event loop. The API uses `acomplete`."""
        return asyncio.run(self.acomplete(messages, stop=stop, **kwargs))

    async def aclose(self) -> None:
        await self._client.aclose()
