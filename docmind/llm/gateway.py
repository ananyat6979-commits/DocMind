"""Reader calls through an OpenAI-compatible inference gateway such as Stratum.

The gateway owns queueing, routing and retries, so this client sends each request
once, within the query deadline, and reports a refusal as what it is.
"""
import asyncio
import json
import time
from typing import Any

import httpx

from docmind.config import CONFIG
from docmind.llm.base import BaseLLM
from docmind.llm.execution import CapacityExceeded, DeadlineExceeded, ProviderUnavailable
from docmind.llm.groq_client import EmptyCompletion, ModelUnavailable, _retry_after, clean_completion
from docmind.telemetry.tracing import trace_headers

DEFAULT_TIMEOUT_SECONDS = 30.0


class GatewayLLM(BaseLLM):
    """One instance belongs to one query session."""

    def __init__(self, model: str | None = None, transport: httpx.AsyncBaseTransport | None = None):
        self._model = model or CONFIG.llm.groq_model
        if not CONFIG.llm.gateway_url or not self._model:
            raise ModelUnavailable("Set DOCMIND_GATEWAY_URL and DOCMIND_LLM_MODEL before querying")
        headers = {"Authorization": f"Bearer {CONFIG.llm.gateway_token}"} if CONFIG.llm.gateway_token else {}
        # The gateway is a private service, so proxy settings meant for the internet do not apply.
        self._client = httpx.AsyncClient(base_url=CONFIG.llm.gateway_url, headers=headers,
                                         transport=transport, trust_env=False)
        self.last_usage: dict[str, int | None] = {"input_tokens": None, "output_tokens": None}
        self.call_records: list[dict[str, Any]] = []

    async def acomplete(self, messages, stop=None, deadline=None, **kwargs) -> str:
        started = time.monotonic()
        remaining = DEFAULT_TIMEOUT_SECONDS if deadline is None else deadline - started
        if remaining <= 0:
            raise DeadlineExceeded("Query deadline exceeded")
        self.last_usage = {"input_tokens": None, "output_tokens": None}
        request = {"model": self._model, "messages": messages,
                   "temperature": kwargs.get("temperature", CONFIG.llm.temperature),
                   "max_tokens": kwargs.get("max_tokens", CONFIG.llm.max_tokens)}
        if stop:
            request["stop"] = stop
        status = "error"
        try:
            async with asyncio.timeout(remaining):
                response = await self._client.post("/v1/chat/completions", json=request, timeout=remaining,
                                                   headers=trace_headers())
            text = self._read(response)
            status = "completed"
            return text
        except (TimeoutError, httpx.TimeoutException) as exc:
            raise DeadlineExceeded("Query deadline exceeded") from exc
        except httpx.TransportError as exc:
            raise ProviderUnavailable("Inference gateway is unreachable") from exc
        finally:
            self.call_records.append({**self.last_usage, "status": status,
                                      "elapsed_seconds": time.monotonic() - started})

    def _read(self, response: httpx.Response) -> str:
        if response.status_code in (429, 503):
            refusal = CapacityExceeded("Inference gateway is at capacity") if response.status_code == 429 \
                else ProviderUnavailable("Inference gateway has no worker available")
            refusal.retry_after = _retry_after(httpx.HTTPStatusError("", request=response.request, response=response))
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
