"""
Groq LLM client: rate-limit-aware retries, reasoning-model support, and actionable errors.

Groq's free-tier limits are small and change, and hosted model ids are retired from time to time. So:
  * the model id is configuration (DOCMIND_LLM_MODEL), never a hidden default;
  * a "model not found" error lists the models your key can actually use;
  * 429s honour Retry-After, back off with jitter, and fail fast when a daily cap is hit
    (check console.groq.com/docs/rate-limits for the current limits of your model).
Reasoning models spend completion tokens on hidden reasoning. If the budget is too small the visible
answer comes back empty, which is reported as EmptyCompletion with the fix, instead of failing later
in a confusing way.
"""
import asyncio
import json
import logging
import random
import re
import time
from typing import Any, Dict, List, Optional

from docmind.config import CONFIG
from docmind.llm.base import BaseLLM

logger = logging.getLogger(__name__)

_RETRYABLE = {"RateLimitError", "APIConnectionError", "APITimeoutError", "InternalServerError"}
_NOT_CHAT = ("whisper", "tts", "playai", "guard", "safeguard", "embed", "orpheus")
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


# Must match docmind.agent.tools.TOOL_NAMES (checked by a test); duplicated to keep this module independent.
_KNOWN_TOOLS = ("search_documents", "get_chunk_context")


def _failed_generation(exc: Exception) -> Optional[str]:
    """The text a model produced when the API rejected it with code tool_use_failed, if any."""
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        err = body.get("error", body)
        if isinstance(err, dict) and err.get("code") == "tool_use_failed":
            fg = err.get("failed_generation")
            return fg if isinstance(fg, str) else None
    return None


def tool_call_to_react(raw: str) -> Optional[str]:
    """Convert a native tool call such as {"name": "search_documents", "arguments": {"query": "x"}}
    into the ReAct text the agent understands. Returns None if it is not one of our tools."""
    name, args = None, None
    try:
        data = json.loads(raw)
        if isinstance(data, list) and data:
            data = data[0]
        if isinstance(data, dict):
            name = data.get("name") or (data.get("function") or {}).get("name")
            args = data.get("arguments", data.get("parameters"))
    except (ValueError, TypeError):
        m = re.search(r"<function=(\w+)>\s*(\{.*?\})", raw, re.DOTALL)
        if m:
            name = m.group(1)
            try:
                args = json.loads(m.group(2))
            except ValueError:
                args = None
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            args = None
    if name not in _KNOWN_TOOLS or not isinstance(args, dict):
        return None
    value = next((v for v in args.values() if isinstance(v, str) and v.strip()), None)
    if value is None:
        return None
    value = value.replace('"', "'").replace("\n", " ").strip()
    return f'Thought: I should use {name}.\nAction: {name}("{value}")'


class RateLimitExhausted(RuntimeError):
    retry_after: Optional[float] = None
    """Groq asked us to wait longer than max_sleep_seconds (usually the daily token cap)."""


class ModelUnavailable(RuntimeError):
    """The configured model id does not exist for this key (retired, misspelled, or no access)."""


class EmptyCompletion(RuntimeError):
    """The model produced no visible text, typically because reasoning used the whole token budget."""


def _retry_after(exc: Exception) -> Optional[float]:
    resp = getattr(exc, "response", None)
    headers = getattr(resp, "headers", None)
    if headers:
        for key in ("retry-after", "Retry-After"):
            val = headers.get(key)
            if val:
                try:
                    return float(val)
                except ValueError:
                    pass
    return None


def clean_completion(text: str) -> str:
    """Remove inline <think>...</think> blocks some models emit. An unterminated block means the
    budget ran out mid-thought, so there is no usable answer."""
    text = _THINK.sub("", text or "")
    if "<think>" in text.lower():
        return ""
    return text.strip()


def list_chat_models(client) -> List[str]:
    ids = sorted(m.id for m in client.models.list().data)
    return [i for i in ids if not any(k in i.lower() for k in _NOT_CHAT)]


class GroqLLM(BaseLLM):
    def __init__(self, model: Optional[str] = None, reasoning_effort: Optional[str] = None):
        if not CONFIG.llm.groq_api_key:
            raise ModelUnavailable(
                "GROQ_API_KEY not set. Add it to .env or the environment.\n"
                "Get a free key at https://console.groq.com"
            )
        from groq import Groq
        self._client = Groq(api_key=CONFIG.llm.groq_api_key, max_retries=0)
        self._model = model or CONFIG.llm.groq_model
        self._reasoning_effort = reasoning_effort if reasoning_effort is not None else CONFIG.llm.reasoning_effort
        if not self._model:
            raise ModelUnavailable("Set DOCMIND_LLM_MODEL before querying; list models using the explicit model-list command")
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.calls = 0
        self.call_records: list[dict[str, Any]] = []

    async def acomplete(self, messages, stop=None, deadline=None, **kwargs):
        """Cancellable hosted I/O. This instance belongs to one query session."""
        from groq import AsyncGroq
        from docmind.llm.execution import limit, CapacityExceeded, DeadlineExceeded
        if not hasattr(self, "_async_client"):
            self._async_client = AsyncGroq(api_key=CONFIG.llm.groq_api_key, max_retries=0)
        self.last_usage = {"input_tokens": None, "output_tokens": None}
        default_timeout = deadline is None
        if deadline is None:
            deadline = time.monotonic() + 30
        retries = int(kwargs.pop("retries", 1))
        request = dict(model=self._model, messages=messages, temperature=kwargs.get("temperature", CONFIG.llm.temperature),
                       max_tokens=kwargs.get("max_tokens", CONFIG.llm.max_tokens))
        if stop:request["stop"] = stop
        if self._reasoning_effort:request["reasoning_effort"] = self._reasoning_effort
        for attempt in range(retries + 1):
            remaining = deadline - time.monotonic()
            if remaining <= 0:raise DeadlineExceeded("Query deadline exceeded")
            semaphore = limit("hosted", 4)
            try:
                async with asyncio.timeout(min(.1, remaining)):await semaphore.acquire()
            except TimeoutError as exc:
                raise CapacityExceeded("Hosted inference capacity is busy") from exc
            attempt_started = time.monotonic()
            remaining = deadline - attempt_started
            if default_timeout:
                remaining = min(30.0, remaining)
            if remaining <= 0:
                semaphore.release()
                raise DeadlineExceeded("Query deadline exceeded while waiting for capacity")
            record = {"input_tokens": None, "output_tokens": None, "status": "error"}
            try:
                self.calls += 1
                async with asyncio.timeout(remaining):
                    response = await self._async_client.chat.completions.create(**request, timeout=remaining)
                usage = response.usage
                if usage:
                    self.last_usage = {"input_tokens": usage.prompt_tokens, "output_tokens": usage.completion_tokens}
                    record.update(self.last_usage)
                    self.prompt_tokens += usage.prompt_tokens or 0
                    self.completion_tokens += usage.completion_tokens or 0
                value = clean_completion(response.choices[0].message.content or "")
                if not value:raise EmptyCompletion("Provider returned no visible answer")
                record["status"] = "completed"
                return value
            except Exception as exc:
                if type(exc).__name__ == "RateLimitError" or getattr(exc, "status_code", None) == 429:
                    error = RateLimitExhausted("Provider quota exhausted")
                    error.retry_after = _retry_after(exc)
                    raise error from exc
                if getattr(exc, "status_code", None) == 404:
                    raise ModelUnavailable("Configured provider model is unavailable") from exc
                if isinstance(exc, TimeoutError):raise DeadlineExceeded("Query deadline exceeded") from exc
                if type(exc).__name__ not in {"APIConnectionError", "InternalServerError"} or attempt >= retries:
                    raise
            finally:
                self.call_records.append({**record, "elapsed_seconds": time.monotonic() - attempt_started})
                semaphore.release()
            await asyncio.sleep(min(.1, max(0, deadline - time.monotonic())))
        raise RuntimeError("No completion was returned")

    async def aclose(self):
        if hasattr(self, "_async_client"):await self._async_client.close()
        self._client.close()

    # ------------------------------------------------------------------ helpers
    def _available(self) -> str:
        try:
            return ", ".join(list_chat_models(self._client)) or "(none returned)"
        except Exception as exc:
            return f"(could not list models: {type(exc).__name__})"

    def _missing_model_message(self) -> str:
        return ("No model configured. Set DOCMIND_LLM_MODEL (generator) and DOCMIND_JUDGE_MODEL (evaluation judge) "
                "to ids your key can use.\nModels available to this key: " + self._available() +
                "\nExample (bash): export DOCMIND_LLM_MODEL=<id>   PowerShell: $env:DOCMIND_LLM_MODEL=\"<id>\"")

    # ---------------------------------------------------------------------- API
    def complete(self, messages: List[Dict[str, str]], stop=None, **kwargs) -> str:
        temperature = kwargs.get("temperature", CONFIG.llm.temperature)
        max_tokens = kwargs.get("max_tokens", CONFIG.llm.max_tokens)
        request = dict(model=self._model, messages=messages, temperature=temperature,
                       max_tokens=max_tokens, stop=stop)
        if self._reasoning_effort:
            request["reasoning_effort"] = self._reasoning_effort
        last_exc: Optional[Exception] = None

        for attempt in range(CONFIG.llm.max_retries + 1):
            try:
                resp = self._client.chat.completions.create(**request)
                self.calls += 1
                usage = getattr(resp, "usage", None)
                if usage:
                    self.prompt_tokens += getattr(usage, "prompt_tokens", 0) or 0
                    self.completion_tokens += getattr(usage, "completion_tokens", 0) or 0
                choice = resp.choices[0]
                text = clean_completion(choice.message.content or "")
                if not text and getattr(choice, "finish_reason", "") == "length":
                    raise EmptyCompletion(
                        f"{self._model} used its whole {max_tokens}-token budget before writing an answer "
                        "(hidden reasoning). Raise DOCMIND_MAX_TOKENS (try 4096) or lower reasoning with "
                        "DOCMIND_REASONING_EFFORT=low.")
                return text
            except Exception as exc:
                last_exc = exc
                name = type(exc).__name__
                if name == "NotFoundError" or getattr(exc, "status_code", None) == 404:
                    raise ModelUnavailable(
                        f"Model '{self._model}' does not exist for this key (retired, misspelled, or no access).\n"
                        f"Models available to this key: {self._available()}\n"
                        "Set DOCMIND_LLM_MODEL / DOCMIND_JUDGE_MODEL to one of them.") from exc
                # Models trained for native function calling may emit a tool call even though we
                # declare no tools. The API rejects that, but the intended call is in the error: recover it.
                recovered = tool_call_to_react(_failed_generation(exc) or "")
                if recovered is not None:
                    self.calls += 1
                    logger.info("Recovered a native tool call into ReAct text")
                    return recovered
                if name not in _RETRYABLE or attempt == CONFIG.llm.max_retries:
                    raise
                wait = _retry_after(exc)
                if wait is None:
                    wait = min(2 ** attempt, 60) + random.uniform(0, 1)
                if wait > CONFIG.llm.max_sleep_seconds:
                    raise RateLimitExhausted(
                        f"Groq asked us to wait {wait:.0f}s (likely the daily token cap). "
                        "Try again later, switch model, or upgrade the plan."
                    ) from exc
                logger.warning(f"Groq {name}; retry {attempt + 1} in {wait:.1f}s")
                time.sleep(wait)
        if last_exc is not None: raise last_exc
        raise RuntimeError("No completion attempts configured")  # pragma: no cover


    def complete_tools(self, messages, tools):
        """Return the native assistant message, including tool call ids."""
        request = dict(model=self._model, messages=messages, tools=tools,
                       tool_choice="auto", temperature=0.0, max_tokens=CONFIG.llm.max_tokens)
        if self._reasoning_effort:
            request["reasoning_effort"] = self._reasoning_effort
        for attempt in range(CONFIG.llm.max_retries + 1):
            try:
                response = self._client.chat.completions.create(**request)
                self.calls += 1
                if response.usage:
                    self.prompt_tokens += response.usage.prompt_tokens or 0
                    self.completion_tokens += response.usage.completion_tokens or 0
                return response.choices[0].message.model_dump(exclude_none=True)
            except Exception as exc:
                if type(exc).__name__ not in _RETRYABLE or attempt == CONFIG.llm.max_retries:
                    raise
                delay = _retry_after(exc)
                delay = min(2 ** attempt, 30) if delay is None else delay
                if delay > min(CONFIG.llm.max_sleep_seconds, 60):
                    raise RateLimitExhausted("Provider quota exhausted") from exc
                time.sleep(delay)


def get_llm(model: Optional[str] = None) -> BaseLLM:
    """Factory for the configured LLM."""
    if CONFIG.llm.provider == "demo":
        from docmind.llm.demo import DemoLLM
        return DemoLLM()
    if CONFIG.llm.provider == "groq":
        return GroqLLM(model=model)
    if CONFIG.llm.provider == "gateway":
        from docmind.llm.gateway import GatewayLLM
        return GatewayLLM(model=model)
    raise ValueError(f"Unknown LLM provider: {CONFIG.llm.provider}")
