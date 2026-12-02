"""LLM gateway: one way for every product to call a chat model.

The gateway sends a request down an ordered chain of providers. Each provider gets
a few retries for transient errors (timeouts, 429, 5xx). When it still fails, the
gateway falls back to the next provider. A circuit breaker per provider stops the
gateway from spending a full timeout on a provider that is known to be down: after
``breaker_threshold`` consecutive failures the provider is skipped for
``breaker_reset_s`` seconds, then one trial request is let through.

Providers:

* ``OpenAICompatibleProvider`` speaks the OpenAI chat-completions protocol over
  plain HTTP. That covers Groq, vLLM, LM Studio, llama.cpp server and most
  hosted gateways, so self-hosting needs no extra SDK.
* ``OllamaProvider`` uses Ollama's native API, which lets it raise the context size.
* ``LangChainProvider`` wraps any LangChain chat model (Gemini, for example).
* ``FakeProvider`` returns a canned answer, for load tests only.

Every call is traced (``llm.<provider>`` span), counted in ``llm_requests_total``,
timed in ``llm_request_duration_seconds`` and billed through ``record_llm_usage``.
Fallbacks are counted in ``llm_fallbacks_total``; the breaker state is the
``llm_circuit_open`` gauge.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from opentelemetry import trace

from ragplatform.observability import METRICS, record_llm_usage

logger = logging.getLogger(__name__)
tracer = trace.get_tracer(__name__)

Message = dict[str, str]

GROQ_BASE_URL = "https://api.groq.com/openai/v1"


@dataclass(frozen=True)
class Completion:
    text: str
    provider: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0


class Provider(Protocol):
    name: str
    model: str

    def complete(self, messages: Sequence[Message]) -> Completion: ...


class ProviderError(Exception):
    """A provider call failed. ``retryable`` says whether trying again may help."""

    def __init__(self, message: str, *, retryable: bool = True, status: int | None = None):
        super().__init__(message)
        self.retryable = retryable
        self.status = status


class LLMUnavailable(Exception):
    """Every provider in the chain failed or was skipped by its circuit breaker."""

    def __init__(self, errors: Sequence[tuple[str, BaseException | None]]):
        self.errors = list(errors)
        parts = [f"{name}: {exc!r}" if exc else f"{name}: circuit open" for name, exc in errors]
        super().__init__("No LLM provider available (" + "; ".join(parts) + ")")


def as_messages(prompt: str | Sequence[Message]) -> list[Message]:
    if isinstance(prompt, str):
        return [{"role": "user", "content": prompt}]
    return [dict(m) for m in prompt]


# --- pacing and circuit breaking ------------------------------------------------------


class Pacer:
    """Spaces calls across all threads by at least ``min_interval`` seconds.

    Free-tier providers (Groq, Gemini) reject bursts; pacing keeps one process
    under their requests-per-minute limit instead of burning retries.
    """

    def __init__(self, min_interval: float = 0.0):
        self.min_interval = min_interval
        self.last_call = 0.0
        self._lock = threading.Lock()

    def wait(self) -> None:
        if self.min_interval <= 0:
            return
        with self._lock:
            elapsed = time.monotonic() - self.last_call
            if elapsed < self.min_interval:
                time.sleep(self.min_interval - elapsed)
            self.last_call = time.monotonic()


class CircuitBreaker:
    """Closed -> open after ``threshold`` consecutive failures -> half-open after
    ``reset_after_s`` (one trial call) -> closed on success, open again on failure.
    ``threshold <= 0`` disables the breaker."""

    CLOSED, OPEN, HALF_OPEN = "closed", "open", "half_open"

    def __init__(
        self,
        threshold: int = 5,
        reset_after_s: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.threshold = threshold
        self.reset_after_s = reset_after_s
        self._clock = clock
        self._failures = 0
        self._opened_at: float | None = None
        self._trial_in_flight = False
        self._lock = threading.Lock()

    @property
    def state(self) -> str:
        with self._lock:
            return self._state()

    def _state(self) -> str:
        if self._opened_at is None:
            return self.CLOSED
        if self._clock() - self._opened_at >= self.reset_after_s:
            return self.HALF_OPEN
        return self.OPEN

    def allow(self) -> bool:
        if self.threshold <= 0:
            return True
        with self._lock:
            state = self._state()
            if state == self.CLOSED:
                return True
            if state == self.HALF_OPEN and not self._trial_in_flight:
                self._trial_in_flight = True
                return True
            return False

    def record_success(self) -> None:
        with self._lock:
            self._failures = 0
            self._opened_at = None
            self._trial_in_flight = False

    def record_failure(self) -> None:
        if self.threshold <= 0:
            return
        with self._lock:
            self._failures += 1
            if self._trial_in_flight or self._failures >= self.threshold:
                self._opened_at = self._clock()
            self._trial_in_flight = False


# --- providers ------------------------------------------------------------------------


class OpenAICompatibleProvider:
    """Any server that implements ``POST {base_url}/chat/completions``."""

    path = "/chat/completions"

    def __init__(
        self,
        name: str,
        base_url: str,
        model: str,
        *,
        api_key: str = "",
        timeout_s: float = 30.0,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        min_interval_s: float = 0.0,
        extra_body: dict[str, Any] | None = None,
        client: Any = None,
    ):
        self.name = name
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout_s = timeout_s
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.extra_body = extra_body or {}
        self.pacer = Pacer(min_interval_s)
        self._client = client

    def _http(self) -> Any:
        if self._client is None:
            import httpx

            self._client = httpx.Client(timeout=self.timeout_s)
        return self._client

    def complete(self, messages: Sequence[Message]) -> Completion:
        import httpx

        self.pacer.wait()
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        try:
            resp = self._http().post(
                f"{self.base_url}{self.path}", json=self._body(messages), headers=headers
            )
        except httpx.HTTPError as exc:  # timeouts, refused connections, DNS
            raise ProviderError(f"{self.name} request failed: {exc}") from exc
        if resp.status_code >= 400:
            retryable = resp.status_code in (408, 409, 425, 429) or resp.status_code >= 500
            raise ProviderError(
                f"{self.name} returned HTTP {resp.status_code}: {resp.text[:200]}",
                retryable=retryable,
                status=resp.status_code,
            )
        try:
            text, input_tokens, output_tokens = self._parse(resp.json())
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            raise ProviderError(f"{self.name} sent an unreadable reply: {exc}") from exc
        return Completion(text, self.name, self.model, input_tokens, output_tokens)

    def _body(self, messages: Sequence[Message]) -> dict[str, Any]:
        return {
            "model": self.model,
            "messages": list(messages),
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            **self.extra_body,
        }

    def _parse(self, data: dict[str, Any]) -> tuple[str, int, int]:
        usage = data.get("usage") or {}
        return (
            data["choices"][0]["message"].get("content") or "",
            int(usage.get("prompt_tokens") or 0),
            int(usage.get("completion_tokens") or 0),
        )


class OllamaProvider(OpenAICompatibleProvider):
    """Ollama's native ``/api/chat``. Unlike its OpenAI-compatible endpoint it
    accepts ``num_ctx``: the default context (2k-4k tokens) silently truncates
    RAG prompts."""

    path = "/api/chat"

    def __init__(self, base_url: str, model: str, *, num_ctx: int = 8192, **kwargs: Any):
        super().__init__("ollama", base_url, model, **kwargs)
        self.num_ctx = num_ctx

    def _body(self, messages: Sequence[Message]) -> dict[str, Any]:
        return {
            "model": self.model,
            "messages": list(messages),
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "num_ctx": self.num_ctx,
                "num_predict": self.max_tokens,
            },
        }

    def _parse(self, data: dict[str, Any]) -> tuple[str, int, int]:
        return (
            data["message"].get("content") or "",
            int(data.get("prompt_eval_count") or 0),
            int(data.get("eval_count") or 0),
        )


def groq_provider(api_key: str, model: str, **kwargs: Any) -> OpenAICompatibleProvider:
    return OpenAICompatibleProvider("groq", GROQ_BASE_URL, model, api_key=api_key, **kwargs)


def ollama_provider(base_url: str, model: str, **kwargs: Any) -> OllamaProvider:
    return OllamaProvider(base_url, model, **kwargs)


def describe_langchain_model(model: Any) -> tuple[str, str]:
    """(provider, model name) for a LangChain chat model, for metrics labels."""
    name = getattr(model, "model", None) or getattr(model, "model_name", None) or "unknown"
    cls = type(model).__name__.lower()
    for provider, hints in (
        ("gemini", ("google", "gemini")),
        ("groq", ("groq",)),
        ("ollama", ("ollama",)),
    ):
        if any(h in cls for h in hints):
            return provider, str(name)
    return cls or "unknown", str(name)


def message_text(message: Any) -> str:
    """Plain text of a LangChain reply. Some providers (langchain-google-genai 4.x)
    return ``content`` as a list of blocks; keep only the text blocks."""
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "".join(parts)
    return str(content)


def message_usage(message: Any) -> tuple[int, int]:
    meta = getattr(message, "usage_metadata", None) or {}
    try:
        return int(meta.get("input_tokens", 0) or 0), int(meta.get("output_tokens", 0) or 0)
    except (AttributeError, TypeError, ValueError):
        return 0, 0


class LangChainProvider:
    """Adapter for a LangChain chat model. Its own SDK retries still apply."""

    def __init__(self, model: Any, name: str | None = None):
        self.chat_model = model
        provider, model_name = describe_langchain_model(model)
        self.name = name or provider
        self.model = model_name

    def complete(self, messages: Sequence[Message]) -> Completion:
        msgs = list(messages)
        # A lone user turn goes as a plain string: it is what the products always
        # sent before, and every chat model accepts it.
        payload: Any = (
            msgs[0]["content"]
            if len(msgs) == 1 and msgs[0].get("role") == "user"
            else [(m["role"], m["content"]) for m in msgs]
        )
        reply = self.chat_model.invoke(payload)
        input_tokens, output_tokens = message_usage(reply)
        return Completion(message_text(reply), self.name, self.model, input_tokens, output_tokens)


class FakeProvider:
    """Load-test stand-in: sleeps, then returns a canned answer. Answers are not
    generated from documents, so never use it for real traffic."""

    def __init__(self, answer: str, latency_s: float = 0.0, grader_reply: str = "0.95"):
        self.name = "fake"
        self.model = "fake"
        self.answer = answer
        self.latency_s = latency_s
        self.grader_reply = grader_reply

    def complete(self, messages: Sequence[Message]) -> Completion:
        if self.latency_s:
            time.sleep(self.latency_s)
        prompt = " ".join(m.get("content", "") for m in messages)
        text = self.grader_reply if "strict grader" in prompt else self.answer
        return Completion(text, self.name, self.model)


# --- the gateway ----------------------------------------------------------------------


@dataclass
class _Route:
    provider: Provider
    breaker: CircuitBreaker
    role: str


@dataclass
class LLMGateway:
    """Ordered provider chain with retries, fallback and per-provider breakers."""

    providers: Sequence[Provider]
    retries: int = 2
    backoff_s: float = 1.0
    max_backoff_s: float = 8.0
    breaker_threshold: int = 5
    breaker_reset_s: float = 30.0
    sleep: Callable[[float], None] = time.sleep
    clock: Callable[[], float] = time.monotonic
    _routes: list[_Route] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not self.providers:
            raise ValueError("LLMGateway needs at least one provider")
        self._routes = [
            _Route(
                p,
                CircuitBreaker(self.breaker_threshold, self.breaker_reset_s, self.clock),
                "primary" if i == 0 else f"fallback{i}",
            )
            for i, p in enumerate(self.providers)
        ]

    @property
    def primary(self) -> Provider:
        return self._routes[0].provider

    @property
    def fallbacks(self) -> list[Provider]:
        return [r.provider for r in self._routes[1:]]

    def breaker(self, index: int = 0) -> CircuitBreaker:
        return self._routes[index].breaker

    def complete(self, prompt: str | Sequence[Message]) -> Completion:
        messages = as_messages(prompt)
        errors: list[tuple[str, BaseException | None]] = []
        for i, route in enumerate(self._routes):
            p = route.provider
            if not route.breaker.allow():
                METRICS.llm_circuit_open.labels(p.name, p.model).set(1)
                errors.append((p.name, None))
                continue
            try:
                result = self._with_retries(route, messages)
            except Exception as exc:  # noqa: BLE001 - try the next provider
                route.breaker.record_failure()
                state = route.breaker.state
                METRICS.llm_circuit_open.labels(p.name, p.model).set(
                    0 if state == CircuitBreaker.CLOSED else 1
                )
                errors.append((p.name, exc))
                if i + 1 < len(self._routes):
                    METRICS.llm_fallbacks.inc()
                    logger.warning(
                        "LLM provider failed; falling back",
                        extra={
                            "llm_provider": p.name,
                            "error_type": type(exc).__name__,
                            "error": str(exc)[:300],
                        },
                    )
                continue
            route.breaker.record_success()
            METRICS.llm_circuit_open.labels(p.name, p.model).set(0)
            return result
        raise LLMUnavailable(errors)

    def invoke(self, prompt: str | Sequence[Message]) -> str:
        """Text of ``complete()``; matches the LangChain ``invoke`` shape the
        products' graphs call."""
        return self.complete(prompt).text

    def _with_retries(self, route: _Route, messages: list[Message]) -> Completion:
        attempt = 0
        while True:
            try:
                return self._call(route, messages)
            except ProviderError as exc:
                # Any other exception comes from an SDK with its own retry policy
                # and propagates at once.
                if not exc.retryable or attempt >= self.retries:
                    raise
            delay = min(self.backoff_s * (2**attempt), self.max_backoff_s)
            attempt += 1
            if delay > 0:
                self.sleep(delay)

    def _call(self, route: _Route, messages: list[Message]) -> Completion:
        p = route.provider
        with tracer.start_as_current_span(f"llm.{p.name}") as span:
            span.set_attribute("gen_ai.system", p.name)
            span.set_attribute("gen_ai.request.model", p.model)
            span.set_attribute("llm.role", route.role)
            start = time.perf_counter()
            try:
                result = p.complete(messages)
            except Exception as exc:
                METRICS.llm_calls.labels(p.name, p.model, "error").inc()
                span.record_exception(exc)
                span.set_status(trace.Status(trace.StatusCode.ERROR, str(exc)))
                raise
            finally:
                METRICS.llm_latency.labels(p.name, p.model).observe(time.perf_counter() - start)
            METRICS.llm_calls.labels(p.name, p.model, "success").inc()
            record_llm_usage(p.name, p.model, result.input_tokens, result.output_tokens)
            return result


__all__ = [
    "CircuitBreaker",
    "Completion",
    "FakeProvider",
    "LLMGateway",
    "LLMUnavailable",
    "LangChainProvider",
    "Message",
    "OllamaProvider",
    "OpenAICompatibleProvider",
    "Pacer",
    "Provider",
    "ProviderError",
    "as_messages",
    "describe_langchain_model",
    "groq_provider",
    "message_text",
    "message_usage",
    "ollama_provider",
]
