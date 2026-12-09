"""Observability: structured logs, request IDs, Prometheus metrics, OpenTelemetry tracing.

Everything here is opt-out and dependency-light:

* ``configure_logging()`` installs a JSON formatter on the root logger. Every record
  carries the current ``request_id`` and, when a span is active, ``trace_id``/``span_id``.
* ``RequestContextMiddleware`` (pure ASGI) reads or creates ``X-Request-ID``, echoes it
  in the response, records HTTP metrics and writes one access log line per request that
  includes the LLM tokens and cost spent serving it.
* ``record_llm_usage()`` increments token and cost counters. Prices are USD per million
  tokens and can be overridden with ``LLM_PRICES_JSON``.
* ``configure_tracing()`` sets up the OpenTelemetry SDK. Spans are exported over OTLP/HTTP
  only when ``OTEL_EXPORTER_OTLP_ENDPOINT`` is set;
  otherwise spans still exist (so logs get trace IDs) but go nowhere.

Environment variables: ``LOG_LEVEL`` (default INFO), ``LOG_FORMAT`` (``json`` or
``text``, default json), ``LLM_PRICES_JSON``, ``OTEL_SERVICE_NAME``,
``OTEL_EXPORTER_OTLP_ENDPOINT``, ``METRICS_ENABLED`` (default true).
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
import time
import uuid
from collections.abc import Awaitable, Callable, MutableMapping
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from opentelemetry import trace
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    REGISTRY,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

SERVICE_NAME = "rag-platform"  # products call set_service_name() at import
REQUEST_ID_HEADER = "x-request-id"
_VALID_REQUEST_ID = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")

logger = logging.getLogger("ragplatform.access")
tracer = trace.get_tracer("ragplatform")


def set_service_name(name: str) -> None:
    """Name used in log records and as the default OpenTelemetry service.name."""
    global SERVICE_NAME
    SERVICE_NAME = name

# --------------------------------------------------------------------------- context


@dataclass
class RequestUsage:
    """LLM usage accumulated while serving a single request."""

    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    llm_calls: int = 0
    models: set[str] = field(default_factory=set)


request_id_var: ContextVar[str | None] = ContextVar("request_id", default=None)
request_usage_var: ContextVar[RequestUsage | None] = ContextVar("request_usage", default=None)


def get_request_id() -> str | None:
    return request_id_var.get()


# --------------------------------------------------------------------------- logging

_RESERVED = set(vars(logging.LogRecord("", 0, "", 0, "", None, None))) | {"message", "asctime"}


class JsonFormatter(logging.Formatter):
    """One JSON object per line; ``extra={...}`` fields are merged in."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
            "service": SERVICE_NAME,
        }
        request_id = request_id_var.get()
        if request_id:
            payload["request_id"] = request_id
        ctx = trace.get_current_span().get_span_context()
        if ctx.is_valid:
            payload["trace_id"] = format(ctx.trace_id, "032x")
            payload["span_id"] = format(ctx.span_id, "016x")
        for key, value in record.__dict__.items():
            if key not in _RESERVED and not key.startswith("_"):
                payload[key] = value
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


class _RequestIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_var.get() or "-"
        return True


def configure_logging(level: str | None = None, fmt: str | None = None) -> None:
    """Install a single stdout handler on the root logger. Safe to call repeatedly."""
    level = (level or os.getenv("LOG_LEVEL") or "INFO").upper()
    fmt = (fmt or os.getenv("LOG_FORMAT") or "json").lower()
    handler = logging.StreamHandler(sys.stdout)
    handler.set_name("ragplatform-observability")
    if fmt == "json":
        handler.setFormatter(JsonFormatter())
    else:
        handler.addFilter(_RequestIdFilter())
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(name)s [%(request_id)s] %(message)s")
        )
    root = logging.getLogger()
    root.handlers = [h for h in root.handlers if h.get_name() != "ragplatform-observability"]
    root.addHandler(handler)
    root.setLevel(level)
    # uvicorn's own access log duplicates ours without the request ID.
    logging.getLogger("uvicorn.access").disabled = True


# --------------------------------------------------------------------------- metrics

# USD per 1M tokens (input, output). Defaults are published list prices at the time of
# writing; override with LLM_PRICES_JSON='{"model": [in, out], ...}' when they change.
DEFAULT_PRICES: dict[str, tuple[float, float]] = {
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-pro": (1.25, 10.00),
    "openai/gpt-oss-120b": (0.33, 0.71),
    "llama-3.3-70b-versatile": (0.59, 0.79),  # retired by Groq on 2026-08-16
    "llama-3.1-8b-instant": (0.05, 0.08),
}


def load_prices() -> dict[str, tuple[float, float]]:
    prices = dict(DEFAULT_PRICES)
    raw = os.getenv("LLM_PRICES_JSON")
    if raw:
        try:
            for model, pair in json.loads(raw).items():
                prices[model] = (float(pair[0]), float(pair[1]))
        except (ValueError, TypeError, IndexError, AttributeError):
            logging.getLogger(__name__).warning("Ignoring malformed LLM_PRICES_JSON")
    return prices


def _strip_model_prefix(model: str) -> str:
    return model.split("/", 1)[1] if model.startswith("models/") else model


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    """Cost in USD, or 0.0 for a model with no known price."""
    price = load_prices().get(_strip_model_prefix(model))
    if price is None:
        return 0.0
    return (input_tokens * price[0] + output_tokens * price[1]) / 1_000_000


class Metrics:
    """All application metrics, on one registry (the global one by default)."""

    def __init__(self, registry: CollectorRegistry = REGISTRY) -> None:
        self.registry = registry
        self.http_requests = Counter(
            "http_requests_total", "HTTP requests", ["method", "route", "status"],
            registry=registry,
        )
        self.http_latency = Histogram(
            "http_request_duration_seconds", "HTTP request latency", ["method", "route"],
            buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 30, 60),
            registry=registry,
        )
        self.llm_calls = Counter(
            "llm_requests_total", "LLM calls", ["provider", "model", "outcome"],
            registry=registry,
        )
        self.llm_latency = Histogram(
            "llm_request_duration_seconds", "LLM call latency", ["provider", "model"],
            buckets=(0.25, 0.5, 1, 2, 5, 10, 20, 30, 60),
            registry=registry,
        )
        self.llm_tokens = Counter(
            "llm_tokens_total", "LLM tokens", ["provider", "model", "kind"],
            registry=registry,
        )
        self.llm_cost = Counter(
            "llm_cost_usd_total", "Estimated LLM spend in USD", ["provider", "model"],
            registry=registry,
        )
        self.llm_fallbacks = Counter(
            "llm_fallbacks_total", "Primary LLM failures that fell back to the secondary",
            registry=registry,
        )
        self.llm_circuit_open = Gauge(
            "llm_circuit_open",
            "1 while the gateway's circuit breaker skips this provider, else 0",
            ["provider", "model"],
            registry=registry,
        )
        # --- answer pipeline (Eval RAG today; both products from Phase 6) ---
        self.groundedness = Histogram(
            "rag_groundedness_score", "Groundedness score assigned by the guardrail",
            buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
            registry=registry,
        )
        self.refusals = Counter(
            "rag_refusals_total", "Answers replaced by the not-confident message",
            registry=registry,
        )
        # --- chat (Doc-Chat today) ---
        self.cache_lookups = Counter(
            "rag_cache_lookups_total", "Answer cache lookups", ["result"],
            registry=registry,
        )
        self.llm_unavailable = Counter(
            "rag_llm_unavailable_total",
            "Chat requests answered with the 'backend unavailable' message after retries",
            registry=registry,
        )
        self.ingested_pages = Counter(
            "rag_ingested_pages_total", "PDF pages ingested", registry=registry,
        )
        self.ingested_chunks = Counter(
            "rag_ingested_chunks_total", "Chunks written to the vector store", registry=registry,
        )
        # --- platform ---
        self.audit_write_failures = Counter(
            "audit_write_failures_total", "Audit events that could not be stored",
            registry=registry,
        )


METRICS = Metrics()


def record_llm_usage(provider: str, model: str, input_tokens: int, output_tokens: int) -> float:
    """Count tokens and cost for one LLM call, globally and for the current request."""
    model = _strip_model_prefix(model)
    cost = estimate_cost(model, input_tokens, output_tokens)
    METRICS.llm_tokens.labels(provider, model, "input").inc(input_tokens)
    METRICS.llm_tokens.labels(provider, model, "output").inc(output_tokens)
    METRICS.llm_cost.labels(provider, model).inc(cost)
    usage = request_usage_var.get()
    if usage is not None:
        usage.input_tokens += input_tokens
        usage.output_tokens += output_tokens
        usage.cost_usd += cost
        usage.llm_calls += 1
        usage.models.add(model)
    span = trace.get_current_span()
    span.set_attribute("gen_ai.usage.input_tokens", input_tokens)
    span.set_attribute("gen_ai.usage.output_tokens", output_tokens)
    span.set_attribute("llm.cost_usd", cost)
    return cost


def metrics_response_body(registry: CollectorRegistry | None = None) -> tuple[bytes, str]:
    return generate_latest(registry or METRICS.registry), CONTENT_TYPE_LATEST


# --------------------------------------------------------------------------- tracing

_tracing_configured = False


def configure_tracing(service_name: str | None = None) -> None:
    """Install an SDK tracer provider; export over OTLP/HTTP when an endpoint is set."""
    global _tracing_configured
    if _tracing_configured:
        return
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    name = service_name or os.getenv("OTEL_SERVICE_NAME") or SERVICE_NAME
    provider = TracerProvider(resource=Resource.create({"service.name": name}))
    if os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT") or os.getenv(
        "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT"
    ):
        try:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import (  # type: ignore[import-not-found,unused-ignore]
                OTLPSpanExporter,
            )
        except ImportError:
            logging.getLogger(__name__).warning(
                "OTEL_EXPORTER_OTLP_ENDPOINT is set but opentelemetry-exporter-otlp-proto-http "
                "is not installed; "
                "spans will not be exported"
            )
        else:
            provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    trace.set_tracer_provider(provider)
    _tracing_configured = True


# --------------------------------------------------------------------------- ASGI

Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]


def _incoming_request_id(scope: Scope) -> str:
    for name, value in scope.get("headers", []):
        if name.decode("latin-1").lower() == REQUEST_ID_HEADER:
            candidate = value.decode("latin-1")
            if _VALID_REQUEST_ID.match(candidate):
                return candidate
            break
    return uuid.uuid4().hex


def _route_template(scope: Scope) -> str:
    """Low-cardinality route label: the matched path template, never the raw path."""
    route = scope.get("route")
    path = getattr(route, "path", None)
    return path if isinstance(path, str) else "unmatched"


class RequestContextMiddleware:
    """Request ID propagation, HTTP metrics, a server span and one access log line."""

    def __init__(self, app: ASGIApp, skip_paths: tuple[str, ...] = ("/metrics",)) -> None:
        self.app = app
        self.skip_paths = skip_paths

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request_id = _incoming_request_id(scope)
        rid_token = request_id_var.set(request_id)
        usage = RequestUsage()
        usage_token = request_usage_var.set(usage)
        method = scope.get("method", "GET")
        status = 500
        start = time.perf_counter()

        async def send_wrapper(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                headers = list(message.get("headers", []))
                headers.append((REQUEST_ID_HEADER.encode(), request_id.encode()))
                message["headers"] = headers
            await send(message)

        with tracer.start_as_current_span(
            f"{method} {scope.get('path', '')}", kind=trace.SpanKind.SERVER
        ) as span:
            span.set_attribute("http.request.method", method)
            span.set_attribute("request.id", request_id)
            try:
                await self.app(scope, receive, send_wrapper)
            finally:
                elapsed = time.perf_counter() - start
                route = _route_template(scope)
                span.update_name(f"{method} {route}")
                span.set_attribute("http.route", route)
                span.set_attribute("http.response.status_code", status)
                if scope.get("path") not in self.skip_paths:
                    METRICS.http_requests.labels(method, route, str(status)).inc()
                    METRICS.http_latency.labels(method, route).observe(elapsed)
                    logger.info(
                        "request completed",
                        extra={
                            "http_method": method,
                            "http_route": route,
                            "http_path": scope.get("path"),
                            "http_status": status,
                            "duration_ms": round(elapsed * 1000, 2),
                            "llm_calls": usage.llm_calls,
                            "llm_input_tokens": usage.input_tokens,
                            "llm_output_tokens": usage.output_tokens,
                            "llm_cost_usd": round(usage.cost_usd, 6),
                        },
                    )
                request_usage_var.reset(usage_token)
                request_id_var.reset(rid_token)


def install_observability(app: Any, *, metrics_path: str = "/metrics") -> None:
    """Wire logging, tracing, the request middleware and a /metrics route into an app.

    Works with FastAPI and plain Starlette applications.
    """
    from starlette.requests import Request
    from starlette.responses import Response

    configure_logging()
    configure_tracing()
    app.add_middleware(RequestContextMiddleware, skip_paths=(metrics_path,))
    if os.getenv("METRICS_ENABLED", "true").lower() in {"1", "true", "yes"}:

        async def metrics(request: Request) -> Response:
            body, content_type = metrics_response_body()
            return Response(content=body, media_type=content_type)

        app.add_route(metrics_path, metrics, methods=["GET"], include_in_schema=False)
