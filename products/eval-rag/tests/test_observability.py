import dataclasses
import json
import logging

from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

from rag.api import create_app as _create_app
from ragplatform.identity import AuthConfig, mint_dev_token
from rag.config import get_settings
from rag.llm import ResilientLLM
from ragplatform.observability import (
    JsonFormatter,
    RequestUsage,
    estimate_cost,
    record_llm_usage,
    request_id_var,
    request_usage_var,
)


AUTH_CFG = AuthConfig(mode="dev", dev_secret="test-secret-" + "x" * 32)
AUTH = {"Authorization": f"Bearer {mint_dev_token(AUTH_CFG, 'alice')}"}


def create_app(graph):
    settings = dataclasses.replace(get_settings(), auth=AUTH_CFG, rate_limit_per_minute=0)
    return _create_app(graph=graph, settings=settings)


class _Graph:
    def invoke(self, state):
        return {"answer": "ok", "confident": True, "groundedness": 1.0, "documents": []}


class _Message:
    def __init__(self, content, input_tokens=0, output_tokens=0):
        self.content = content
        self.usage_metadata = {"input_tokens": input_tokens, "output_tokens": output_tokens}


class ChatGoogleGenerativeAI:  # name drives the provider label
    model = "gemini-2.5-flash"

    def invoke(self, _):
        return _Message("hi", input_tokens=1000, output_tokens=200)


class ChatGroq:
    model_name = "llama-3.3-70b-versatile"

    def invoke(self, _):
        raise RuntimeError("down")


def _sample(name, **labels):
    return REGISTRY.get_sample_value(name, labels) or 0.0


def test_request_id_is_generated_and_echoed():
    client = TestClient(create_app(graph=_Graph()))
    r = client.get("/health")
    assert len(r.headers["x-request-id"]) == 32


def test_incoming_request_id_is_preserved():
    client = TestClient(create_app(graph=_Graph()))
    r = client.get("/health", headers={"X-Request-ID": "abc-123"})
    assert r.headers["x-request-id"] == "abc-123"


def test_unsafe_request_id_is_replaced():
    client = TestClient(create_app(graph=_Graph()))
    r = client.get("/health", headers={"X-Request-ID": "bad id\nwith newline"})
    assert r.headers["x-request-id"] != "bad id\nwith newline"


def test_metrics_endpoint_counts_requests_by_route_template():
    client = TestClient(create_app(graph=_Graph()))
    before = _sample("http_requests_total", method="POST", route="/query", status="200")
    client.post("/query", json={"question": "q"}, headers=AUTH)
    after = _sample("http_requests_total", method="POST", route="/query", status="200")
    assert after == before + 1
    body = client.get("/metrics").text
    assert "llm_tokens_total" in body
    assert "http_request_duration_seconds" in body


def test_estimate_cost_uses_price_table_and_env_override(monkeypatch):
    assert estimate_cost("gemini-2.5-flash", 1_000_000, 0) == 0.30
    assert estimate_cost("models/gemini-2.5-flash", 0, 1_000_000) == 2.50
    assert estimate_cost("unknown-model", 10, 10) == 0.0
    monkeypatch.setenv("LLM_PRICES_JSON", '{"unknown-model": [1, 2]}')
    assert estimate_cost("unknown-model", 1_000_000, 1_000_000) == 3.0


def test_malformed_price_override_is_ignored(monkeypatch):
    monkeypatch.setenv("LLM_PRICES_JSON", "not json")
    assert estimate_cost("gemini-2.5-flash", 1_000_000, 0) == 0.30


def test_record_llm_usage_accumulates_per_request():
    usage = RequestUsage()
    token = request_usage_var.set(usage)
    try:
        record_llm_usage("groq", "llama-3.3-70b-versatile", 100, 50)
        record_llm_usage("groq", "llama-3.3-70b-versatile", 100, 50)
    finally:
        request_usage_var.reset(token)
    assert usage.llm_calls == 2
    assert usage.input_tokens == 200
    assert usage.output_tokens == 100
    assert usage.cost_usd > 0


def test_resilient_llm_records_tokens_cost_and_fallback():
    tokens_before = _sample(
        "llm_tokens_total", provider="gemini", model="gemini-2.5-flash", kind="input"
    )
    llm = ResilientLLM(primary=ChatGoogleGenerativeAI())
    assert llm.invoke("q") == "hi"
    assert (
        _sample("llm_tokens_total", provider="gemini", model="gemini-2.5-flash", kind="input")
        == tokens_before + 1000
    )

    fallbacks_before = _sample("llm_fallbacks_total")
    errors_before = _sample(
        "llm_requests_total", provider="groq", model="llama-3.3-70b-versatile", outcome="error"
    )
    llm = ResilientLLM(primary=ChatGroq(), secondary=ChatGoogleGenerativeAI())
    assert llm.invoke("q") == "hi"
    assert _sample("llm_fallbacks_total") == fallbacks_before + 1
    assert (
        _sample(
            "llm_requests_total",
            provider="groq",
            model="llama-3.3-70b-versatile",
            outcome="error",
        )
        == errors_before + 1
    )


def test_json_formatter_includes_request_id_and_extras():
    token = request_id_var.set("rid-1")
    try:
        record = logging.LogRecord("x", logging.INFO, __file__, 1, "hello %s", ("w",), None)
        record.duration_ms = 12.5
        line = json.loads(JsonFormatter().format(record))
    finally:
        request_id_var.reset(token)
    assert line["msg"] == "hello w"
    assert line["request_id"] == "rid-1"
    assert line["duration_ms"] == 12.5
    assert line["level"] == "INFO"


def test_access_log_reports_llm_usage(caplog):
    class _SpendingGraph:
        def invoke(self, state):
            record_llm_usage("gemini", "gemini-2.5-flash", 10, 5)
            return {"answer": "ok", "confident": True, "groundedness": 1.0, "documents": []}

    client = TestClient(create_app(graph=_SpendingGraph()))
    with caplog.at_level(logging.INFO, logger="ragplatform.access"):
        client.post("/query", json={"question": "q"}, headers=AUTH)
    record = next(r for r in caplog.records if r.name == "ragplatform.access")
    assert record.llm_input_tokens == 10
    assert record.llm_output_tokens == 5
    assert record.http_route == "/query"
