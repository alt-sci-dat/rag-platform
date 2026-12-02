"""Request IDs, structured logs, metrics and LLM token/cost accounting."""

import json
import logging

import httpx
import pytest
from prometheus_client import REGISTRY
from ragplatform.llm import LLMUnavailable
from ragplatform.observability import (
    JsonFormatter,
    RequestUsage,
    estimate_cost,
    record_llm_usage,
    request_id_var,
    request_usage_var,
)

from app.rag import RAGEngine, build_llm_gateway

RBI = "The Reserve Bank of India kept the repo rate unchanged at 6.50 percent in its policy review."


def _sample(name, **labels):
    return REGISTRY.get_sample_value(name, labels) or 0.0


def test_request_id_is_generated_and_echoed(client):
    r = client.get("/health")
    assert len(r.headers["x-request-id"]) == 32


def test_incoming_request_id_is_preserved(client):
    r = client.get("/health", headers={"X-Request-ID": "abc-123"})
    assert r.headers["x-request-id"] == "abc-123"


def test_unsafe_request_id_is_replaced(client):
    r = client.get("/health", headers={"X-Request-ID": "bad id with spaces"})
    assert r.headers["x-request-id"] != "bad id with spaces"


def test_metrics_endpoint_counts_requests_by_route_template(client):
    before = _sample("http_requests_total", method="GET", route="/health", status="200")
    client.get("/health")
    assert _sample("http_requests_total", method="GET", route="/health", status="200") == before + 1
    body = client.get("/metrics").text
    assert "llm_tokens_total" in body
    assert "http_request_duration_seconds" in body


def test_cache_and_ingest_metrics(client, pdf_bytes, llm_calls):
    pages_before = _sample("rag_ingested_pages_total")
    client.post("/upload", files=[("files", ("r.pdf", pdf_bytes([RBI]), "application/pdf"))])
    assert _sample("rag_ingested_pages_total") == pages_before + 1

    hits_before = _sample("rag_cache_lookups_total", result="hit")
    for _ in range(2):
        client.post("/chat", json={"question": "What is the repo rate?"})
    assert _sample("rag_cache_lookups_total", result="hit") == hits_before + 1


def test_estimate_cost_uses_price_table_and_env_override(monkeypatch):
    assert estimate_cost("llama-3.3-70b-versatile", 1_000_000, 1_000_000) == 0.59 + 0.79
    assert estimate_cost("unknown-model", 10, 10) == 0.0
    monkeypatch.setenv("LLM_PRICES_JSON", '{"unknown-model": [1, 2]}')
    assert estimate_cost("unknown-model", 1_000_000, 1_000_000) == 3.0
    monkeypatch.setenv("LLM_PRICES_JSON", "not json")
    assert estimate_cost("unknown-model", 10, 10) == 0.0


def test_record_llm_usage_accumulates_per_request():
    usage = RequestUsage()
    token = request_usage_var.set(usage)
    try:
        record_llm_usage("groq", "llama-3.3-70b-versatile", 100, 50)
        record_llm_usage("groq", "llama-3.3-70b-versatile", 100, 50)
    finally:
        request_usage_var.reset(token)
    assert (usage.llm_calls, usage.input_tokens, usage.output_tokens) == (2, 200, 100)
    assert usage.cost_usd > 0


def _engine_with_groq(monkeypatch, handler, **overrides):
    """A RAGEngine whose Groq provider talks to ``handler`` instead of the network."""
    from app.config import settings

    for key, value in {"llm_provider": "groq", "llm_fallback": "", "max_retries": 1,
                       "llm_min_interval_s": 0, **overrides}.items():
        monkeypatch.setattr(settings, key, value)
    rag = RAGEngine.__new__(RAGEngine)
    rag.llm = build_llm_gateway()
    for provider in rag.llm.providers:
        provider._client = httpx.Client(transport=httpx.MockTransport(handler))
    return rag


def test_groq_call_records_tokens_and_cost(monkeypatch):
    def handler(request):
        return httpx.Response(200, json={
            "choices": [{"message": {"content": "hi"}}],
            "usage": {"prompt_tokens": 1000, "completion_tokens": 200},
        })

    rag = _engine_with_groq(monkeypatch, handler)
    labels = {"provider": "groq", "model": "llama-3.3-70b-versatile"}
    before = _sample("llm_tokens_total", kind="input", **labels)
    cost_before = _sample("llm_cost_usd_total", **labels)
    assert rag._call_llm([{"role": "user", "content": "q"}]) == "hi"
    assert _sample("llm_tokens_total", kind="input", **labels) == before + 1000
    assert _sample("llm_cost_usd_total", **labels) > cost_before


def test_groq_failure_is_counted(monkeypatch):
    rag = _engine_with_groq(monkeypatch, lambda r: httpx.Response(429, text="slow down"))
    labels = {"provider": "groq", "model": "llama-3.3-70b-versatile", "outcome": "error"}
    before = _sample("llm_requests_total", **labels)
    with pytest.raises(LLMUnavailable):
        rag._call_llm([{"role": "user", "content": "q"}])
    assert _sample("llm_requests_total", **labels) == before + 1


def test_groq_outage_falls_back_to_ollama(monkeypatch):
    seen = []

    def handler(request):
        seen.append(request.url.host)
        if request.url.host == "api.groq.com":
            return httpx.Response(503, text="down")
        return httpx.Response(200, json={"message": {"content": "local"}})

    rag = _engine_with_groq(monkeypatch, handler, llm_fallback="ollama",
                            ollama_base_url="http://ollama:11434", llm_breaker_threshold=1)
    fallbacks = _sample("llm_fallbacks_total")
    assert rag._call_llm([{"role": "user", "content": "q"}]) == "local"
    assert _sample("llm_fallbacks_total") == fallbacks + 1
    # Groq's breaker is now open: the next call goes straight to Ollama.
    seen.clear()
    assert rag._call_llm([{"role": "user", "content": "q"}]) == "local"
    assert seen == ["ollama"]


def test_ollama_only_needs_no_key(monkeypatch):
    rag = _engine_with_groq(
        monkeypatch,
        lambda r: httpx.Response(200, json={"message": {"content": "ok"}}),
        llm_provider="ollama",
        groq_api_key="",
    )
    assert [p.name for p in rag.llm.providers] == ["ollama"]
    assert rag._call_llm([{"role": "user", "content": "q"}]) == "ok"


def test_json_formatter_includes_request_id_and_extras():
    token = request_id_var.set("rid-1")
    try:
        record = logging.LogRecord("x", logging.INFO, __file__, 1, "hello %s", ("w",), None)
        record.duration_ms = 12.5
        line = json.loads(JsonFormatter().format(record))
    finally:
        request_id_var.reset(token)
    assert (line["msg"], line["request_id"], line["duration_ms"]) == ("hello w", "rid-1", 12.5)
    assert line["service"] == "docchat"


def test_access_log_reports_route_and_status(client, caplog):
    with caplog.at_level(logging.INFO, logger="ragplatform.access"):
        client.get("/health", headers={"X-Request-ID": "log-check"})
    record = next(r for r in caplog.records if r.name == "ragplatform.access")
    assert record.http_route == "/health"
    assert record.http_status == 200


def test_rejected_requests_are_counted(client):
    """Observability wraps the auth guard, so 401s show up in the request metrics."""
    before = _sample("http_requests_total", method="POST", route="/chat", status="401")
    bad = {"Authorization": "Bearer not-a-token"}
    assert client.post("/chat", json={"question": "q"}, headers=bad).status_code == 401
    assert _sample("http_requests_total", method="POST", route="/chat", status="401") == before + 1
