import json
from types import SimpleNamespace

import httpx
import pytest

from ragplatform.llm import (
    CircuitBreaker,
    Completion,
    FakeProvider,
    LangChainProvider,
    LLMGateway,
    LLMUnavailable,
    OpenAICompatibleProvider,
    ProviderError,
    groq_provider,
    message_text,
    ollama_provider,
)
from ragplatform.observability import METRICS


def _sample(name, **labels):
    v = METRICS.registry.get_sample_value(name, labels or None)
    return v or 0.0


class _Scripted:
    """Provider that replays a script of results/exceptions."""

    def __init__(self, name, *script):
        self.name = name
        self.model = f"{name}-model"
        self.script = list(script)
        self.calls = 0

    def complete(self, messages):
        self.calls += 1
        item = self.script.pop(0) if self.script else "ok"
        if isinstance(item, BaseException):
            raise item
        return Completion(item, self.name, self.model, 10, 5)


def _gateway(*providers, **kw):
    kw.setdefault("sleep", lambda _s: None)
    return LLMGateway(list(providers), **kw)


def test_primary_answers():
    p = _Scripted("a", "hello")
    assert _gateway(p).invoke("hi") == "hello"


def test_retryable_errors_are_retried_then_succeed():
    p = _Scripted("a", ProviderError("429"), ProviderError("503"), "ok")
    slept = []
    gw = _gateway(p, retries=2, backoff_s=1, sleep=slept.append)
    assert gw.invoke("hi") == "ok"
    assert p.calls == 3
    assert slept == [1, 2]


def test_non_retryable_error_falls_back_immediately():
    a = _Scripted("a", ProviderError("401", retryable=False))
    b = _Scripted("b", "from b")
    before = _sample("llm_fallbacks_total")
    assert _gateway(a, b).invoke("hi") == "from b"
    assert a.calls == 1
    assert _sample("llm_fallbacks_total") == before + 1


def test_sdk_exceptions_are_not_retried_by_the_gateway():
    a = _Scripted("a", RuntimeError("sdk gave up"))
    b = _Scripted("b", "from b")
    assert _gateway(a, b, retries=3).invoke("hi") == "from b"
    assert a.calls == 1


def test_all_providers_failing_raises_unavailable():
    a = _Scripted("a", RuntimeError("x"))
    b = _Scripted("b", RuntimeError("y"))
    with pytest.raises(LLMUnavailable) as err:
        _gateway(a, b).invoke("hi")
    assert [name for name, _ in err.value.errors] == ["a", "b"]


def test_breaker_skips_a_dead_provider_then_retries_it():
    now = [0.0]
    a = _Scripted("a", *[RuntimeError("down")] * 3)
    b = _Scripted("b", *["b"] * 10)
    gw = _gateway(a, b, breaker_threshold=2, breaker_reset_s=30, clock=lambda: now[0])
    gw.invoke("1")
    gw.invoke("2")
    assert gw.breaker(0).state == CircuitBreaker.OPEN
    assert a.calls == 2
    gw.invoke("3")  # skipped: no call to a
    assert a.calls == 2
    assert _sample("llm_circuit_open", provider="a", model="a-model") == 1
    now[0] = 31  # half-open: one trial, which fails and re-opens
    gw.invoke("4")
    assert a.calls == 3 and gw.breaker(0).state == CircuitBreaker.OPEN
    now[0] = 62  # trial succeeds: closed again
    assert gw.invoke("5") == "ok"
    assert gw.breaker(0).state == CircuitBreaker.CLOSED
    assert _sample("llm_circuit_open", provider="a", model="a-model") == 0


def test_breaker_open_on_only_provider_is_unavailable():
    a = _Scripted("a", RuntimeError("down"))
    gw = _gateway(a, breaker_threshold=1, clock=lambda: 0.0)
    with pytest.raises(LLMUnavailable):
        gw.invoke("1")
    with pytest.raises(LLMUnavailable) as err:
        gw.invoke("2")
    assert err.value.errors == [("a", None)]
    assert a.calls == 1


def test_half_open_admits_one_trial_at_a_time():
    now = [0.0]
    br = CircuitBreaker(1, 10, clock=lambda: now[0])
    br.record_failure()
    assert not br.allow()
    now[0] = 10
    assert br.allow()
    assert not br.allow()
    br.record_success()
    assert br.allow() and br.state == CircuitBreaker.CLOSED


def test_zero_threshold_disables_breaker():
    br = CircuitBreaker(0)
    for _ in range(10):
        br.record_failure()
    assert br.allow() and br.state == CircuitBreaker.CLOSED


def test_calls_are_metered():
    labels = {"provider": "m", "model": "m-model"}
    before = _sample("llm_requests_total", outcome="success", **labels)
    tokens = _sample("llm_tokens_total", kind="input", **labels)
    _gateway(_Scripted("m", "x")).invoke("hi")
    assert _sample("llm_requests_total", outcome="success", **labels) == before + 1
    assert _sample("llm_tokens_total", kind="input", **labels) == tokens + 10


def test_empty_chain_rejected():
    with pytest.raises(ValueError):
        LLMGateway([])


# --- OpenAI-compatible provider over a mock transport ---------------------------------


def _client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_openai_compatible_request_and_usage():
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization")
        seen["body"] = request.read()
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "answer"}}],
                "usage": {"prompt_tokens": 7, "completion_tokens": 3},
            },
        )

    p = groq_provider("k", "llama", client=_client(handler))
    out = p.complete([{"role": "user", "content": "q"}])
    assert out == Completion("answer", "groq", "llama", 7, 3)
    assert seen["url"] == "https://api.groq.com/openai/v1/chat/completions"
    assert seen["auth"] == "Bearer k"
    assert b'"model":"llama"' in seen["body"].replace(b" ", b"")


def test_ollama_provider_sends_context_size_and_no_key():
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization")
        seen["body"] = request.read()
        return httpx.Response(
            200, json={"message": {"content": "x"}, "prompt_eval_count": 9, "eval_count": 2}
        )

    p = ollama_provider("http://ollama:11434/", "llama3.2:3b", client=_client(handler))
    out = p.complete([{"role": "user", "content": "q"}])
    assert out == Completion("x", "ollama", "llama3.2:3b", 9, 2)
    assert seen["url"] == "http://ollama:11434/api/chat"
    assert seen["auth"] is None
    body = json.loads(seen["body"])
    assert body["options"]["num_ctx"] == 8192 and body["stream"] is False


@pytest.mark.parametrize(
    ("status", "retryable"), [(429, True), (500, True), (503, True), (400, False), (401, False)]
)
def test_http_errors_classified(status, retryable):
    p = OpenAICompatibleProvider(
        "x", "http://x", "m", client=_client(lambda r: httpx.Response(status, text="nope"))
    )
    with pytest.raises(ProviderError) as err:
        p.complete([{"role": "user", "content": "q"}])
    assert err.value.retryable is retryable
    assert err.value.status == status


def test_transport_errors_are_retryable():
    def handler(request):
        raise httpx.ConnectError("refused")

    p = OpenAICompatibleProvider("x", "http://x", "m", client=_client(handler))
    with pytest.raises(ProviderError) as err:
        p.complete([{"role": "user", "content": "q"}])
    assert err.value.retryable


def test_malformed_reply_is_a_provider_error():
    p = OpenAICompatibleProvider(
        "x", "http://x", "m", client=_client(lambda r: httpx.Response(200, json={"oops": 1}))
    )
    with pytest.raises(ProviderError):
        p.complete([{"role": "user", "content": "q"}])


# --- LangChain adapter and fake -------------------------------------------------------


class ChatGoogleGenerativeAI:
    model = "gemini-2.5-flash"

    def __init__(self):
        self.payloads = []

    def invoke(self, payload):
        self.payloads.append(payload)
        return SimpleNamespace(
            content=[{"type": "text", "text": "Hello"}, {"type": "image"}],
            usage_metadata={"input_tokens": 4, "output_tokens": 2},
        )


def test_langchain_adapter_labels_and_text():
    model = ChatGoogleGenerativeAI()
    p = LangChainProvider(model)
    assert (p.name, p.model) == ("gemini", "gemini-2.5-flash")
    out = p.complete([{"role": "user", "content": "plain prompt"}])
    assert out == Completion("Hello", "gemini", "gemini-2.5-flash", 4, 2)
    assert model.payloads[-1] == "plain prompt"
    p.complete([{"role": "system", "content": "s"}, {"role": "user", "content": "u"}])
    assert model.payloads[-1] == [("system", "s"), ("user", "u")]


def test_message_text_variants():
    assert message_text(SimpleNamespace(content="plain")) == "plain"
    assert message_text("raw") == "raw"
    assert message_text(SimpleNamespace(content=["a", {"type": "text", "text": "b"}])) == "ab"


def test_fake_provider_answers_and_grades():
    p = FakeProvider("canned")
    assert p.complete([{"role": "user", "content": "q"}]).text == "canned"
    assert p.complete([{"role": "user", "content": "You are a strict grader"}]).text == "0.95"
