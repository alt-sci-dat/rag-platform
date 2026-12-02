"""The gateway against a real Ollama server (CI job "Gateway against a real
Ollama model"). Skipped unless PLATFORM_TEST_OLLAMA_URL is set."""

import os

import pytest

from ragplatform.llm import LLMGateway, OpenAICompatibleProvider, ollama_provider
from ragplatform.observability import METRICS

URL = os.getenv("PLATFORM_TEST_OLLAMA_URL", "")
MODEL = os.getenv("PLATFORM_TEST_OLLAMA_MODEL", "qwen2.5:0.5b")

pytestmark = pytest.mark.skipif(not URL, reason="PLATFORM_TEST_OLLAMA_URL not set")


def test_ollama_answers_with_token_counts():
    out = ollama_provider(URL, MODEL, timeout_s=120, max_tokens=32).complete(
        [
            {"role": "system", "content": "Answer with one word."},
            {"role": "user", "content": "What colour is a clear daytime sky?"},
        ]
    )
    assert out.text.strip()
    assert out.input_tokens > 0 and out.output_tokens > 0


def test_dead_cloud_provider_falls_back_to_local_model():
    # Nothing listens on port 9: every call fails at once, like an outage.
    dead = OpenAICompatibleProvider("groq", "http://127.0.0.1:9", "llama", timeout_s=2)
    local = ollama_provider(URL, MODEL, timeout_s=120, max_tokens=32)
    gw = LLMGateway([dead, local], retries=1, backoff_s=0, breaker_threshold=1)
    before = METRICS.registry.get_sample_value("llm_fallbacks_total") or 0
    assert gw.invoke("Reply with the word ok.").strip()
    assert (METRICS.registry.get_sample_value("llm_fallbacks_total") or 0) == before + 1
    # The dead provider's breaker is open, so the next call goes straight to Ollama.
    assert gw.breaker(0).state == "open"
    assert gw.invoke("Reply with the word ok.").strip()
