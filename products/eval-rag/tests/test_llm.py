from rag.llm import ResilientLLM


class _Fail:
    def invoke(self, _):
        raise RuntimeError("rate limited")


class _Ok:
    def __init__(self, text):
        self._text = text

    def invoke(self, _):
        class M:  # mimic langchain message
            content = self._text
        return M()


def test_falls_back_to_secondary():
    llm = ResilientLLM(primary=_Fail(), secondary=_Ok("hi from groq"))
    assert llm.invoke("q") == "hi from groq"


def test_uses_primary_when_ok():
    llm = ResilientLLM(primary=_Ok("hi from gemini"), secondary=_Fail())
    assert llm.invoke("q") == "hi from gemini"


def test_text_handles_langchain_v1_content_blocks():
    from types import SimpleNamespace

    from rag.llm import _text

    assert _text(SimpleNamespace(content="plain")) == "plain"
    blocks = [
        {"type": "thinking", "thinking": "hidden"},
        {"type": "text", "text": "Hello, "},
        "world",
    ]
    assert _text(SimpleNamespace(content=blocks)) == "Hello, world"
def _settings(**kw):
    from rag.config import get_settings
    import dataclasses

    return dataclasses.replace(get_settings(), **kw)


def test_get_llm_without_fallback_has_no_secondary():
    from rag.llm import get_llm

    llm = get_llm(_settings(gemini_api_key="x", groq_api_key="y"), fallback=False)
    assert llm._secondary is None


def test_judge_requires_key_and_known_provider():
    import pytest
    from rag.llm import get_judge_llm

    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        get_judge_llm(_settings(judge_provider="groq", groq_api_key=None))
    with pytest.raises(ValueError, match="Unknown JUDGE_PROVIDER"):
        get_judge_llm(_settings(judge_provider="openai"))
    judge = get_judge_llm(_settings(judge_provider="groq", groq_api_key="k"))
    assert judge.model_name == "llama-3.3-70b-versatile"


def test_ollama_generator_and_judge_need_no_keys():
    from rag.llm import generator_model, get_judge_llm, get_llm

    s = _settings(llm_provider="ollama", ollama_model="llama3.2:3b", judge_provider="ollama",
                  judge_model="qwen2.5:3b", gemini_api_key=None, groq_api_key=None)
    assert generator_model(s) == "llama3.2:3b"
    assert get_llm(s)._secondary is None
    judge = get_judge_llm(s)
    assert judge.model == "qwen2.5:3b" and judge.num_ctx == 8192


def test_grader_defaults_to_none_and_builds_when_set():
    from rag.llm import get_grader_llm

    assert get_grader_llm(_settings(guardrail_model="")) is None
    g = get_grader_llm(_settings(llm_provider="ollama", guardrail_model="qwen2.5:3b"))
    assert g._primary.model == "qwen2.5:3b"


def test_gemini_rate_limiter_is_shared_by_generator_and_grader():
    from rag.llm import gemini_rate_limiter, get_grader_llm, get_llm

    assert gemini_rate_limiter(0) is None
    s = _settings(llm_provider="gemini", gemini_api_key="x", llm_rpm=8,
                  guardrail_provider="gemini", guardrail_model="gemini-2.5-flash-lite")
    gen = get_llm(s, fallback=False)._primary
    grader = get_grader_llm(s)._primary
    assert gen.rate_limiter is not None
    assert gen.rate_limiter is grader.rate_limiter is gemini_rate_limiter(8)
    assert get_llm(_settings(gemini_api_key="x", llm_rpm=0))._primary.rate_limiter is None


def test_local_fallback_appends_ollama_and_breaker_settings_apply():
    from rag.llm import get_llm

    s = _settings(gemini_api_key="x", groq_api_key="y", llm_local_fallback=True,
                  llm_breaker_threshold=2, llm_breaker_reset_s=5.0)
    llm = get_llm(s)
    assert [p.name for p in llm.providers] == ["gemini", "groq", "ollama"]
    assert llm.breaker(0).threshold == 2 and llm.breaker(0).reset_after_s == 5.0
    assert [p.name for p in get_llm(s, fallback=False).providers] == ["gemini"]


def test_breaker_skips_failing_primary():
    llm = ResilientLLM(primary=_Fail(), secondary=_Ok("b"), breaker_threshold=1)
    assert llm.invoke("q") == "b"
    assert llm.breaker(0).state == "open"
    assert llm.invoke("q") == "b"
