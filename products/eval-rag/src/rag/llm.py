from __future__ import annotations

import logging
import time
from typing import Any, Protocol

from ragplatform.llm import LangChainProvider, LLMGateway
from ragplatform.llm import describe_langchain_model as _describe  # noqa: F401 - re-export
from ragplatform.llm import message_text as _text  # noqa: F401 - re-export
from ragplatform.llm import message_usage as _usage  # noqa: F401 - re-export

logger = logging.getLogger(__name__)


class ChatModel(Protocol):
    def invoke(self, prompt: str, /) -> Any: ...


class ResilientLLM(LLMGateway):
    """The shared LLM gateway over LangChain chat models.

    Calls the primary, then each fallback in order. A circuit breaker per model
    skips one that keeps failing (``LLM_BREAKER_THRESHOLD`` consecutive errors)
    for ``LLM_BREAKER_RESET_S`` seconds. Retries are left to each SDK
    (``LLM_MAX_RETRIES``), so the gateway itself does not retry.
    """

    def __init__(
        self,
        primary: ChatModel,
        secondary: ChatModel | None = None,
        *,
        fallbacks: tuple[ChatModel, ...] = (),
        breaker_threshold: int = 5,
        breaker_reset_s: float = 30.0,
    ) -> None:
        models = [primary, *([secondary] if secondary is not None else []), *fallbacks]
        super().__init__(
            [LangChainProvider(m) for m in models],
            retries=0,
            breaker_threshold=breaker_threshold,
            breaker_reset_s=breaker_reset_s,
        )
        self._primary = primary
        self._secondary = secondary
        self._models = models


def _breaker(settings) -> dict[str, Any]:
    return {
        "breaker_threshold": getattr(settings, "llm_breaker_threshold", 5),
        "breaker_reset_s": getattr(settings, "llm_breaker_reset_s", 30.0),
    }


class FakeLLM:
    """Load-test stand-in for the real LLM: sleeps, then returns a canned reply.

    It lets a load test measure the service itself (retrieval, embedding, the API
    and the vector store) without spending provider quota. Never use it for real
    traffic: answers are not generated from the documents.
    """

    ANSWER = "This is a synthetic answer from the load-test LLM (LLM_PROVIDER=fake)."

    def __init__(self, latency_s: float = 0.0):
        self.latency_s = latency_s

    def invoke(self, prompt: str) -> str:
        if self.latency_s:
            time.sleep(self.latency_s)
        # The groundedness grader asks for a bare score; everything else gets the answer.
        return "0.95" if "strict grader" in prompt else self.ANSWER


def get_llm(settings, fallback: bool = True) -> ResilientLLM | FakeLLM:
    """Build the generator. ``fallback=False`` disables the Groq fallback, which
    the eval uses so every answer comes from the model actually under test."""
    if settings.llm_provider == "fake":
        logger.warning("LLM_PROVIDER=fake: answers are synthetic. Use only for load tests.")
        return FakeLLM(settings.fake_llm_latency_s)
    if settings.llm_provider == "ollama":
        return ResilientLLM(primary=_ollama(settings, settings.ollama_model), **_breaker(settings))
    if settings.llm_provider != "gemini":
        raise ValueError(
            f"Unknown LLM_PROVIDER {settings.llm_provider!r}; use 'gemini', 'ollama' or 'fake'"
        )
    from langchain_groq import ChatGroq

    primary = _gemini(settings, settings.gemini_model)
    secondary = None
    if fallback and settings.groq_api_key:
        secondary = ChatGroq(
            model=settings.groq_model,
            api_key=settings.groq_api_key,
            temperature=0,
            timeout=settings.llm_timeout_s,
            max_retries=settings.llm_max_retries,
        )
    # Last resort: a local open model, so answers keep flowing when both free
    # cloud quotas are spent (LLM_LOCAL_FALLBACK=true, needs OLLAMA_BASE_URL).
    local = (_ollama(settings, settings.ollama_model),) if fallback and getattr(
        settings, "llm_local_fallback", False
    ) else ()
    return ResilientLLM(
        primary=primary, secondary=secondary, fallbacks=local, **_breaker(settings)
    )


def get_grader_llm(settings) -> ResilientLLM | None:
    """Separate guardrail grader, or None to let the generator grade itself."""
    if not settings.guardrail_model:
        return None
    provider = settings.guardrail_provider or settings.llm_provider
    if provider == "ollama":
        return ResilientLLM(primary=_ollama(settings, settings.guardrail_model), **_breaker(settings))
    if provider == "gemini":
        return ResilientLLM(primary=_gemini(settings, settings.guardrail_model), **_breaker(settings))
    raise ValueError(f"Unknown GUARDRAIL_PROVIDER {provider!r}; use 'gemini' or 'ollama'")


def generator_model(settings) -> str:
    """Name of the model that generates answers (fallback excluded)."""
    return settings.ollama_model if settings.llm_provider == "ollama" else settings.gemini_model


_LIMITERS: dict[float, object] = {}


def gemini_rate_limiter(rpm: float):
    """One shared limiter per requests-per-minute value, or None when rpm <= 0.

    Free-tier Gemini quotas are per project, so generation and guardrail
    grading must draw from the same bucket.
    """
    if rpm <= 0:
        return None
    if rpm not in _LIMITERS:
        from langchain_core.rate_limiters import InMemoryRateLimiter

        _LIMITERS[rpm] = InMemoryRateLimiter(
            requests_per_second=rpm / 60, check_every_n_seconds=0.1, max_bucket_size=1
        )
    return _LIMITERS[rpm]


def _gemini(settings, model: str):
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=model,
        google_api_key=settings.gemini_api_key,
        temperature=0,
        timeout=getattr(settings, "llm_timeout_s", None),
        max_retries=getattr(settings, "llm_max_retries", 2),
        rate_limiter=gemini_rate_limiter(settings.llm_rpm),
    )


def _ollama(settings, model: str):
    from langchain_ollama import ChatOllama

    # Ollama's default 2k context silently truncates RAG and RAGAS prompts.
    return ChatOllama(model=model, base_url=settings.ollama_base_url, temperature=0,
                      num_ctx=8192)


def get_judge_llm(settings):
    """Build the eval judge chat model from JUDGE_PROVIDER / JUDGE_MODEL."""
    if settings.judge_provider == "groq":
        if not settings.groq_api_key:
            raise ValueError("JUDGE_PROVIDER=groq requires GROQ_API_KEY")
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=settings.judge_model, api_key=settings.groq_api_key, temperature=0
        )
    if settings.judge_provider == "gemini":
        if not settings.gemini_api_key:
            raise ValueError("JUDGE_PROVIDER=gemini requires GEMINI_API_KEY")
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=settings.judge_model, google_api_key=settings.gemini_api_key, temperature=0
        )
    if settings.judge_provider == "ollama":
        return _ollama(settings, settings.judge_model)
    raise ValueError(
        f"Unknown JUDGE_PROVIDER {settings.judge_provider!r}; use 'groq', 'gemini' or 'ollama'"
    )
