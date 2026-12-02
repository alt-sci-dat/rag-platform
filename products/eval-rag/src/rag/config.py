from __future__ import annotations

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

from ragplatform.identity import AuthConfig

load_dotenv()


# Generator providers. "fake" is for load tests only (see rag.llm.FakeLLM).
LLM_PROVIDERS = ("gemini", "ollama", "fake")


@dataclass(frozen=True)
class Settings:
    llm_provider: str
    ollama_model: str
    ollama_base_url: str
    gemini_model: str
    groq_model: str
    embedding_model: str
    guardrail_provider: str
    guardrail_model: str
    judge_provider: str
    judge_model: str
    judge_embedding_model: str
    chroma_dir: str
    collection_name: str
    groundedness_threshold: float
    chunk_size: int
    chunk_overlap: int
    top_k: int
    llm_rpm: float
    gemini_api_key: str | None
    groq_api_key: str | None
    # --- API hardening (see README "Running in production") ---
    # Per-user bearer-token auth and roles (see rag/auth.py and README
    # "Authentication and roles"). The default, oidc, refuses to start until
    # OIDC_ISSUER and OIDC_AUDIENCE are set.
    auth: AuthConfig = field(default_factory=AuthConfig)
    # Per-user request budget (token bucket: refills continuously, bursts up to
    # the per-minute amount). 0 disables rate limiting.
    rate_limit_per_minute: int = 30
    max_question_chars: int = 2000
    max_request_bytes: int = 16_384
    # Wall-clock budget for one /query (retrieve + generate + grade).
    request_timeout_s: float = 60.0
    # Per-LLM-call network timeout and SDK retry count.
    llm_timeout_s: float = 30.0
    llm_max_retries: int = 2
    # LLM gateway circuit breaker: after this many consecutive failures a model is
    # skipped for LLM_BREAKER_RESET_S seconds (0 disables). LLM_LOCAL_FALLBACK
    # adds the local Ollama model as the last link of the Gemini -> Groq chain.
    llm_breaker_threshold: int = 5
    llm_breaker_reset_s: float = 30.0
    llm_local_fallback: bool = False
    # --- Production deployment (see docs/DEPLOYMENT.md) ---
    # When CHROMA_HOST is set, the vector store is a shared Chroma server instead of
    # the embedded on-disk index at CHROMA_DIR, so every replica sees the same data.
    # "chroma" (default) or "pgvector": Postgres + pgvector at VECTOR_DATABASE_URL
    # (default DATABASE_URL), which gives replicas, failover and PITR backups.
    vector_backend: str = "chroma"
    vector_database_url: str | None = None
    chroma_host: str | None = None
    chroma_port: int = 8000
    chroma_ssl: bool = False
    # Optional bearer token sent to the Chroma server (or to an auth proxy in front of it).
    chroma_auth_token: str | None = None
    # When REDIS_URL is set (Redis or Valkey), the rate limiter is shared by all
    # replicas. Without it each process keeps its own budget.
    redis_url: str | None = None
    # LLM_PROVIDER=fake returns a canned answer after FAKE_LLM_LATENCY_S seconds;
    # it exists only for load tests.
    fake_llm_latency_s: float = 0.0


def _bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    value = raw.strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean (true/false), got {raw!r}")


def _csv(name: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in os.getenv(name, "").split(",") if part.strip())


def _positive(name: str, value: float, *, allow_zero: bool = False) -> None:
    if value < 0 or (value == 0 and not allow_zero):
        raise ValueError(f"{name} must be {'>= 0' if allow_zero else '> 0'}, got {value}")


def get_auth_config() -> AuthConfig:
    leeway = int(os.getenv("AUTH_LEEWAY_S", "30"))
    _positive("AUTH_LEEWAY_S", leeway, allow_zero=True)
    return AuthConfig(
        mode=os.getenv("AUTH_MODE", "oidc").strip().lower(),
        issuer=os.getenv("OIDC_ISSUER", "").strip(),
        audience=os.getenv("OIDC_AUDIENCE", "").strip(),
        jwks_url=os.getenv("OIDC_JWKS_URL", "").strip(),
        algorithms=_csv("OIDC_ALGORITHMS") or ("RS256",),
        roles_claim=os.getenv("OIDC_ROLES_CLAIM", "roles").strip() or "roles",
        admin_roles=_csv("AUTH_ADMIN_ROLES") or ("admin",),
        user_roles=_csv("AUTH_USER_ROLES"),
        dev_secret=os.getenv("DEV_JWT_SECRET", ""),
        leeway_s=leeway,
        tenant_claim=os.getenv("OIDC_TENANT_CLAIM", "").strip(),
        default_tenant=os.getenv("DEFAULT_TENANT", "default").strip() or "default",
    )


def get_settings() -> Settings:
    rate_limit = int(os.getenv("RATE_LIMIT_PER_MINUTE", "30"))
    max_question = int(os.getenv("MAX_QUESTION_CHARS", "2000"))
    max_bytes = int(os.getenv("MAX_REQUEST_BYTES", "16384"))
    request_timeout = float(os.getenv("REQUEST_TIMEOUT_S", "60"))
    llm_timeout = float(os.getenv("LLM_TIMEOUT_S", "30"))
    llm_retries = int(os.getenv("LLM_MAX_RETRIES", "2"))
    chroma_port = int(os.getenv("CHROMA_PORT", "8000"))
    fake_latency = float(os.getenv("FAKE_LLM_LATENCY_S", "0"))
    breaker_threshold = int(os.getenv("LLM_BREAKER_THRESHOLD", "5"))
    breaker_reset = float(os.getenv("LLM_BREAKER_RESET_S", "30"))
    llm_provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower() or "gemini"
    if llm_provider not in LLM_PROVIDERS:
        raise ValueError(
            f"LLM_PROVIDER must be one of {', '.join(LLM_PROVIDERS)}, got {llm_provider!r}"
        )
    _positive("RATE_LIMIT_PER_MINUTE", rate_limit, allow_zero=True)
    _positive("MAX_QUESTION_CHARS", max_question)
    _positive("MAX_REQUEST_BYTES", max_bytes)
    _positive("REQUEST_TIMEOUT_S", request_timeout)
    _positive("LLM_TIMEOUT_S", llm_timeout)
    _positive("LLM_MAX_RETRIES", llm_retries, allow_zero=True)
    _positive("CHROMA_PORT", chroma_port)
    vector_backend = os.getenv("VECTOR_BACKEND", "chroma").strip().lower() or "chroma"
    if vector_backend not in ("chroma", "pgvector"):
        raise ValueError(f"VECTOR_BACKEND must be chroma or pgvector, got {vector_backend!r}")
    _positive("FAKE_LLM_LATENCY_S", fake_latency, allow_zero=True)
    _positive("LLM_BREAKER_THRESHOLD", breaker_threshold, allow_zero=True)
    _positive("LLM_BREAKER_RESET_S", breaker_reset)
    return Settings(
        # Generator provider (validated above): "gemini" (default, with Groq
        # fallback), "ollama" (local open model, no API key; what CI uses for the
        # eval) or "fake" (canned answers, load tests only).
        llm_provider=llm_provider,
        ollama_model=os.getenv("OLLAMA_MODEL", "llama3.2:3b"),
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        groq_model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
        embedding_model=os.getenv(
            "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        ),
        # Groundedness guardrail grader. Empty model = the generator grades its
        # own answers (the original behaviour). Small local generators are poor
        # graders: Llama 3.2 3B scored correct answers 0 and the guardrail
        # replaced them, so CI uses a separate grader.
        guardrail_provider=os.getenv("GUARDRAIL_PROVIDER", "").strip().lower(),
        guardrail_model=os.getenv("GUARDRAIL_MODEL", ""),
        # Eval judge ("groq", "gemini" or "ollama"). Must differ from the model
        # under test: a model grading its own answers inflates scores. The eval
        # disables the Groq fallback, so the Llama judge never grades its own output.
        judge_provider=os.getenv("JUDGE_PROVIDER", "groq").strip().lower(),
        judge_model=os.getenv("JUDGE_MODEL", "llama-3.3-70b-versatile"),
        # Local embeddings used only by RAGAS answer_relevancy; a different model
        # from the retriever's so the judge doesn't share its blind spots.
        judge_embedding_model=os.getenv("JUDGE_EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"),
        chroma_dir=os.getenv("CHROMA_DIR", "./chroma_db"),
        collection_name=os.getenv("COLLECTION_NAME", "docs"),
        groundedness_threshold=float(os.getenv("GROUNDEDNESS_THRESHOLD", "0.7")),
        chunk_size=int(os.getenv("CHUNK_SIZE", "800")),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "120")),
        top_k=int(os.getenv("TOP_K", "4")),
        # Client-side cap on Gemini requests per minute, shared by generation and
        # guardrail grading (0 = no cap). Lets the eval fit a free-tier quota.
        llm_rpm=float(os.getenv("LLM_RPM", "0") or 0),
        gemini_api_key=os.getenv("GEMINI_API_KEY"),
        groq_api_key=os.getenv("GROQ_API_KEY"),
        auth=get_auth_config(),
        rate_limit_per_minute=rate_limit,
        max_question_chars=max_question,
        max_request_bytes=max_bytes,
        request_timeout_s=request_timeout,
        llm_timeout_s=llm_timeout,
        llm_max_retries=llm_retries,
        llm_breaker_threshold=breaker_threshold,
        llm_breaker_reset_s=breaker_reset,
        llm_local_fallback=_bool("LLM_LOCAL_FALLBACK"),
        vector_backend=vector_backend,
        vector_database_url=os.getenv("VECTOR_DATABASE_URL") or os.getenv("DATABASE_URL") or None,
        chroma_host=os.getenv("CHROMA_HOST") or None,
        chroma_port=chroma_port,
        chroma_ssl=_bool("CHROMA_SSL"),
        chroma_auth_token=os.getenv("CHROMA_AUTH_TOKEN") or None,
        redis_url=os.getenv("REDIS_URL") or None,
        fake_llm_latency_s=fake_latency,
    )
