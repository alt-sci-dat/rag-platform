from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings
from ragplatform.identity import AuthConfig


class Settings(BaseSettings):
    groq_api_key: str = ""
    chroma_path: str = "./chroma_db"
    chunk_size: int = 500
    chunk_overlap: int = 50
    top_k: int = 5
    max_retries: int = 3
    llm_model: str = "llama-3.3-70b-versatile"
    # Any sentence-transformers model name or local path. "hash" selects the
    # offline hashing embedder, which is only meant for tests and air-gapped dev.
    embed_model: str = "all-MiniLM-L6-v2"
    # Comma-separated list of allowed browser origins, or "*" for any.
    cors_origins: str = "*"
    max_upload_mb: int = 20
    max_files_per_upload: int = 5

    # --- API hardening (see README "Running in production") ---
    # Per-user bearer-token auth and roles (see app/auth.py and README
    # "Authentication and roles"). The default, oidc, refuses to start until
    # OIDC_ISSUER and OIDC_AUDIENCE are set.
    auth_mode: str = "oidc"
    oidc_issuer: str = ""
    oidc_audience: str = ""
    oidc_jwks_url: str = ""
    oidc_algorithms: str = "RS256"
    oidc_roles_claim: str = "roles"
    auth_admin_roles: str = "admin"
    auth_user_roles: str = ""
    dev_jwt_secret: str = ""
    auth_leeway_s: int = Field(30, ge=0)
    # Multi-tenancy: the token claim naming the caller's organisation (e.g. "tid",
    # "org_id"); empty puts everyone in DEFAULT_TENANT. TENANT_MODE and
    # DATABASE_URL are read by the shared platform (ragplatform.services).
    oidc_tenant_claim: str = ""
    default_tenant: str = "default"
    # Token bucket per user. 0 disables.
    rate_limit_per_minute: int = Field(30, ge=0)
    max_question_chars: int = Field(2000, gt=0, le=4096)
    # Body limit for JSON endpoints; /upload gets max_files * max_upload_mb + 1 MB.
    max_request_bytes: int = Field(16_384, gt=0)
    # Wall-clock budgets: one /chat (retrieval + LLM), and one /upload (parse + embed).
    request_timeout_s: float = Field(60.0, gt=0)
    upload_timeout_s: float = Field(300.0, gt=0)
    # Network timeout for a single LLM call (MAX_RETRIES attempts per provider).
    llm_timeout_s: float = Field(30.0, gt=0)

    # --- Production deployment (see docs/DEPLOYMENT.md) ---
    # Where document chunks live. "chroma" (embedded, or a server via CHROMA_HOST)
    # or "pgvector": Postgres with the pgvector extension at VECTOR_DATABASE_URL
    # (default: DATABASE_URL), which gives replicas, failover and point-in-time
    # backups. Move existing data with scripts/migrate_to_pgvector.py.
    vector_backend: Literal["chroma", "pgvector"] = "chroma"
    vector_database_url: str = ""
    # The shared platform database (tenants, audit log); read here only as the
    # default pgvector location.
    database_url: str = ""
    # With CHROMA_HOST set, documents live on a shared Chroma server instead of the
    # embedded store at CHROMA_PATH, so every replica (and the UI) sees the same data.
    chroma_host: str = ""
    chroma_port: int = Field(8000, gt=0)
    chroma_ssl: bool = False
    # Optional bearer token sent to the Chroma server (or an auth proxy in front of it).
    chroma_auth_token: str = ""
    # With REDIS_URL set (Redis or Valkey), rate limits, conversation history and the
    # answer cache are shared by all replicas. Without it they are per process.
    redis_url: str = ""
    # How long an idle session's history and cached answers are kept in Redis.
    session_ttl_s: int = Field(86_400, gt=0)
    # Minimum gap between Groq calls per process (free-tier pacing). 0 disables.
    llm_min_interval_s: float = Field(2.0, ge=0)
    # LLM gateway (ragplatform.llm). LLM_PROVIDER answers; LLM_FALLBACK takes over
    # when it fails or its circuit breaker is open. "ollama" is a self-hosted open
    # model (no key, no quota). "fake" returns a canned answer after
    # FAKE_LLM_LATENCY_S and exists only for load tests.
    llm_provider: Literal["groq", "ollama", "fake"] = "groq"
    llm_fallback: Literal["", "groq", "ollama"] = ""
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2:3b"
    # Skip a provider for LLM_BREAKER_RESET_S after this many consecutive failed
    # requests. 0 disables the breaker.
    llm_breaker_threshold: int = Field(5, ge=0)
    llm_breaker_reset_s: float = Field(30.0, gt=0)
    fake_llm_latency_s: float = Field(0.0, ge=0)

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8", "extra": "ignore"}

    @property
    def auth_config(self) -> AuthConfig:
        return AuthConfig(
            mode=self.auth_mode.strip().lower(),
            issuer=self.oidc_issuer.strip(),
            audience=self.oidc_audience.strip(),
            jwks_url=self.oidc_jwks_url.strip(),
            algorithms=_csv(self.oidc_algorithms) or ("RS256",),
            roles_claim=self.oidc_roles_claim.strip() or "roles",
            admin_roles=_csv(self.auth_admin_roles) or ("admin",),
            user_roles=_csv(self.auth_user_roles),
            dev_secret=self.dev_jwt_secret,
            leeway_s=self.auth_leeway_s,
            tenant_claim=self.oidc_tenant_claim.strip(),
            default_tenant=self.default_tenant.strip() or "default",
        )

    @property
    def max_upload_request_bytes(self) -> int:
        # Multipart framing adds a little per file; allow 1 MB of overhead.
        return self.max_files_per_upload * self.max_upload_mb * 1024 * 1024 + 1024 * 1024

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


def _csv(value: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in value.split(",") if part.strip())


settings = Settings()
