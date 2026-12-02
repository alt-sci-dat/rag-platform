from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Security, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from ragplatform.identity import ROLE_ADMIN, ROLE_USER, AuthConfigError, Authenticator, AuthError, Principal
from ragplatform.admin import admin_router
from ragplatform.audit import DENIED, fingerprint
from ragplatform.observability import install_observability
from ragplatform.services import PlatformServices
from ragplatform.http import BodySizeLimitMiddleware, build_rate_limiter, retry_after_header

logger = logging.getLogger(__name__)

# Absolute ceiling enforced by the schema; the configurable MAX_QUESTION_CHARS
# (default 2000) is checked in the handler and must not exceed this.
_SCHEMA_MAX_QUESTION_CHARS = 20_000


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=_SCHEMA_MAX_QUESTION_CHARS)


class QueryResponse(BaseModel):
    answer: str
    confident: bool
    groundedness: float
    sources: list[str]


class MeResponse(BaseModel):
    id: str
    subject: str
    issuer: str
    name: str
    roles: list[str]
    tenant_id: str


class ConfigError(RuntimeError):
    """Raised at startup when the API would otherwise run in an unsafe configuration."""


# How long a single readiness check may take before the pod is reported not ready.
_READY_CHECK_TIMEOUT_S = 3.0
# How long startup waits for a shared Chroma server before giving up.
_CHROMA_STARTUP_WAIT_S = 120.0


def _build_default_graph(settings):
    """Returns (graph, vectorstore). The vector store is kept for readiness checks."""
    from rag.graph import build_graph
    from rag.llm import get_grader_llm, get_llm
    from rag.vectorstore import (
        get_embeddings,
        load_vectorstore,
        make_chroma_client,
        make_pgvector_store,
    )

    emb = get_embeddings(settings.embedding_model)
    pgvector = settings.vector_backend == "pgvector"
    # A shared Chroma server or Postgres may still be starting (all pods start
    # together on a fresh deploy): wait for it rather than crash-looping.
    deadline = time.monotonic() + _CHROMA_STARTUP_WAIT_S
    vs: Any
    while True:
        try:
            if pgvector:
                vs = make_pgvector_store(settings, emb)
            else:
                client = make_chroma_client(settings)
                vs = load_vectorstore(
                    emb, settings.chroma_dir, settings.collection_name, client=client
                )
            break
        except Exception as exc:  # noqa: BLE001
            remote = pgvector or settings.chroma_host
            if not remote or time.monotonic() > deadline:
                raise
            logger.warning("Vector store (%s) not reachable yet (%s); retrying",
                           settings.vector_backend, exc)
            time.sleep(3)
    return build_graph(vs, get_llm(settings), settings, grader=get_grader_llm(settings)), vs


def _index_check(vs, collection_name: str) -> Callable[[], None]:
    def count() -> int:
        if hasattr(vs, "count"):  # PlatformVectorStore (pgvector)
            return vs.count()
        try:
            return vs._collection.count()
        except Exception:  # noqa: BLE001
            # The collection may have been re-created (re-seeded, or restored with
            # --replace) and so has a new id: look it up again by name. If it is
            # still missing this raises, and the replica stays not ready.
            vs._chroma_collection = vs._client.get_collection(name=collection_name)
            return vs._collection.count()

    def check() -> None:
        # Reaches the (possibly remote) Chroma server and proves the index was seeded.
        if count() <= 0:
            raise RuntimeError("vector index is empty")

    return check


def create_app(graph=None, settings=None, ready_checks=None, services=None) -> FastAPI:
    """Build the API.

    `ready_checks` maps a name to a zero-argument callable that raises when a
    dependency is unavailable; `/ready` runs them all. When the real graph is built
    on startup, a vector-index check is added automatically. `services` are the
    platform's database, tenant directory and audit log (from the environment by
    default: DATABASE_URL, TENANT_MODE).
    """
    if settings is None:
        from rag.config import get_settings

        settings = get_settings()

    auth_config_error = ""
    try:
        authenticator: Authenticator | None = Authenticator(settings.auth)
    except AuthConfigError as e:
        authenticator = None
        auth_config_error = str(e)
    limiter = build_rate_limiter(settings.rate_limit_per_minute, settings.redis_url)
    if services is None:
        services = PlatformServices.from_env(service="eval-rag-agent")
    platform: PlatformServices = services
    checks: dict[str, Callable[[], None]] = dict(ready_checks or {})
    checks.update(platform.ready_checks())
    # Checks whose failure degrades the service without breaking it: they are reported
    # but keep the replica in rotation (taking every replica out because the shared
    # rate limiter is down would turn a degraded service into an outage).
    soft_checks: set[str] = set()
    if hasattr(limiter, "ping"):

        def _redis_check() -> None:
            if not limiter.ping():
                raise RuntimeError("redis ping failed")

        checks.setdefault("redis", _redis_check)
        soft_checks.add("redis")
    max_question_chars = min(settings.max_question_chars, _SCHEMA_MAX_QUESTION_CHARS)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if authenticator is None:
            raise ConfigError(f"Unsafe auth configuration: {auth_config_error}")
        if authenticator.mode == "none":
            logger.warning("AUTH_MODE=none: the API is open to unauthenticated callers")
        elif authenticator.mode == "dev":
            logger.warning("AUTH_MODE=dev: tokens are signed with a shared dev secret")
        # Database schema first (a no-op without DATABASE_URL).
        await run_in_threadpool(platform.startup)
        # Build the real graph on startup, unless one was injected (tests).
        if getattr(app.state, "graph", None) is None:
            app.state.graph, vs = await run_in_threadpool(_build_default_graph, settings)
            checks.setdefault("vector_index", _index_check(vs, settings.collection_name))
        yield
        platform.shutdown()

    app = FastAPI(title="Evaluated RAG Agent", lifespan=lifespan)
    app.add_middleware(BodySizeLimitMiddleware, max_bytes=settings.max_request_bytes)
    # Added after the body limit so its middleware is outermost: 413s get a request
    # ID, a metric and an access-log line too.
    install_observability(app)

    if graph is not None:
        app.state.graph = graph

    bearer = HTTPBearer(auto_error=False)

    async def current_principal(
        creds: HTTPAuthorizationCredentials | None = Security(bearer),
    ) -> Principal:
        """Authenticates the caller from their bearer token."""
        if authenticator is None:
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Auth is not configured")
        token = creds.credentials if creds else None
        try:
            # JWKS fetches and tenant lookups block; keep them off the event loop.
            principal = await run_in_threadpool(authenticator.authenticate, token)
            await run_in_threadpool(platform.tenants.admit, principal)
            return principal
        except AuthError as e:
            raise HTTPException(e.status, e.detail, headers=e.headers) from None

    def require_role(role: str):
        async def dependency(principal: Principal = Depends(current_principal)) -> Principal:
            if not principal.has_role(role):
                await run_in_threadpool(
                    platform.audit.record, "access_denied", principal, target=role,
                    outcome=DENIED,
                )
                err = AuthError(403, f"Requires the {role} role")
                raise HTTPException(err.status, err.detail, headers=err.headers)
            wait = limiter.acquire(principal.id)
            if wait > 0:
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail="Rate limit exceeded",
                    headers={"Retry-After": retry_after_header(wait)},
                )
            return principal

        return dependency

    @app.get("/health")
    async def health() -> dict:
        """Liveness: the process is up and serving. Checks no dependencies."""
        return {"status": "ok"}

    @app.get("/ready")
    async def ready() -> JSONResponse:
        """Readiness: the graph is loaded and every required dependency answers in time.

        Returns 503 with the failing checks named, so a load balancer or Kubernetes
        stops routing to this replica until it recovers. A failed soft check (the shared
        rate limiter) shows as "degraded" but keeps the replica ready, since requests
        still work with per-replica limits. Error details stay in the logs.
        """
        results: dict[str, str] = {}
        if getattr(app.state, "graph", None) is None:
            results["graph"] = "not loaded"
        for name, check in checks.items():
            try:
                await asyncio.wait_for(run_in_threadpool(check), timeout=_READY_CHECK_TIMEOUT_S)
                results[name] = "ok"
            except Exception as exc:  # noqa: BLE001 - any failure means not ready
                logger.warning("Readiness check %s failed: %s", name, exc)
                results[name] = "degraded" if name in soft_checks else "failed"
        ok = all(v in ("ok", "degraded") for v in results.values())
        return JSONResponse(
            status_code=status.HTTP_200_OK if ok else status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"status": "ready" if ok else "not ready", "checks": results},
        )

    @app.post("/query", response_model=QueryResponse)
    async def query(
        req: QueryRequest, user: Principal = Depends(require_role(ROLE_USER))
    ) -> QueryResponse:
        question = req.question.strip()
        if not question:
            raise HTTPException(422, "question must not be blank")
        if len(question) > max_question_chars:
            raise HTTPException(
                422,
                f"question exceeds {max_question_chars} characters",
            )
        # The graph is synchronous (blocking LLM and vector-store calls), so run it in
        # the threadpool to keep the event loop free, and bound the total wall time.
        # On timeout the worker thread finishes in the background; per-call LLM
        # timeouts (LLM_TIMEOUT_S) bound how long that can take.
        try:
            out = await asyncio.wait_for(
                run_in_threadpool(app.state.graph.invoke, {"question": question}),
                timeout=settings.request_timeout_s,
            )
        except asyncio.TimeoutError:
            logger.warning("/query timed out after %.1fs", settings.request_timeout_s)
            raise HTTPException(
                status.HTTP_504_GATEWAY_TIMEOUT, "Timed out while generating an answer"
            ) from None
        sources = sorted({d.metadata.get("source", "") for d in out.get("documents", [])})
        await run_in_threadpool(
            platform.audit.record,
            "query",
            user,
            details={
                "question_fp": fingerprint(question),
                "confident": bool(out.get("confident", True)),
                "sources": len([s for s in sources if s]),
            },
        )
        return QueryResponse(
            answer=out["answer"],
            confident=out.get("confident", True),
            groundedness=out.get("groundedness", 0.0),
            sources=[s for s in sources if s],
        )

    @app.get("/me", response_model=MeResponse)
    async def me(principal: Principal = Depends(require_role(ROLE_USER))) -> MeResponse:
        """Who the API thinks the caller is, and their roles."""
        return MeResponse(
            id=principal.id,
            subject=principal.subject,
            issuer=principal.issuer,
            name=principal.name,
            roles=sorted(principal.roles),
            tenant_id=principal.tenant_id,
        )

    @app.post("/admin/reload-index")
    async def reload_index(admin: Principal = Depends(require_role(ROLE_ADMIN))) -> dict:
        """Reopen the vector store and rebuild the graph, e.g. after scripts/build_index.py.

        The new graph is built first and swapped in atomically, so in-flight and
        concurrent queries keep working while it loads. It reloads only the replica
        that receives the request; with a shared Chroma server (CHROMA_HOST) every
        replica already reads the live index, so this is rarely needed there.
        """
        logger.info("Index reload requested by %s", admin.id)
        graph, vs = await run_in_threadpool(_build_default_graph, settings)
        app.state.graph = graph
        checks["vector_index"] = _index_check(vs, settings.collection_name)
        await run_in_threadpool(platform.audit.record, "index_reload", admin)
        return {"status": "reloaded"}

    # Shared admin routes: GET /admin/audit, GET /admin/tenant.
    app.include_router(admin_router(require_role(ROLE_ADMIN), platform))

    return app


app = create_app()
