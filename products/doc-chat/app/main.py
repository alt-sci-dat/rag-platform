"""DocChat HTTP API.

Endpoints are ``async``; the blocking work (PDF parsing, embedding, ChromaDB and
the Groq call) runs in the threadpool via ``run_in_threadpool`` under a
wall-clock timeout, so it never blocks the event loop.

Every endpoint except ``/health`` needs ``Authorization: Bearer <token>`` (see
``app.auth``). Documents and conversation history belong to the authenticated
user, so one user can never read, query or delete another's documents; admins
get a separate ``/admin`` surface. Requests are rate limited per user.
"""

import asyncio
import logging
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, File, HTTPException, Path, Security, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from ragplatform.admin import admin_router
from ragplatform.audit import DENIED, fingerprint
from ragplatform.http import (
    BodySizeLimitMiddleware,
    EarlyAuthMiddleware,
    build_rate_limiter,
    retry_after_header,
)
from ragplatform.identity import ROLE_ADMIN, ROLE_USER, AuthConfigError, Authenticator, AuthError, Principal
from ragplatform.observability import METRICS, install_observability
from ragplatform.services import PlatformServices

import app.engine as engine
from app.config import settings
from app.ingest import ingest_pdf
from app.models import (
    OWNER_ID_PATTERN,
    ChatRequest,
    ChatResponse,
    DocumentsResponse,
    ErrorResponse,
    HealthResponse,
    MeResponse,
    OwnerSummary,
    StatusResponse,
    UploadResponse,
)
from app.rag import RAGEngine
from app.state import redis_client

logger = logging.getLogger(__name__)


class ConfigError(RuntimeError):
    """Raised at startup when the API would otherwise run in an unsafe configuration."""


def _build_authenticator() -> tuple[Authenticator | None, str]:
    try:
        return Authenticator(settings.auth_config), ""
    except AuthConfigError as e:
        return None, str(e)


authenticator, auth_config_error = _build_authenticator()
# Database, tenant directory and audit log (DATABASE_URL, TENANT_MODE).
services = PlatformServices.from_env(service="docchat")
limiter = build_rate_limiter(
    settings.rate_limit_per_minute,
    settings.redis_url,
    prefix="docchat:ratelimit:",
    client=redis_client(settings.redis_url) if settings.redis_url else None,
)
# How long one readiness check may take before the replica is reported not ready.
READY_CHECK_TIMEOUT_S = 3.0
# Readiness checks get their own threads. On the shared threadpool, a burst of
# uploads (each holding a thread for seconds) made the check wait for a free
# thread, time out and report a healthy replica as not ready.
_ready_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="ready")


@asynccontextmanager
async def lifespan(app: FastAPI):
    if authenticator is None:
        raise ConfigError(f"Unsafe auth configuration: {auth_config_error}")
    if authenticator.mode == "none":
        logger.warning("AUTH_MODE=none: the API is open to unauthenticated callers")
    elif authenticator.mode == "dev":
        logger.warning("AUTH_MODE=dev: tokens are signed with a shared dev secret")
    if settings.llm_provider == "fake":
        logger.warning("LLM_PROVIDER=fake: answers are synthetic. Use only for load tests.")
    await run_in_threadpool(services.startup)
    await run_in_threadpool(engine.init)
    yield
    engine.cleanup()
    services.shutdown()


app = FastAPI(title="DocChat", version="1.3.0", lifespan=lifespan)
# Middleware added later wraps earlier ones, so CORS (added below) is outermost and
# its headers also reach the 401/413 responses these produce.
app.add_middleware(
    BodySizeLimitMiddleware,
    max_bytes=settings.max_request_bytes,
    path_limits={"/upload": settings.max_upload_request_bytes},
)
app.add_middleware(EarlyAuthMiddleware, get_authenticator=lambda: authenticator, paths=["/upload"])
# Request logging/metrics/tracing wraps the guards above, so 401/413s are counted too.
install_observability(app)

_origins = settings.cors_origin_list
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    # Browsers reject credentialed requests to a wildcard origin; only allow
    # credentials when explicit origins are configured.
    allow_credentials="*" not in _origins,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

_bearer = HTTPBearer(auto_error=False)


async def current_principal(
    creds: HTTPAuthorizationCredentials | None = Security(_bearer),
) -> Principal:
    """Authenticates the caller from their bearer token."""
    if authenticator is None:
        raise HTTPException(status_code=503, detail="Auth is not configured")
    try:
        # JWKS fetches and tenant lookups block; keep them off the event loop.
        principal = await run_in_threadpool(
            authenticator.authenticate, creds.credentials if creds else None
        )
        await run_in_threadpool(services.tenants.admit, principal)
        return principal
    except AuthError as e:
        raise HTTPException(status_code=e.status, detail=e.detail, headers=e.headers) from None


def require_role(role: str):
    """Dependency: the caller must hold ``role``; also charges their rate-limit bucket."""

    async def dependency(principal: Principal = Depends(current_principal)) -> Principal:
        if not principal.has_role(role):
            await run_in_threadpool(
                services.audit.record, "access_denied", principal, target=role, outcome=DENIED
            )
            err = AuthError(403, f"Requires the {role} role")
            raise HTTPException(status_code=err.status, detail=err.detail, headers=err.headers)
        wait = limiter.acquire(principal.id)
        if wait > 0:
            raise HTTPException(
                status_code=429,
                detail="Rate limit exceeded",
                headers={"Retry-After": retry_after_header(wait)},
            )
        return principal

    return dependency


require_user = require_role(ROLE_USER)
require_admin = require_role(ROLE_ADMIN)


async def run_blocking(timeout_s: float, what: str, fn, *args):
    """Run blocking work in the threadpool, failing with 504 after ``timeout_s``.

    On timeout the thread finishes in the background; the Groq client's own
    timeout (LLM_TIMEOUT_S) bounds how long that can take.
    """
    try:
        return await asyncio.wait_for(run_in_threadpool(fn, *args), timeout=timeout_s)
    except TimeoutError:
        logger.warning("%s timed out after %.1fs", what, timeout_s)
        raise HTTPException(status_code=504, detail=f"Timed out while {what}") from None


def get_engine() -> RAGEngine:
    """Resolve the engine at request time (it is created in the lifespan hook)."""
    rag = engine.rag_engine
    if rag is None or not engine.model_ready.is_set():
        raise HTTPException(status_code=503, detail="Engine is still starting, retry shortly")
    return rag


def _documents(rag: RAGEngine, owner_id: str, tenant_id: str) -> DocumentsResponse:
    return DocumentsResponse(
        chunks_indexed=rag.get_chunk_count(owner_id, tenant_id),
        docs_ingested=rag.get_indexed_docs(owner_id, tenant_id),
    )


@app.get("/health", response_model=HealthResponse)
async def health():
    """Liveness for load balancers. Unauthenticated, so it reveals no user data."""
    return HealthResponse(
        status="ok", model_ready=engine.model_ready.is_set(), embed_model=settings.embed_model
    )


def _redis_check() -> None:
    if not redis_client(settings.redis_url).ping():
        raise RuntimeError("redis ping failed")


@app.get("/ready")
async def ready() -> JSONResponse:
    """Readiness: engine loaded and the vector store reachable, else 503.

    Redis/Valkey is a soft dependency: when it is down the replica stays ready
    (limits fall back to per-replica, history and cache degrade) and the check
    reads "degraded". Unauthenticated, for load balancers; details stay in the logs.
    """
    checks = {"vector_store": engine.check_vector_store, **services.ready_checks()}
    soft = set()
    if settings.redis_url:
        checks["redis"] = _redis_check
        soft.add("redis")
    results: dict[str, str] = {}
    if not engine.model_ready.is_set():
        results["engine"] = "starting"
    else:
        for name, check in checks.items():
            try:
                loop = asyncio.get_running_loop()
                await asyncio.wait_for(
                    loop.run_in_executor(_ready_executor, check), timeout=READY_CHECK_TIMEOUT_S
                )
                results[name] = "ok"
            except Exception as exc:  # noqa: BLE001 - any failure means not ready
                logger.warning("Readiness check %s failed: %s", name, exc)
                results[name] = "degraded" if name in soft else "failed"
    ok = all(v in ("ok", "degraded") for v in results.values())
    return JSONResponse(
        status_code=200 if ok else 503,
        content={"status": "ready" if ok else "not ready", "checks": results},
    )


@app.get("/me", response_model=MeResponse)
async def me(user: Principal = Depends(require_user)):
    """Who the API thinks the caller is, and their roles."""
    return MeResponse(
        id=user.id,
        subject=user.subject,
        issuer=user.issuer,
        name=user.name,
        roles=sorted(user.roles),
        tenant_id=user.tenant_id,
    )


@app.get("/documents", response_model=DocumentsResponse)
async def documents(user: Principal = Depends(require_user), rag: RAGEngine = Depends(get_engine)):
    """The caller's own documents and chunk count."""
    return await run_in_threadpool(_documents, rag, user.id, user.tenant_id)


@app.post("/upload", response_model=UploadResponse, responses={422: {"model": ErrorResponse}})
async def upload(
    files: list[UploadFile] = File(...),
    user: Principal = Depends(require_user),
    rag: RAGEngine = Depends(get_engine),
):
    if not 1 <= len(files) <= settings.max_files_per_upload:
        raise HTTPException(
            status_code=422, detail=f"Upload between 1 and {settings.max_files_per_upload} PDFs"
        )

    max_bytes = settings.max_upload_mb * 1024 * 1024
    staged: list[tuple[str, str]] = []
    try:
        # Validate every file before ingesting any of them.
        for file in files:
            staged.append(await _stage_pdf(file, max_bytes))
    except BaseException:
        _remove_files(staged)
        raise
    # From here _ingest_all owns the temp files and deletes them, even if this
    # request times out while it is still running.
    results = await run_blocking(
        settings.upload_timeout_s,
        "processing the upload",
        _ingest_all,
        staged,
        user.id,
        user.name or user.subject,
        user.tenant_id,
    )

    rag.invalidate_cache(user.id)
    pages = sum(r["pages"] for r in results)
    chunks = sum(r["chunks"] for r in results)
    METRICS.ingested_pages.inc(pages)
    METRICS.ingested_chunks.inc(chunks)
    logger.info("Documents ingested", extra={"files": len(results), "pages": pages, "chunks": chunks})
    await run_in_threadpool(
        services.audit.record,
        "upload",
        user,
        target=", ".join(r["filename"] for r in results),
        details={"files": len(results), "pages": pages, "chunks": chunks},
    )
    return UploadResponse(
        filename=", ".join(r["filename"] for r in results),
        pages=sum(r["pages"] for r in results),
        chunks=sum(r["chunks"] for r in results),
        time_taken=round(sum(r["time_taken"] for r in results), 2),
    )


async def _stage_pdf(file: UploadFile, max_bytes: int) -> tuple[str, str]:
    """Validate one uploaded PDF and write it to a temp file. Returns (filename, path)."""
    filename = os.path.basename(file.filename or "")
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=422, detail=f"{filename or 'file'} is not a PDF")
    contents = await file.read(max_bytes + 1)
    if len(contents) > max_bytes:
        raise HTTPException(
            status_code=422, detail=f"{filename} exceeds {settings.max_upload_mb}MB limit"
        )
    if not contents.startswith(b"%PDF"):
        raise HTTPException(status_code=422, detail=f"{filename} is not a valid PDF")

    def write() -> str:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(contents)
            return tmp.name

    return filename, await run_in_threadpool(write)


def _remove_files(staged: list[tuple[str, str]]) -> None:
    for _, tmp_path in staged:
        try:
            os.unlink(tmp_path)
        except FileNotFoundError:
            pass


def _ingest_all(
    staged: list[tuple[str, str]], owner_id: str, owner_label: str, tenant_id: str
) -> list[dict]:
    results = []
    rag = engine.rag_engine
    try:
        if rag is None or rag.store is None:
            raise HTTPException(status_code=503, detail="Engine is still starting, retry shortly")
        for filename, tmp_path in staged:
            try:
                results.append(
                    ingest_pdf(
                        tmp_path,
                        filename,
                        rag.store,
                        rag.collection,
                        rag.embedder,
                        owner_id,
                        owner_label,
                        tenant_id,
                    )
                )
            except ValueError as e:
                raise HTTPException(status_code=422, detail=str(e)) from e
            except Exception as e:
                logger.exception("Failed to ingest %s", filename)
                raise HTTPException(status_code=422, detail=f"Could not read {filename}") from e
    finally:
        _remove_files(staged)
    return results


@app.post("/chat", response_model=ChatResponse, responses={422: {"model": ErrorResponse}})
async def chat(
    req: ChatRequest,
    user: Principal = Depends(require_user),
    rag: RAGEngine = Depends(get_engine),
):
    if len(req.question.strip()) > settings.max_question_chars:
        raise HTTPException(
            status_code=422, detail=f"question exceeds {settings.max_question_chars} characters"
        )
    response = await run_blocking(
        settings.request_timeout_s, "generating an answer", rag.answer, req.question, user.id,
        user.tenant_id,
    )
    await run_in_threadpool(
        services.audit.record,
        "chat",
        user,
        details={
            "question_fp": fingerprint(req.question.strip()),
            "citations": len(getattr(response, "citations", []) or []),
        },
    )
    return response


@app.post("/clear", response_model=StatusResponse)
async def clear(user: Principal = Depends(require_user), rag: RAGEngine = Depends(get_engine)):
    """Forget the caller's conversation history (their documents stay indexed)."""
    rag.clear_history(user.id)
    await run_in_threadpool(services.audit.record, "history_clear", user)
    return StatusResponse(message="Conversation cleared")


@app.post("/reset", response_model=StatusResponse)
async def reset(user: Principal = Depends(require_user), rag: RAGEngine = Depends(get_engine)):
    """Delete the caller's documents and history. Other users are untouched."""
    removed = await run_blocking(
        settings.request_timeout_s, "deleting documents", rag.delete_owner_documents, user.id,
        user.tenant_id,
    )
    logger.info("User %s reset their documents (%d chunks)", user.id, removed)
    await run_in_threadpool(
        services.audit.record, "documents_delete", user, target=user.id,
        details={"chunks": removed},
    )
    return StatusResponse(message=f"Removed {removed} chunks")


# --- admin ----------------------------------------------------------------------

OwnerPath = Path(..., pattern=OWNER_ID_PATTERN, description="Owner id from GET /admin/owners")


@app.get("/admin/owners", response_model=list[OwnerSummary])
async def admin_owners(
    admin: Principal = Depends(require_admin), rag: RAGEngine = Depends(get_engine)
):
    """Every user in the admin's tenant with documents indexed: names and chunk counts."""
    return await run_blocking(
        settings.request_timeout_s, "listing owners", rag.list_owners, admin.tenant_id
    )


@app.post("/admin/owners/{owner_id}/reset", response_model=StatusResponse)
async def admin_reset_owner(
    owner_id: str = OwnerPath,
    admin: Principal = Depends(require_admin),
    rag: RAGEngine = Depends(get_engine),
):
    """Delete one user's documents and history (e.g. offboarding or a data request).

    Only users of the admin's own tenant: anyone else reads as not found.
    """
    owner_tenant = await run_in_threadpool(rag.owner_tenant, owner_id)
    if owner_tenant is not None and owner_tenant != admin.tenant_id:
        raise HTTPException(status_code=404, detail="No such owner in your tenant")
    removed = await run_blocking(
        settings.request_timeout_s, "deleting documents", rag.delete_owner_documents, owner_id,
        admin.tenant_id,
    )
    logger.warning("Admin %s deleted %d chunks owned by %s", admin.id, removed, owner_id)
    await run_in_threadpool(
        services.audit.record, "admin_documents_delete", admin, target=owner_id,
        details={"chunks": removed},
    )
    return StatusResponse(message=f"Removed {removed} chunks for owner {owner_id}")


# Shared admin routes: GET /admin/audit, GET /admin/tenant.
app.include_router(admin_router(require_admin, services))
