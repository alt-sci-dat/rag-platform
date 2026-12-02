"""API hardening: auth, roles, rate limits, body/question limits, timeouts."""

import time

import pytest
from fastapi.testclient import TestClient
from ragplatform.http import RateLimiter, retry_after_header
from ragplatform.identity import AuthConfig, Authenticator

import app.main as main
from app.config import settings
from app.main import ConfigError, app
from app.rag import RAGEngine
from tests.auth_helpers import token_headers

OTHER_SECRET = AuthConfig(mode="dev", dev_secret="a-different-secret-0123456789abcdef")


@pytest.fixture
def anon(client):
    """The shared client's app, but a second client that sends no token."""
    return TestClient(app)


# --- auth -----------------------------------------------------------------


ENDPOINTS = [
    ("post", "/chat", {"json": {"question": "hi"}}),
    ("post", "/clear", {}),
    ("post", "/reset", {}),
    ("get", "/documents", {}),
    ("get", "/me", {}),
    ("get", "/admin/owners", {}),
]


@pytest.mark.parametrize("method,path,kwargs", ENDPOINTS)
@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Authorization": "Bearer wrong"},
        {"X-API-Key": "test-api-key"},
        {"Authorization": "Basic YWxpY2U6cHc="},
    ],
)
def test_endpoints_require_bearer_token(anon, method, path, kwargs, headers):
    r = getattr(anon, method)(path, headers=headers, **kwargs)
    assert r.status_code == 401
    assert r.headers["WWW-Authenticate"].startswith("Bearer")


def test_token_signed_with_another_secret_rejected(anon):
    from ragplatform.identity import mint_dev_token

    forged = {"Authorization": f"Bearer {mint_dev_token(OTHER_SECRET, 'alice', ['admin'])}"}
    assert anon.get("/me", headers=forged).status_code == 401


@pytest.mark.parametrize("headers", [{}, {"Authorization": "Bearer wrong"}])
def test_upload_rejected_before_body_is_read(anon, headers):
    r = anon.post(
        "/upload",
        headers=headers,
        files=[("files", ("a.pdf", b"%PDF-1.4" + b"x" * 1000, "application/pdf"))],
    )
    assert r.status_code == 401
    assert r.headers["WWW-Authenticate"].startswith("Bearer")


def test_plain_health_is_open(anon):
    r = anon.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_cors_preflight_on_upload_not_blocked(anon):
    r = anon.options(
        "/upload",
        headers={"Origin": "https://example.com", "Access-Control-Request-Method": "POST"},
    )
    assert r.status_code == 200


@pytest.mark.parametrize("error", ["AUTH_MODE=oidc needs OIDC_ISSUER"])
def test_startup_refuses_with_unsafe_auth_config(monkeypatch, error):
    monkeypatch.setattr(main, "authenticator", None)
    monkeypatch.setattr(main, "auth_config_error", error)
    with pytest.raises(ConfigError, match="OIDC_ISSUER"):
        with TestClient(app):
            pass


def test_default_settings_are_unsafe_until_idp_configured(monkeypatch):
    monkeypatch.delenv("AUTH_MODE")
    from app.config import Settings

    monkeypatch.setattr(main, "settings", Settings(_env_file=None))
    auth, error = main._build_authenticator()
    assert auth is None and "OIDC_ISSUER" in error


def test_anonymous_mode(monkeypatch, client, llm_calls):
    monkeypatch.setattr(main, "authenticator", Authenticator(AuthConfig(mode="none")))
    r = TestClient(app).post("/chat", json={"question": "hi"})
    assert r.status_code == 200
    assert TestClient(app).get("/admin/owners").status_code == 403


def test_user_role_can_be_required(monkeypatch, client, llm_calls):
    gated = AuthConfig(
        mode="dev", dev_secret=settings.dev_jwt_secret, user_roles=("docchat-user",)
    )
    monkeypatch.setattr(main, "authenticator", Authenticator(gated))
    r = client.post("/chat", json={"question": "hi"}, headers=token_headers("x"))
    assert r.status_code == 403
    assert "insufficient_scope" in r.headers["WWW-Authenticate"]
    ok = token_headers("x", ["docchat-user"])
    assert client.post("/chat", json={"question": "hi"}, headers=ok).status_code == 200


# --- rate limiting --------------------------------------------------------


def test_rate_limit_429_with_retry_after(monkeypatch, client, llm_calls):
    monkeypatch.setattr(main, "limiter", RateLimiter(2))
    body = {"question": "hi"}
    assert client.post("/chat", json=body).status_code == 200
    assert client.post("/chat", json=body).status_code == 200
    r = client.post("/chat", json=body)
    assert r.status_code == 429
    assert int(r.headers["Retry-After"]) >= 1


def test_rate_limit_is_per_user(monkeypatch, client, llm_calls):
    monkeypatch.setattr(main, "limiter", RateLimiter(1))
    body = {"question": "hi"}
    assert client.post("/chat", json=body, headers=token_headers("a")).status_code == 200
    # A fresh token for the same user shares the bucket.
    assert client.post("/chat", json=body, headers=token_headers("a")).status_code == 429
    assert client.post("/chat", json=body, headers=token_headers("b")).status_code == 200


def test_invalid_token_does_not_consume_rate_limit(monkeypatch, anon, llm_calls):
    monkeypatch.setattr(main, "limiter", RateLimiter(1))
    body = {"question": "hi"}
    assert anon.post("/chat", json=body, headers={"Authorization": "Bearer x"}).status_code == 401
    assert anon.post("/chat", json=body, headers=token_headers("z")).status_code == 200


def test_rate_limiter_refills():
    t = [0.0]
    rl = RateLimiter(60, clock=lambda: t[0])
    for _ in range(60):
        assert rl.acquire("k") == 0.0
    assert rl.acquire("k") == pytest.approx(1.0)
    t[0] += 1.0
    assert rl.acquire("k") == 0.0


def test_rate_limiter_bounds_memory():
    t = [0.0]
    rl = RateLimiter(5, clock=lambda: t[0], max_tracked=10)
    for i in range(100):
        rl.acquire(f"c{i}")
        t[0] += 0.001
    assert len(rl._buckets) <= 10


def test_helpers():
    assert retry_after_header(0.1) == "1"
    assert retry_after_header(2.1) == "3"


# --- size limits ----------------------------------------------------------


def test_question_length_limit(monkeypatch, client, llm_calls):
    monkeypatch.setattr(settings, "max_question_chars", 10)
    assert client.post("/chat", json={"question": "x" * 10}).status_code == 200
    r = client.post("/chat", json={"question": "x" * 11})
    assert r.status_code == 422
    assert "10 characters" in r.json()["detail"]


def test_json_body_limit(client):
    big = {"question": "x" * 4000, "pad": "y" * 20_000}
    assert client.post("/chat", json=big).status_code == 413


def test_chunked_body_limit(client):
    def chunks():
        yield b'{"question": "'
        yield b"x" * 20_000
        yield b'"}'

    r = client.post("/chat", content=chunks(), headers={"Content-Type": "application/json"})
    assert r.status_code == 413


def test_upload_allows_larger_body_than_json(client, pdf_bytes):
    pdf = pdf_bytes(["The repo rate is 6.50 percent."])
    assert len(pdf) > 0
    r = client.post(
        "/upload",
        files=[("files", ("a.pdf", pdf + b"\n%" + b"0" * 20_000, "application/pdf"))],
    )
    assert r.status_code == 200, r.text


# --- timeouts -------------------------------------------------------------


def test_chat_timeout_returns_504(monkeypatch, client):
    monkeypatch.setattr(settings, "request_timeout_s", 0.05)

    def slow_answer(self, question, owner_id, tenant_id="default"):
        time.sleep(0.5)

    monkeypatch.setattr(RAGEngine, "answer", slow_answer)
    r = client.post("/chat", json={"question": "hi"})
    assert r.status_code == 504
