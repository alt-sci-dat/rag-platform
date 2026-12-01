import dataclasses
import time

import pytest
from fastapi.testclient import TestClient

from rag.api import ConfigError, create_app
from ragplatform.identity import AuthConfig, mint_dev_token
from rag.config import get_settings

AUTH_CFG = AuthConfig(mode="dev", dev_secret="test-secret-" + "x" * 32)


def _bearer(sub="alice", roles=(), cfg=AUTH_CFG):
    return {"Authorization": f"Bearer {mint_dev_token(cfg, sub, roles)}"}


AUTH = _bearer()
ADMIN = _bearer("root", ["admin"])


class _FakeApp:
    def invoke(self, state):
        class _Doc:
            metadata = {"source": "auth.md"}

        return {
            "answer": "Access tokens expire after 60 minutes.",
            "confident": True,
            "groundedness": 0.9,
            "documents": [_Doc()],
        }


class _SlowApp:
    def invoke(self, state):
        time.sleep(0.5)
        return _FakeApp().invoke(state)


def _settings(**overrides):
    base = dataclasses.replace(
        get_settings(),
        auth=AUTH_CFG,
        rate_limit_per_minute=0,
    )
    return dataclasses.replace(base, **overrides)


def _client(graph=None, **overrides):
    return TestClient(create_app(graph=graph or _FakeApp(), settings=_settings(**overrides)))


def test_health_needs_no_key():
    assert _client().get("/health").json() == {"status": "ok"}


def test_query_returns_answer_and_sources():
    r = _client().post("/query", json={"question": "When do tokens expire?"}, headers=AUTH)
    assert r.status_code == 200
    body = r.json()
    assert body["confident"] is True
    assert "60 minutes" in body["answer"]
    assert body["sources"] == ["auth.md"]


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Authorization": "Bearer not-a-token"},
        {"Authorization": "Basic YWxpY2U6cHc="},
        _bearer(cfg=AuthConfig(mode="dev", dev_secret="another-secret-" + "y" * 32)),
    ],
)
def test_query_rejects_missing_or_invalid_token(headers):
    r = _client().post("/query", json={"question": "hi"}, headers=headers)
    assert r.status_code == 401
    assert r.headers["WWW-Authenticate"].startswith("Bearer")


def test_anonymous_mode_allows_no_token():
    c = _client(auth=AuthConfig(mode="none"))
    assert c.post("/query", json={"question": "hi"}).status_code == 200


@pytest.mark.parametrize(
    "auth",
    [AuthConfig(), AuthConfig(mode="oidc", issuer="https://idp"), AuthConfig(mode="dev")],
)
def test_startup_fails_with_unsafe_auth_config(auth):
    app = create_app(graph=_FakeApp(), settings=_settings(auth=auth))
    with pytest.raises(ConfigError):
        with TestClient(app):
            pass


def test_me_reports_identity_and_roles():
    r = _client().get("/me", headers=ADMIN)
    assert r.status_code == 200
    body = r.json()
    assert body["subject"] == "root"
    assert body["roles"] == ["admin", "user"]
    assert body["id"].startswith("u_")


def test_user_role_can_be_required():
    gated = dataclasses.replace(AUTH_CFG, user_roles=("rag-user",))
    c = _client(auth=gated)
    r = c.post("/query", json={"question": "hi"}, headers=_bearer(cfg=gated))
    assert r.status_code == 403
    assert "insufficient_scope" in r.headers["WWW-Authenticate"]
    ok = _bearer(roles=["rag-user"], cfg=gated)
    assert c.post("/query", json={"question": "hi"}, headers=ok).status_code == 200


def test_reload_index_is_admin_only(monkeypatch):
    import rag.api as api

    class _VS:
        class _collection:  # noqa: N801 - mimics langchain-chroma's attribute
            @staticmethod
            def count():
                return 1

    # _build_default_graph returns (graph, vector store); the store feeds /ready.
    monkeypatch.setattr(api, "_build_default_graph", lambda settings: (_FakeApp(), _VS()))
    c = _client()
    assert c.post("/admin/reload-index", headers=AUTH).status_code == 403
    assert c.post("/admin/reload-index").status_code == 401
    r = c.post("/admin/reload-index", headers=ADMIN)
    assert r.status_code == 200 and r.json() == {"status": "reloaded"}
    assert c.post("/query", json={"question": "hi"}, headers=AUTH).status_code == 200


def test_rate_limit_returns_429_with_retry_after():
    c = _client(rate_limit_per_minute=2)
    for _ in range(2):
        assert c.post("/query", json={"question": "hi"}, headers=AUTH).status_code == 200
    r = c.post("/query", json={"question": "hi"}, headers=AUTH)
    assert r.status_code == 429
    assert int(r.headers["Retry-After"]) >= 1


def test_rate_limit_is_per_user():
    c = _client(rate_limit_per_minute=1)
    a, a_again, b = _bearer("a"), _bearer("a"), _bearer("b")
    assert c.post("/query", json={"question": "hi"}, headers=a).status_code == 200
    # A fresh token for the same user shares the same bucket.
    assert c.post("/query", json={"question": "hi"}, headers=a_again).status_code == 429
    assert c.post("/query", json={"question": "hi"}, headers=b).status_code == 200


def test_invalid_token_does_not_consume_rate_limit():
    c = _client(rate_limit_per_minute=1)
    bad = {"Authorization": "Bearer x"}
    assert c.post("/query", json={"question": "hi"}, headers=bad).status_code == 401
    assert c.post("/query", json={"question": "hi"}, headers=AUTH).status_code == 200


@pytest.mark.parametrize("question", ["", "   "])
def test_blank_question_rejected(question):
    r = _client().post("/query", json={"question": question}, headers=AUTH)
    assert r.status_code == 422


def test_question_length_limit():
    c = _client(max_question_chars=10)
    assert c.post("/query", json={"question": "x" * 10}, headers=AUTH).status_code == 200
    r = c.post("/query", json={"question": "x" * 11}, headers=AUTH)
    assert r.status_code == 422
    assert "10 characters" in r.json()["detail"]


def test_body_size_limit_by_content_length():
    c = _client(max_request_bytes=100)
    r = c.post("/query", json={"question": "x" * 200}, headers=AUTH)
    assert r.status_code == 413


def test_body_size_limit_for_chunked_body():
    c = _client(max_request_bytes=100)

    def chunks():
        yield b'{"question": "'
        yield b"x" * 200
        yield b'"}'

    r = c.post(
        "/query",
        content=chunks(),
        headers={**AUTH, "Content-Type": "application/json"},
    )
    assert r.status_code == 413


def test_timeout_returns_504():
    c = _client(graph=_SlowApp(), request_timeout_s=0.05)
    r = c.post("/query", json={"question": "hi"}, headers=AUTH)
    assert r.status_code == 504
