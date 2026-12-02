"""Smoke tests for the shared modules. Each product's suite tests them in depth."""

from __future__ import annotations

import pytest
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route
from starlette.testclient import TestClient

from ragplatform import http, identity, observability


def _dev_config(**kw) -> identity.AuthConfig:
    return identity.AuthConfig(mode="dev", dev_secret="x" * 32, **kw)


def test_dev_token_round_trip_and_roles():
    cfg = _dev_config()
    auth = identity.Authenticator(cfg)
    token = identity.mint_dev_token(cfg, "alice", ["admin"])
    p = auth.authenticate(token)
    assert p.subject == "alice"
    assert p.has_role(identity.ROLE_ADMIN) and p.has_role(identity.ROLE_USER)
    with pytest.raises(identity.AuthError) as e:
        auth.authenticate(None)
    assert e.value.status == 401


def test_principal_id_is_stable_per_issuer_and_subject():
    cfg = _dev_config()
    auth = identity.Authenticator(cfg)
    a = auth.authenticate(identity.mint_dev_token(cfg, "alice", []))
    b = auth.authenticate(identity.mint_dev_token(cfg, "alice", [], ttl_s=60))
    c = auth.authenticate(identity.mint_dev_token(cfg, "bob", []))
    assert a.id == b.id != c.id


def test_rate_limiter_blocks_after_budget():
    limiter = http.build_rate_limiter(2, None)
    assert limiter.acquire("k") == 0
    assert limiter.acquire("k") == 0
    assert limiter.acquire("k") > 0
    assert http.retry_after_header(0.2) == "1"


def _app() -> Starlette:
    async def echo(request):
        body = await request.body()
        return JSONResponse({"len": len(body)})

    app = Starlette(
        routes=[Route("/echo", echo, methods=["POST"]), Route("/big", echo, methods=["POST"])]
    )
    app.add_middleware(http.BodySizeLimitMiddleware, max_bytes=10, path_limits={"/big": 100})
    observability.install_observability(app)
    return app


def test_body_limit_per_path_and_request_id():
    client = TestClient(_app())
    ok = client.post("/echo", content=b"x" * 10, headers={"X-Request-ID": "abc-123"})
    assert ok.status_code == 200 and ok.headers["x-request-id"] == "abc-123"
    assert client.post("/echo", content=b"x" * 11).status_code == 413
    assert client.post("/big", content=b"x" * 50).status_code == 200


def test_service_name_is_set_by_product():
    observability.set_service_name("product-x")
    assert observability.SERVICE_NAME == "product-x"
