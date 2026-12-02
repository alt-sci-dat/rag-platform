"""Tenants and the audit log, wired through the Eval RAG API (SQLite database)."""

import dataclasses

from fastapi.testclient import TestClient

from rag.api import create_app
from rag.config import get_settings
from ragplatform.identity import AuthConfig, mint_dev_token
from ragplatform.services import PlatformServices

CFG = AuthConfig(mode="dev", dev_secret="test-secret-" + "x" * 32, tenant_claim="org")


class _Graph:
    def invoke(self, state):
        return {"answer": "ok", "confident": True, "groundedness": 0.9, "documents": []}


def _headers(sub, tenant, roles=()):
    return {"Authorization": f"Bearer {mint_dev_token(CFG, sub, roles, tenant=tenant)}"}


def _client(tmp_path, mode="open"):
    services = PlatformServices.build(
        service="eval-rag-agent",
        database_url=f"sqlite:///{tmp_path / 'platform.db'}",
        tenant_mode=mode,
    )
    settings = dataclasses.replace(get_settings(), auth=CFG, rate_limit_per_minute=0)
    app = create_app(graph=_Graph(), settings=settings, services=services)
    return TestClient(app), services


def test_queries_are_audited_per_tenant(tmp_path):
    client, _ = _client(tmp_path)
    with client:
        assert client.post("/query", json={"question": "q1"}, headers=_headers("a", "acme")).status_code == 200
        assert client.post("/query", json={"question": "q2"}, headers=_headers("b", "globex")).status_code == 200
        me = client.get("/me", headers=_headers("a", "acme")).json()
        assert me["tenant_id"] == "acme"
        events = client.get("/admin/audit", headers=_headers("root", "acme", ["admin"])).json()
    queries = [e for e in events if e["action"] == "query"]
    assert len(queries) == 1 and queries[0]["actor_id"] == me["id"]
    assert "q1" not in str(queries[0]["details"])  # fingerprint only, never the text


def test_role_denial_is_audited_and_ready_checks_the_database(tmp_path):
    client, _ = _client(tmp_path)
    with client:
        assert client.get("/admin/audit", headers=_headers("u", "acme")).status_code == 403
        events = client.get("/admin/audit", headers=_headers("root", "acme", ["admin"])).json()
        assert client.get("/ready").json()["checks"]["database"] == "ok"
    assert any(e["action"] == "access_denied" and e["outcome"] == "denied" for e in events)


def test_registered_mode_and_suspension(tmp_path):
    client, services = _client(tmp_path, mode="registered")
    with client:
        h = _headers("a", "acme")
        assert client.post("/query", json={"question": "q"}, headers=h).status_code == 403
        services.tenants.upsert("acme", name="Acme")
        assert client.post("/query", json={"question": "q"}, headers=h).status_code == 200
        services.tenants.upsert("acme", status="suspended")
        services.tenants._cache.clear()
        assert client.post("/query", json={"question": "q"}, headers=h).status_code == 403


def test_token_without_tenant_is_refused(tmp_path):
    client, _ = _client(tmp_path)
    with client:
        r = client.post("/query", json={"question": "q"}, headers=_headers("a", ""))
    assert r.status_code == 403
