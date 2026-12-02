"""Tenants and the audit log in Doc-Chat (SQLite platform database)."""

import dataclasses

import pytest
from ragplatform.identity import Authenticator, mint_dev_token
from ragplatform.services import PlatformServices

import app.main as main
from app.config import settings

RBI = "The Reserve Bank of India kept the repo rate unchanged at 6.50 percent in its policy review."
CFG = dataclasses.replace(settings.auth_config, tenant_claim="org")


def h(sub, tenant, roles=()):
    return {"Authorization": f"Bearer {mint_dev_token(CFG, sub, roles, tenant=tenant)}"}


@pytest.fixture
def tenants(monkeypatch, tmp_path, client):
    """Multi-tenant auth plus a SQLite platform database for the running app."""
    built = PlatformServices.build(
        service="docchat", database_url=f"sqlite:///{tmp_path / 'platform.db'}"
    )
    built.startup()
    monkeypatch.setattr(main, "authenticator", Authenticator(CFG))
    for field in ("db", "tenants", "audit"):
        monkeypatch.setattr(main.services, field, getattr(built, field))
    yield built
    built.shutdown()


def _upload(client, headers, pdf_bytes, name):
    r = client.post(
        "/upload",
        headers=headers,
        files=[("files", (name, pdf_bytes([RBI]), "application/pdf"))],
    )
    assert r.status_code == 200, r.text


def test_actions_are_audited_in_the_callers_tenant(client, tenants, pdf_bytes):
    alice, admin = h("alice", "acme"), h("root", "acme", ["admin"])
    _upload(client, alice, pdf_bytes, "rbi.pdf")
    assert client.post("/chat", json={"question": "Repo rate?"}, headers=alice).status_code == 200
    assert client.post("/clear", headers=alice).status_code == 200
    assert client.post("/reset", headers=alice).status_code == 200
    assert client.get("/me", headers=alice).json()["tenant_id"] == "acme"

    events = client.get("/admin/audit", headers=admin).json()
    actions = [e["action"] for e in events]
    for action in ("upload", "chat", "history_clear", "documents_delete"):
        assert action in actions
    assert all(e["tenant_id"] == "acme" for e in events)
    assert "Repo rate" not in str(events)
    assert client.get("/admin/audit", headers=h("root", "other", ["admin"])).json() == []
    assert client.get("/ready").json()["checks"]["database"] == "ok"


def test_admins_only_see_and_reset_their_own_tenants_owners(client, tenants, pdf_bytes):
    _upload(client, h("alice", "acme"), pdf_bytes, "a.pdf")
    _upload(client, h("bob", "globex"), pdf_bytes, "b.pdf")
    acme_admin, globex_admin = h("root", "acme", ["admin"]), h("boss", "globex", ["admin"])

    acme_owners = client.get("/admin/owners", headers=acme_admin).json()
    assert [o["documents"] for o in acme_owners] == [["a.pdf"]]
    bob_id = client.get("/admin/owners", headers=globex_admin).json()[0]["owner_id"]

    r = client.post(f"/admin/owners/{bob_id}/reset", headers=acme_admin)
    assert r.status_code == 404
    r = client.post(f"/admin/owners/{bob_id}/reset", headers=globex_admin)
    assert r.status_code == 200
    events = client.get("/admin/audit", headers=globex_admin).json()
    assert any(e["action"] == "admin_documents_delete" and e["target"] == bob_id for e in events)


def test_denied_admin_call_is_audited_and_suspension_blocks(client, tenants):
    user = h("alice", "acme")
    assert client.get("/admin/owners", headers=user).status_code == 403
    events = tenants.audit.search("acme")
    assert events[0]["action"] == "access_denied" and events[0]["outcome"] == "denied"
    tenants.tenants.upsert("acme", status="suspended")
    main.services.tenants._cache.clear()
    assert client.get("/me", headers=user).status_code == 403


def test_documents_without_a_tenant_tag_belong_to_the_default_tenant(client, as_user, pdf_bytes):
    _upload(client, as_user("carol"), pdf_bytes, "c.pdf")
    rag = main.get_engine()
    assert [o["documents"] for o in rag.list_owners("default")] == [["c.pdf"]]
    assert rag.list_owners("acme") == []
