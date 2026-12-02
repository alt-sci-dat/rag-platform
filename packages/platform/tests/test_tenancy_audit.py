"""Tenants, audit log and the database layer.

Runs on SQLite; set PLATFORM_TEST_DATABASE_URL (as CI does) to run the same
tests against Postgres too.
"""

from __future__ import annotations

import os
import uuid

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from ragplatform import audit as audit_mod
from ragplatform import identity
from ragplatform.admin import admin_router
from ragplatform.db import Database, audit_events, tenants
from ragplatform.services import PlatformServices
from ragplatform.tenancy import TenancyConfigError, TenantDirectory

_URLS = ["sqlite"] + (["postgres"] if os.getenv("PLATFORM_TEST_DATABASE_URL") else [])


@pytest.fixture(params=_URLS)
def db(request, tmp_path):
    if request.param == "sqlite":
        database = Database(f"sqlite:///{tmp_path / 'platform.db'}")
    else:
        database = Database(os.environ["PLATFORM_TEST_DATABASE_URL"])
    database.migrate()
    database.migrate()  # idempotent
    yield database
    with database.session() as s:
        s.execute(audit_events.delete())
        s.execute(tenants.delete())
    database.dispose()


def _cfg(**kw) -> identity.AuthConfig:
    return identity.AuthConfig(mode="dev", dev_secret="x" * 32, **kw)


def _principal(sub="alice", tenant="acme", roles=("admin",)) -> identity.Principal:
    cfg = _cfg(tenant_claim="org.id")
    token = identity.mint_dev_token(cfg, sub, list(roles), tenant=tenant)
    return identity.Authenticator(cfg).authenticate(token)


# --------------------------------------------------------------------- identity


def test_tenant_comes_from_the_configured_claim():
    p = _principal(tenant="acme")
    assert p.tenant_id == "acme"


def test_without_a_tenant_claim_everyone_is_in_the_default_tenant():
    cfg = _cfg(default_tenant="solo")
    p = identity.Authenticator(cfg).authenticate(identity.mint_dev_token(cfg, "bob"))
    assert p.tenant_id == "solo"
    none = identity.Authenticator(identity.AuthConfig(mode="none", default_tenant="solo"))
    assert none.authenticate(None).tenant_id == "solo"


@pytest.mark.parametrize("tenant", ["", "bad tenant!", "x" * 65])
def test_missing_or_invalid_tenant_is_refused(tenant):
    cfg = _cfg(tenant_claim="org")
    token = identity.mint_dev_token(cfg, "bob", tenant=tenant)
    with pytest.raises(identity.AuthError) as e:
        identity.Authenticator(cfg).authenticate(token)
    assert e.value.status == 403


def test_invalid_default_tenant_is_a_config_error():
    with pytest.raises(identity.AuthConfigError):
        _cfg(default_tenant="no spaces").validate()


# --------------------------------------------------------------------- tenancy


def test_open_mode_provisions_tenants_and_honours_suspension(db):
    directory = TenantDirectory(db, "open", cache_s=0)
    p = _principal(tenant="acme")
    directory.admit(p)
    assert [t.id for t in directory.list()] == ["acme"]
    directory.upsert("acme", status="suspended")
    with pytest.raises(identity.AuthError) as e:
        directory.admit(p)
    assert e.value.status == 403


def test_registered_mode_refuses_unknown_tenants(db):
    directory = TenantDirectory(db, "registered", cache_s=0)
    with pytest.raises(identity.AuthError):
        directory.admit(_principal(tenant="newco"))
    directory.upsert("newco", name="New Co")
    directory.admit(_principal(tenant="newco"))
    assert directory.get("newco").name == "New Co"


def test_without_a_database_every_tenant_is_admitted():
    TenantDirectory(None).admit(_principal(tenant="anyone"))
    with pytest.raises(TenancyConfigError):
        TenantDirectory(None, "registered")
    with pytest.raises(TenancyConfigError):
        TenantDirectory(None, "closed")


# --------------------------------------------------------------------- audit


def test_audit_events_are_stored_per_tenant_and_paged(db):
    log = audit_mod.AuditLog(db, "test-svc")
    alice, eve = _principal("alice", "acme"), _principal("eve", "other")
    for i in range(5):
        log.record("query", alice, details={"q": audit_mod.fingerprint(f"q{i}")})
    log.record("upload", eve, target="secret.pdf")
    page1 = log.search("acme", limit=3)
    assert [e["action"] for e in page1] == ["query"] * 3
    assert all(e["tenant_id"] == "acme" and e["service"] == "test-svc" for e in page1)
    page2 = log.search("acme", limit=3, before_id=page1[-1]["id"])
    assert len(page2) == 2 and page2[0]["id"] < page1[-1]["id"]
    assert log.search("other")[0]["target"] == "secret.pdf"
    assert log.search("acme", action="upload") == []


def test_audit_without_database_only_logs(caplog):
    log = audit_mod.AuditLog(None, "svc")
    with caplog.at_level("INFO", logger="ragplatform.audit"):
        log.record("query", _principal())
    rec = next(r for r in caplog.records if r.name == "ragplatform.audit")
    assert rec.audit_action == "query" and rec.audit_tenant_id == "acme"
    assert not log.searchable


def test_audit_storage_failure_never_raises(tmp_path):
    db = Database(f"sqlite:///{tmp_path / 'empty.db'}")  # not migrated: no table
    audit_mod.AuditLog(db, "svc").record("query", _principal())


def test_fingerprint_is_stable_and_short():
    assert audit_mod.fingerprint("hello") == audit_mod.fingerprint("hello")
    assert len(audit_mod.fingerprint("hello")) == 16


# --------------------------------------------------------------------- services + admin API


def _app(services: PlatformServices) -> TestClient:
    def require_admin() -> identity.Principal:
        return _principal("root", "acme", ("admin",))

    app = FastAPI()
    app.include_router(admin_router(require_admin, services))
    return TestClient(app)


def test_admin_audit_endpoint_is_scoped_to_the_admins_tenant(tmp_path):
    services = PlatformServices.build(
        service="svc", database_url=f"sqlite:///{tmp_path / uuid.uuid4().hex}.db"
    )
    services.startup()
    services.audit.record("query", _principal("alice", "acme"))
    services.audit.record("query", _principal("mallory", "other"))
    client = _app(services)
    events = client.get("/admin/audit").json()
    assert [e["tenant_id"] for e in events] == ["acme"]
    services.tenants.admit(_principal(tenant="acme"))
    assert client.get("/admin/tenant").json()["id"] == "acme"
    assert set(services.ready_checks()) == {"database"}
    services.ready_checks()["database"]()
    services.shutdown()


def test_admin_audit_without_database_is_503():
    services = PlatformServices.build(service="svc")
    client = _app(services)
    assert client.get("/admin/audit").status_code == 503
    assert client.get("/admin/tenant").json()["id"] == "acme"
    assert services.ready_checks() == {}


def test_services_from_env(monkeypatch, tmp_path):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'env.db'}")
    monkeypatch.setenv("TENANT_MODE", "registered")
    monkeypatch.setenv("DB_MIGRATE_ON_STARTUP", "false")
    services = PlatformServices.from_env(service="svc")
    assert services.tenants.mode == "registered" and not services.migrate_on_startup


