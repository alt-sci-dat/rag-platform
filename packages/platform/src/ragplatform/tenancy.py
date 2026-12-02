"""Tenants: the client organisations that share one deployment.

Every :class:`~ragplatform.identity.Principal` carries a ``tenant_id`` taken
from its token (``OIDC_TENANT_CLAIM``) or the single ``DEFAULT_TENANT``. This
module decides whether that tenant may use the service.

``TENANT_MODE``:

``open`` (default)
    Any tenant named by a valid token is admitted. With a database, the tenant
    is recorded the first time it is seen, so operators can list and suspend it.
``registered``
    Only tenants an operator has added (and not suspended) are admitted; others
    get 403. Needs ``DATABASE_URL``. Use it when one identity provider serves
    organisations that have not bought the product.

Operators manage tenants with ``python -m ragplatform.tenancy``::

    python -m ragplatform.tenancy add acme "Acme Corp"
    python -m ragplatform.tenancy suspend acme
    python -m ragplatform.tenancy list
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError

from ragplatform.db import Database, tenants, utcnow
from ragplatform.identity import _VALID_TENANT, AuthError, Principal

TENANT_MODES = ("open", "registered")
ACTIVE = "active"
SUSPENDED = "suspended"


class TenancyConfigError(ValueError):
    pass


@dataclass(frozen=True)
class Tenant:
    id: str
    name: str
    status: str

    @property
    def active(self) -> bool:
        return self.status == ACTIVE


class TenantDirectory:
    """Admits or refuses a principal's tenant. Lookups are cached for ``cache_s``."""

    def __init__(self, db: Database | None, mode: str = "open", *, cache_s: float = 30.0):
        if mode not in TENANT_MODES:
            raise TenancyConfigError(f"TENANT_MODE must be one of {', '.join(TENANT_MODES)}")
        if mode == "registered" and db is None:
            raise TenancyConfigError("TENANT_MODE=registered needs DATABASE_URL")
        self.db = db
        self.mode = mode
        self.cache_s = cache_s
        self._cache: dict[str, tuple[float, Tenant | None]] = {}
        self._lock = threading.Lock()

    def admit(self, principal: Principal) -> None:
        """Raise ``AuthError(403)`` unless the principal's tenant may use the service."""
        if self.db is None:
            return
        tenant = self._lookup(principal.tenant_id)
        if tenant is None:
            if self.mode == "registered":
                raise AuthError(403, "Tenant is not registered")
            tenant = self._provision(principal.tenant_id)
        if not tenant.active:
            raise AuthError(403, "Tenant is suspended")

    # -- directory operations (CLI and admin) ------------------------------------

    def get(self, tenant_id: str) -> Tenant | None:
        assert self.db is not None
        with self.db.session() as s:
            row = s.execute(select(tenants).where(tenants.c.id == tenant_id)).first()
        return Tenant(row.id, row.name, row.status) if row else None

    def list(self) -> list[Tenant]:
        assert self.db is not None
        with self.db.session() as s:
            rows = s.execute(select(tenants).order_by(tenants.c.id)).all()
        return [Tenant(r.id, r.name, r.status) for r in rows]

    def upsert(
        self, tenant_id: str, *, name: str | None = None, status: str | None = None
    ) -> Tenant:
        assert self.db is not None
        if not _VALID_TENANT.match(tenant_id):
            raise ValueError("Tenant ids are 1-64 letters, digits, '.', '_' or '-'")
        if status is not None and status not in (ACTIVE, SUSPENDED):
            raise ValueError(f"status must be {ACTIVE} or {SUSPENDED}")
        if self.get(tenant_id) is None:
            self._insert(tenant_id, name or "", status or ACTIVE)
        else:
            values = {k: v for k, v in (("name", name), ("status", status)) if v is not None}
            if values:
                with self.db.session() as s:
                    s.execute(update(tenants).where(tenants.c.id == tenant_id).values(**values))
        with self._lock:
            self._cache.pop(tenant_id, None)
        tenant = self.get(tenant_id)
        assert tenant is not None
        return tenant

    # -- internals ---------------------------------------------------------------

    def _lookup(self, tenant_id: str) -> Tenant | None:
        now = time.monotonic()
        with self._lock:
            hit = self._cache.get(tenant_id)
        if hit and now - hit[0] < self.cache_s:
            return hit[1]
        tenant = self.get(tenant_id)
        with self._lock:
            self._cache[tenant_id] = (now, tenant)
        return tenant

    def _provision(self, tenant_id: str) -> Tenant:
        try:
            self._insert(tenant_id, "", ACTIVE)
        except IntegrityError:
            pass  # another replica provisioned it first
        tenant = self.get(tenant_id)
        assert tenant is not None
        with self._lock:
            self._cache[tenant_id] = (time.monotonic(), tenant)
        return tenant

    def _insert(self, tenant_id: str, name: str, status: str) -> None:
        assert self.db is not None
        with self.db.session() as s:
            s.execute(
                tenants.insert().values(
                    id=tenant_id, name=name, status=status, created_at=utcnow()
                )
            )


def main(argv: list[str] | None = None) -> int:
    import argparse
    import os

    parser = argparse.ArgumentParser(description="Manage tenants (needs DATABASE_URL).")
    sub = parser.add_subparsers(dest="command", required=True)
    add = sub.add_parser("add", help="Register (or rename) a tenant.")
    add.add_argument("tenant_id")
    add.add_argument("name", nargs="?", default=None)
    for cmd in ("suspend", "activate"):
        sub.add_parser(cmd, help=f"{cmd.capitalize()} a tenant.").add_argument("tenant_id")
    sub.add_parser("list", help="List tenants.")
    args = parser.parse_args(argv)
    url = os.getenv("DATABASE_URL", "")
    if not url:
        parser.error("DATABASE_URL is not set")
    db = Database(url)
    db.migrate()
    directory = TenantDirectory(db, "registered")
    if args.command == "add":
        t = directory.upsert(args.tenant_id, name=args.name, status=ACTIVE)
        print(f"{t.id}\t{t.status}\t{t.name}")
    elif args.command in ("suspend", "activate"):
        status = SUSPENDED if args.command == "suspend" else ACTIVE
        t = directory.upsert(args.tenant_id, status=status)
        print(f"{t.id}\t{t.status}\t{t.name}")
    else:
        for t in directory.list():
            print(f"{t.id}\t{t.status}\t{t.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
