"""The platform services a product wires in at startup: database, tenants, audit.

    services = PlatformServices.from_env(service="docchat")
    services.startup()                      # migrates the schema when DATABASE_URL is set
    services.tenants.admit(principal)       # after authentication, in the auth dependency
    services.audit.record("chat", principal, details={...})

Environment: ``DATABASE_URL`` (optional), ``TENANT_MODE`` (``open`` or
``registered``), ``DB_MIGRATE_ON_STARTUP`` (default true; set false when
migrations run as a separate deploy step: ``python -m ragplatform.db upgrade``).
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass

from ragplatform.audit import AuditLog
from ragplatform.db import Database
from ragplatform.tenancy import TenantDirectory


def _bool(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class PlatformServices:
    db: Database | None
    tenants: TenantDirectory
    audit: AuditLog
    migrate_on_startup: bool = True

    @classmethod
    def build(
        cls,
        *,
        service: str,
        database_url: str = "",
        tenant_mode: str = "open",
        migrate_on_startup: bool = True,
    ) -> PlatformServices:
        db = Database(database_url) if database_url else None
        return cls(
            db=db,
            tenants=TenantDirectory(db, tenant_mode),
            audit=AuditLog(db, service),
            migrate_on_startup=migrate_on_startup,
        )

    @classmethod
    def from_env(cls, *, service: str) -> PlatformServices:
        return cls.build(
            service=service,
            database_url=os.getenv("DATABASE_URL", "").strip(),
            tenant_mode=os.getenv("TENANT_MODE", "open").strip().lower() or "open",
            migrate_on_startup=_bool(os.getenv("DB_MIGRATE_ON_STARTUP", "true")),
        )

    def startup(self) -> None:
        if self.db is not None and self.migrate_on_startup:
            self.db.migrate()

    def shutdown(self) -> None:
        if self.db is not None:
            self.db.dispose()

    def ready_checks(self) -> dict[str, Callable[[], None]]:
        """Readiness checks for /ready: the database must answer when configured."""
        return {"database": self.db.ping} if self.db is not None else {}
