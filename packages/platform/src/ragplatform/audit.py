"""Audit log: an append-only record of who did what, in which tenant, and when.

Every event is written as one JSON log line on the ``ragplatform.audit`` logger,
and, when ``DATABASE_URL`` is set, as a row in ``audit_events`` that tenant
admins can search through ``GET /admin/audit``. Rows are only ever inserted.

Events carry ids and fingerprints, not content: a question is recorded as a
short SHA-256 fingerprint so the log can prove what was asked (by comparing
fingerprints) without storing the text.
"""

from __future__ import annotations

import hashlib
import logging
from datetime import datetime
from typing import Any

from sqlalchemy import select

from ragplatform.db import Database, audit_events, utcnow
from ragplatform.identity import Principal
from ragplatform.observability import METRICS, get_request_id

logger = logging.getLogger("ragplatform.audit")

SUCCESS = "success"
DENIED = "denied"
ERROR = "error"


def fingerprint(text: str) -> str:
    """Short, stable fingerprint of a text (e.g. a question) for the audit log."""
    return hashlib.sha256(text.encode()).hexdigest()[:16]


class AuditLog:
    def __init__(self, db: Database | None, service: str):
        self.db = db
        self.service = service

    @property
    def searchable(self) -> bool:
        return self.db is not None

    def record(
        self,
        action: str,
        principal: Principal | None,
        *,
        target: str = "",
        outcome: str = SUCCESS,
        details: dict[str, Any] | None = None,
        tenant_id: str | None = None,
    ) -> None:
        """Record one event. Never raises: a storage failure is logged and counted."""
        event = {
            "ts": utcnow(),
            "tenant_id": tenant_id or (principal.tenant_id if principal else ""),
            "actor_id": principal.id if principal else "",
            "actor_name": (principal.name if principal else "")[:200],
            "service": self.service,
            "action": action,
            "target": target[:300],
            "outcome": outcome,
            "request_id": get_request_id() or "",
            "details": details or {},
        }
        logger.info(
            "audit %s %s",
            action,
            outcome,
            extra={f"audit_{k}": (v.isoformat() if isinstance(v, datetime) else v)
                   for k, v in event.items()},
        )
        if self.db is None:
            return
        try:
            with self.db.session() as s:
                s.execute(audit_events.insert().values(**event))
        except Exception:  # noqa: BLE001 - auditing must not fail the request
            METRICS.audit_write_failures.inc()
            logger.exception("Could not store audit event %s", action)

    def search(
        self,
        tenant_id: str,
        *,
        limit: int = 100,
        action: str | None = None,
        actor_id: str | None = None,
        before_id: int | None = None,
    ) -> list[dict[str, Any]]:
        """Newest first, one tenant only. Page with ``before_id`` = the last id seen."""
        if self.db is None:
            raise RuntimeError("audit search needs DATABASE_URL")
        q = select(audit_events).where(audit_events.c.tenant_id == tenant_id)
        if action:
            q = q.where(audit_events.c.action == action)
        if actor_id:
            q = q.where(audit_events.c.actor_id == actor_id)
        if before_id is not None:
            q = q.where(audit_events.c.id < before_id)
        q = q.order_by(audit_events.c.id.desc()).limit(max(1, min(limit, 500)))
        with self.db.session() as s:
            rows = s.execute(q).mappings().all()
        return [dict(r) for r in rows]
