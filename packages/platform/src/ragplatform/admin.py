"""Admin API routes shared by the products (FastAPI).

Mounted by each product with its own admin dependency, so authentication,
rate limiting and tenant admission stay the product's single code path::

    app.include_router(admin_router(require_admin, services))
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel

from ragplatform.identity import Principal
from ragplatform.services import PlatformServices


class AuditEventOut(BaseModel):
    id: int
    ts: datetime
    tenant_id: str
    actor_id: str
    actor_name: str
    service: str
    action: str
    target: str
    outcome: str
    request_id: str
    details: dict[str, Any]


class TenantOut(BaseModel):
    id: str
    name: str
    status: str


def admin_router(
    require_admin: Callable[..., Any], services: PlatformServices
) -> APIRouter:
    router = APIRouter(prefix="/admin", tags=["admin"])

    @router.get("/audit", response_model=list[AuditEventOut])
    def audit(
        admin: Principal = Depends(require_admin),
        limit: int = Query(100, ge=1, le=500),
        action: str | None = Query(None, max_length=64),
        actor_id: str | None = Query(None, max_length=64),
        before_id: int | None = Query(None, ge=1),
    ) -> list[dict[str, Any]]:
        """The admin's own tenant's audit events, newest first.

        Page with ``before_id`` set to the smallest ``id`` of the previous page.
        """
        if not services.audit.searchable:
            raise HTTPException(503, "Audit search needs a database (DATABASE_URL)")
        return services.audit.search(
            admin.tenant_id, limit=limit, action=action, actor_id=actor_id, before_id=before_id
        )

    @router.get("/tenant", response_model=TenantOut)
    def tenant(admin: Principal = Depends(require_admin)) -> TenantOut:
        """The admin's tenant as the platform knows it."""
        if services.db is None:
            return TenantOut(id=admin.tenant_id, name="", status="active")
        t = services.tenants.get(admin.tenant_id)
        if t is None:
            raise HTTPException(404, "Tenant is not registered")
        return TenantOut(id=t.id, name=t.name, status=t.status)

    return router
