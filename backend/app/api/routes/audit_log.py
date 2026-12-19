"""Read-only access to the audit log.

There is no POST, PATCH, PUT or DELETE here and there never will be. The table
is append-only: only ``app.services.audit`` writes to it, and database triggers
installed by migration reject UPDATE and DELETE outright.
"""
from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter, Depends, Query
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.deps import require
from app.core.permissions import Permission
from app.db.session import get_db
from app.models.audit import AuditLog
from app.models.enums import AuditAction
from app.models.identity import User
from app.schemas.audit import AuditEntry
from app.schemas.common import Page

router = APIRouter(prefix="/audit", tags=["audit"])


@router.get("", response_model=Page[AuditEntry], summary="Search the audit log")
def read_audit_log(
    action: AuditAction | None = Query(None),
    actor_user_id: int | None = Query(None),
    subject_type: str | None = Query(None, max_length=32),
    subject_id: int | None = Query(None),
    success: bool | None = Query(None),
    since: datetime | None = Query(None),
    until: datetime | None = Query(None),
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
    _: User = Depends(require(Permission.AUDIT_READ)),
) -> Page[AuditEntry]:
    conditions = []
    if action is not None:
        conditions.append(AuditLog.action == action)
    if actor_user_id is not None:
        conditions.append(AuditLog.actor_user_id == actor_user_id)
    if subject_type is not None:
        conditions.append(AuditLog.subject_type == subject_type)
    if subject_id is not None:
        conditions.append(AuditLog.subject_id == subject_id)
    if success is not None:
        conditions.append(AuditLog.success.is_(success))
    if since is not None:
        conditions.append(AuditLog.created_at >= since)
    if until is not None:
        conditions.append(AuditLog.created_at <= until)

    total = db.scalar(select(func.count()).select_from(AuditLog).where(*conditions)) or 0
    rows = list(
        db.scalars(
            select(AuditLog)
            .where(*conditions)
            .order_by(AuditLog.id.desc())
            .limit(limit)
            .offset(offset)
        )
    )
    return Page[AuditEntry](
        items=[AuditEntry.model_validate(r) for r in rows],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/actions", summary="Every action the log can contain")
def audit_actions(_: User = Depends(require(Permission.AUDIT_READ))) -> list[str]:
    return [str(a) for a in AuditAction]
