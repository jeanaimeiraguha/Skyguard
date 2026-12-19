"""The single writer for the audit log.

Nothing else in the application inserts into ``audit_logs``. There is no update
or delete path at all - not in the API, not in a service. A migration installs
database triggers that reject UPDATE and DELETE on the table, so even a direct
SQL statement from inside the app fails.
"""
from __future__ import annotations

from typing import Any

from fastapi import Request
from sqlalchemy.orm import Session

from app.models.audit import AuditLog
from app.models.enums import AuditAction
from app.models.identity import User


def client_ip(request: Request | None) -> str | None:
    if request is None:
        return None
    # X-Forwarded-For is only trusted when the app sits behind our own proxy;
    # the deployment sets PROXY_HEADERS accordingly. Fall back to the socket.
    if request.client is None:
        return None
    return request.client.host


def user_agent(request: Request | None) -> str | None:
    if request is None:
        return None
    ua = request.headers.get("user-agent")
    return ua[:300] if ua else None


def record(
    db: Session,
    *,
    action: AuditAction,
    summary: str,
    actor: User | None = None,
    actor_email: str | None = None,
    subject_type: str | None = None,
    subject_id: int | None = None,
    success: bool = True,
    request: Request | None = None,
    detail: dict[str, Any] | None = None,
    flush: bool = True,
) -> AuditLog:
    """Append one entry. Caller owns the transaction (commit)."""
    entry = AuditLog(
        action=action,
        actor_user_id=actor.id if actor else None,
        actor_email=(actor.email if actor else actor_email),
        actor_role=(str(actor.role) if actor else None),
        subject_type=subject_type,
        subject_id=subject_id,
        summary=summary,
        success=success,
        ip_address=client_ip(request),
        user_agent=user_agent(request),
        detail=detail,
    )
    db.add(entry)
    if flush:
        db.flush()
    return entry
