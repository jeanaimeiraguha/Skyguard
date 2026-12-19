"""Audit log read schemas. There is deliberately no write schema."""
from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel

from app.models.enums import AuditAction


class AuditEntry(BaseModel):
    id: int
    created_at: datetime
    action: AuditAction
    actor_user_id: int | None
    actor_email: str | None
    actor_role: str | None
    subject_type: str | None
    subject_id: int | None
    summary: str
    success: bool
    ip_address: str | None
    detail: dict[str, Any] | None

    model_config = {"from_attributes": True}
