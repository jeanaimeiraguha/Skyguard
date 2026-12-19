"""User administration schemas (Admin only)."""
from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field

from app.schemas.types import AccountEmail

from app.models.enums import Role


class UserCreate(BaseModel):
    email: AccountEmail
    full_name: str = Field(min_length=1, max_length=160)
    password: str = Field(min_length=12, max_length=256)
    role: Role


class UserUpdate(BaseModel):
    full_name: str | None = Field(default=None, min_length=1, max_length=160)
    role: Role | None = None
    is_active: bool | None = None
    password: str | None = Field(default=None, min_length=12, max_length=256)


class UserRead(BaseModel):
    id: int
    email: AccountEmail
    full_name: str
    role: Role
    is_active: bool
    last_login_at: datetime | None
    created_at: datetime

    model_config = {"from_attributes": True}
