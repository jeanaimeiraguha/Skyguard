"""User administration. Admin only, enforced server-side."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from sqlalchemy.orm import Session

from app.api.deps import require
from app.core.permissions import Permission, permissions_for
from app.db.session import get_db
from app.models.enums import Role
from app.models.identity import User
from app.schemas.common import Page
from app.schemas.user import UserCreate, UserRead, UserUpdate
from app.services import users as user_service

router = APIRouter(prefix="/users", tags=["users"])


@router.get("", response_model=Page[UserRead], summary="List accounts")
def list_users(
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
    _: User = Depends(require(Permission.USER_MANAGE)),
) -> Page[UserRead]:
    rows, total = user_service.list_users(db, limit=limit, offset=offset)
    return Page[UserRead](
        items=[UserRead.model_validate(r) for r in rows],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.post(
    "", response_model=UserRead, status_code=status.HTTP_201_CREATED, summary="Create an account"
)
def create_user(
    request: Request,
    payload: UserCreate,
    db: Session = Depends(get_db),
    actor: User = Depends(require(Permission.USER_MANAGE)),
) -> UserRead:
    try:
        user = user_service.create_user(db, payload=payload, actor=actor, request=request)
    except user_service.UserError as exc:
        raise HTTPException(status_code=exc.status, detail=exc.message) from exc
    return UserRead.model_validate(user)


@router.patch("/{user_id}", response_model=UserRead, summary="Update an account")
def update_user(
    user_id: int,
    payload: UserUpdate,
    request: Request,
    db: Session = Depends(get_db),
    actor: User = Depends(require(Permission.USER_MANAGE)),
) -> UserRead:
    try:
        user = user_service.update_user(
            db, user_id=user_id, payload=payload, actor=actor, request=request
        )
    except user_service.UserError as exc:
        raise HTTPException(status_code=exc.status, detail=exc.message) from exc
    return UserRead.model_validate(user)


@router.get("/roles", summary="Roles and the permissions each one carries")
def roles(_: User = Depends(require(Permission.USER_MANAGE))) -> list[dict]:
    return [
        {"role": str(role), "permissions": permissions_for(role)}
        for role in (Role.ADMIN, Role.COMMANDER, Role.OPERATOR, Role.VIEWER)
    ]
