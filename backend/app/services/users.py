"""User administration. Only an Admin reaches these through the API."""
from __future__ import annotations

from fastapi import Request
from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from app.core.security import hash_password, password_problems
from app.models.enums import AuditAction, Role
from app.models.identity import RefreshToken, User
from app.schemas.user import UserCreate, UserUpdate
from app.services import audit


class UserError(Exception):
    def __init__(self, message: str, *, status: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status = status


def _validate_password(password: str, *, email: str, full_name: str) -> None:
    problems = password_problems(password)
    lowered = password.lower()
    local_part = email.split("@", 1)[0].lower()
    if local_part and len(local_part) >= 4 and local_part in lowered:
        problems.append("must not contain the email address")
    for word in full_name.lower().split():
        if len(word) >= 4 and word in lowered:
            problems.append("must not contain the user's name")
            break
    if problems:
        raise UserError("The password " + "; ".join(dict.fromkeys(problems)) + ".")


def list_users(db: Session, *, limit: int = 50, offset: int = 0) -> tuple[list[User], int]:
    total = db.scalar(select(func.count()).select_from(User)) or 0
    rows = list(
        db.scalars(select(User).order_by(User.created_at.desc()).limit(limit).offset(offset))
    )
    return rows, total


def create_user(
    db: Session, *, payload: UserCreate, actor: User, request: Request | None = None
) -> User:
    email = payload.email.strip().lower()
    if db.scalar(select(User.id).where(User.email == email)) is not None:
        raise UserError("An account with that email address already exists.", status=409)
    _validate_password(payload.password, email=email, full_name=payload.full_name)

    user = User(
        email=email,
        full_name=payload.full_name.strip(),
        password_hash=hash_password(payload.password),
        role=payload.role,
        is_active=True,
    )
    db.add(user)
    db.flush()
    audit.record(
        db,
        action=AuditAction.USER_CREATED,
        summary=f"{actor.email} created account {user.email} with role {user.role}",
        actor=actor,
        subject_type="user",
        subject_id=user.id,
        request=request,
        detail={"email": user.email, "role": str(user.role)},
    )
    db.commit()
    return user


def update_user(
    db: Session,
    *,
    user_id: int,
    payload: UserUpdate,
    actor: User,
    request: Request | None = None,
) -> User:
    user = db.get(User, user_id)
    if user is None:
        raise UserError("No such user.", status=404)

    changes: dict[str, object] = {}

    if payload.full_name is not None and payload.full_name.strip() != user.full_name:
        changes["full_name"] = payload.full_name.strip()
        user.full_name = payload.full_name.strip()

    if payload.role is not None and payload.role != user.role:
        if user.id == actor.id:
            raise UserError("You cannot change your own role.", status=409)
        if user.role is Role.ADMIN and _admin_count(db) <= 1:
            raise UserError("The last administrator's role cannot be changed.", status=409)
        changes["role"] = str(payload.role)
        user.role = payload.role

    if payload.is_active is not None and payload.is_active != user.is_active:
        if user.id == actor.id:
            raise UserError("You cannot deactivate your own account.", status=409)
        if not payload.is_active and user.role is Role.ADMIN and _admin_count(db) <= 1:
            raise UserError("The last administrator cannot be deactivated.", status=409)
        changes["is_active"] = payload.is_active
        user.is_active = payload.is_active
        if not payload.is_active:
            # Revoking refresh tokens ends every live session for that account.
            db.execute(
                update(RefreshToken).where(RefreshToken.user_id == user.id).values(revoked=True)
            )

    if payload.password is not None:
        _validate_password(payload.password, email=user.email, full_name=user.full_name)
        user.password_hash = hash_password(payload.password)
        user.failed_login_count = 0
        user.locked_until = None
        changes["password"] = "reset"
        db.execute(
            update(RefreshToken).where(RefreshToken.user_id == user.id).values(revoked=True)
        )

    if not changes:
        return user

    action = (
        AuditAction.USER_DEACTIVATED
        if changes.get("is_active") is False
        else AuditAction.USER_UPDATED
    )
    audit.record(
        db,
        action=action,
        summary=f"{actor.email} updated account {user.email} ({', '.join(changes)})",
        actor=actor,
        subject_type="user",
        subject_id=user.id,
        request=request,
        detail=changes,
    )
    db.commit()
    return user


def change_own_password(
    db: Session,
    *,
    user: User,
    current_password: str,
    new_password: str,
    request: Request | None = None,
) -> None:
    from app.core.security import verify_password

    if not verify_password(current_password, user.password_hash):
        raise UserError("Your current password is not correct.", status=400)
    if current_password == new_password:
        raise UserError("The new password must be different from the current one.")
    _validate_password(new_password, email=user.email, full_name=user.full_name)

    user.password_hash = hash_password(new_password)
    db.execute(update(RefreshToken).where(RefreshToken.user_id == user.id).values(revoked=True))
    audit.record(
        db,
        action=AuditAction.USER_UPDATED,
        summary=f"{user.email} changed their own password; all sessions ended",
        actor=user,
        subject_type="user",
        subject_id=user.id,
        request=request,
        detail={"password": "changed"},
    )
    db.commit()


def _admin_count(db: Session) -> int:
    return (
        db.scalar(
            select(func.count())
            .select_from(User)
            .where(User.role == Role.ADMIN, User.is_active.is_(True))
        )
        or 0
    )
