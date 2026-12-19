"""Request dependencies: authentication and permission enforcement.

Every protected route declares the permission it needs, e.g.::

    @router.post("/drones/{id}/commands")
    def send_command(user: User = Depends(require(Permission.DRONE_COMMAND))):

A denied request is written to the audit log before the 403 is returned, so an
Operator probing a command route leaves a trace.
"""
from __future__ import annotations

from collections.abc import Callable

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from app.core.permissions import Permission, has_permission
from app.core.security import ACCESS_TOKEN_TYPE, TokenError, decode_token
from app.db.session import get_db
from app.models.enums import AuditAction, Role
from app.models.identity import User
from app.services import audit, auth

bearer_scheme = HTTPBearer(auto_error=False, description="Short-lived access token")

_UNAUTHENTICATED = HTTPException(
    status_code=status.HTTP_401_UNAUTHORIZED,
    detail="Sign-in required.",
    headers={"WWW-Authenticate": "Bearer"},
)


class Principal:
    """The authenticated user plus the session the access token came from."""

    __slots__ = ("user", "session_id")

    def __init__(self, user: User, session_id: str) -> None:
        self.user = user
        self.session_id = session_id


def get_principal(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    db: Session = Depends(get_db),
) -> Principal:
    if credentials is None or not credentials.credentials:
        raise _UNAUTHENTICATED
    try:
        payload = decode_token(credentials.credentials, expected_type=ACCESS_TOKEN_TYPE)
    except TokenError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(exc),
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    try:
        user_id = int(payload["sub"])
    except (KeyError, TypeError, ValueError) as exc:
        raise _UNAUTHENTICATED from exc

    session_id = payload.get("sid") or ""
    user = db.get(User, user_id)
    if user is None or not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="This account is no longer active.",
        )

    # A logged-out or security-revoked session must stop working even though its
    # access token has not expired yet.
    if not auth.session_is_live(db, session_id=session_id, user_id=user.id):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="This session has ended. Please sign in again.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return Principal(user, session_id)


def get_current_user(principal: Principal = Depends(get_principal)) -> User:
    return principal.user


def require(*permissions: Permission) -> Callable[..., User]:
    """Build a dependency that admits only principals holding every permission."""

    def _dependency(
        request: Request,
        principal: Principal = Depends(get_principal),
        db: Session = Depends(get_db),
    ) -> User:
        user = principal.user
        missing = [p for p in permissions if not has_permission(user.role, p)]
        if missing:
            audit.record(
                db,
                action=AuditAction.PERMISSION_DENIED,
                summary=(
                    f"{user.email} ({user.role}) was refused "
                    f"{request.method} {request.url.path}"
                ),
                actor=user,
                success=False,
                request=request,
                detail={
                    "required": [str(p) for p in permissions],
                    "missing": [str(p) for p in missing],
                    "path": request.url.path,
                    "method": request.method,
                },
            )
            db.commit()
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=(
                    f"Your role ({user.role.value.title()}) is not permitted to do this. "
                    f"Required: {', '.join(str(p) for p in missing)}."
                ),
            )
        return user

    return _dependency


def require_role(*roles: Role) -> Callable[..., User]:
    """Role check for the few places a role, not a capability, is the rule."""

    def _dependency(
        request: Request,
        principal: Principal = Depends(get_principal),
        db: Session = Depends(get_db),
    ) -> User:
        if principal.user.role not in roles:
            audit.record(
                db,
                action=AuditAction.PERMISSION_DENIED,
                summary=(
                    f"{principal.user.email} ({principal.user.role}) was refused "
                    f"{request.method} {request.url.path}"
                ),
                actor=principal.user,
                success=False,
                request=request,
                detail={"required_roles": [str(r) for r in roles]},
            )
            db.commit()
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Your role is not permitted to do this.",
            )
        return principal.user

    return _dependency
