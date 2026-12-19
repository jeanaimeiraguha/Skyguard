"""Login, refresh-token rotation and logout.

Threat model notes
------------------
* Login failures are counted per user and the account locks temporarily after
  repeated failures, on top of the per-IP rate limit on the route.
* The error returned for "no such user" and "wrong password" is identical, so
  the endpoint cannot be used to enumerate accounts.
* Refresh tokens rotate: redeeming one marks it used and issues a successor.
  Presenting an already-used token means a copy leaked, so every token in that
  session chain is revoked and the event is audited.
"""
from __future__ import annotations

import secrets
from datetime import timedelta

from fastapi import Request
from sqlalchemy import select, update
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.security import (
    ACCESS_TOKEN_TYPE,
    REFRESH_TOKEN_TYPE,
    TokenError,
    create_access_token,
    create_refresh_token,
    decode_token,
    hash_password,
    new_session_id,
    password_needs_rehash,
    token_digest,
    utcnow,
    verify_password,
)
from app.models.audit import AuditLog  # noqa: F401 - ensures mapper configuration
from app.models.enums import AuditAction
from app.models.identity import RefreshToken, User
from app.services import audit

MAX_FAILED_LOGINS = 5
LOCKOUT = timedelta(minutes=15)

# A real hash of a value nobody knows. Verifying against it when the address is
# unknown costs the same as verifying a genuine account, so response time does
# not reveal whether an account exists. It must be a *valid* hash, or argon2
# fails fast on decoding and the timing difference reappears.
_DUMMY_HASH = hash_password(secrets.token_urlsafe(32))


class AuthError(Exception):
    """Authentication failed. The message is safe to show to the client."""

    def __init__(self, message: str, *, status: int = 401) -> None:
        super().__init__(message)
        self.message = message
        self.status = status


def _issue_pair(
    db: Session, user: User, *, request: Request | None, session_id: str | None = None
) -> tuple[str, str, object]:
    sid = session_id or new_session_id()
    access, access_expires = create_access_token(
        user_id=user.id, role=str(user.role), session_id=sid
    )
    raw_refresh, digest, refresh_expires = create_refresh_token(user_id=user.id, session_id=sid)
    db.add(
        RefreshToken(
            user_id=user.id,
            session_id=sid,
            token_hash=digest,
            issued_at=utcnow(),
            expires_at=refresh_expires,
            user_agent=audit.user_agent(request),
            ip_address=audit.client_ip(request),
        )
    )
    return access, raw_refresh, access_expires


def login(
    db: Session, *, email: str, password: str, request: Request | None = None
) -> tuple[User, str, str, object]:
    normalised = email.strip().lower()
    user = db.scalar(select(User).where(User.email == normalised))

    if user is None:
        # Spend comparable time so timing does not reveal account existence.
        verify_password(password, _DUMMY_HASH)
        audit.record(
            db,
            action=AuditAction.LOGIN_FAILURE,
            summary=f"Failed login for unknown address {normalised}",
            actor_email=normalised,
            success=False,
            request=request,
        )
        db.commit()
        raise AuthError("Incorrect email or password.")

    now = utcnow()
    if user.locked_until is not None and user.locked_until > now:
        audit.record(
            db,
            action=AuditAction.LOGIN_FAILURE,
            summary=f"Login attempt on locked account {user.email}",
            actor=user,
            success=False,
            request=request,
            detail={"locked_until": user.locked_until.isoformat()},
        )
        db.commit()
        raise AuthError(
            "This account is temporarily locked after repeated failed sign-in attempts. "
            "Try again later or ask an administrator to unlock it.",
            status=423,
        )

    if not verify_password(password, user.password_hash):
        user.failed_login_count += 1
        locked = user.failed_login_count >= MAX_FAILED_LOGINS
        if locked:
            user.locked_until = now + LOCKOUT
            user.failed_login_count = 0
        audit.record(
            db,
            action=AuditAction.LOGIN_FAILURE,
            summary=f"Failed login for {user.email}",
            actor=user,
            success=False,
            request=request,
            detail={"account_locked": locked},
        )
        db.commit()
        raise AuthError("Incorrect email or password.")

    if not user.is_active:
        audit.record(
            db,
            action=AuditAction.LOGIN_FAILURE,
            summary=f"Login attempt on deactivated account {user.email}",
            actor=user,
            success=False,
            request=request,
        )
        db.commit()
        raise AuthError("This account has been deactivated.", status=403)

    # Success.
    if password_needs_rehash(user.password_hash):
        user.password_hash = hash_password(password)
    user.failed_login_count = 0
    user.locked_until = None
    user.last_login_at = now

    access, refresh, expires = _issue_pair(db, user, request=request)
    audit.record(
        db,
        action=AuditAction.LOGIN_SUCCESS,
        summary=f"{user.full_name} ({user.role}) signed in",
        actor=user,
        subject_type="user",
        subject_id=user.id,
        request=request,
    )
    db.commit()
    return user, access, refresh, expires


def refresh(
    db: Session, *, raw_token: str, request: Request | None = None
) -> tuple[User, str, str, object]:
    try:
        payload = decode_token(raw_token, expected_type=REFRESH_TOKEN_TYPE)
    except TokenError as exc:
        raise AuthError(f"Could not refresh the session: {exc}") from exc

    digest = token_digest(raw_token)
    stored = db.scalar(select(RefreshToken).where(RefreshToken.token_hash == digest))
    if stored is None:
        raise AuthError("Could not refresh the session: token is not recognised.")

    user = db.get(User, stored.user_id)
    if user is None or not user.is_active:
        raise AuthError("Could not refresh the session: the account is unavailable.", status=403)

    if stored.used or stored.revoked:
        # Replay of a spent token: assume compromise and kill the chain.
        db.execute(
            update(RefreshToken)
            .where(RefreshToken.session_id == stored.session_id)
            .values(revoked=True)
        )
        audit.record(
            db,
            action=AuditAction.TOKEN_REUSE_DETECTED,
            summary=(
                f"Replayed refresh token for {user.email}; session "
                f"{stored.session_id[:8]} revoked"
            ),
            actor=user,
            subject_type="user",
            subject_id=user.id,
            success=False,
            request=request,
            detail={"session_id": stored.session_id},
        )
        db.commit()
        raise AuthError(
            "This session was ended for security reasons. Please sign in again.", status=401
        )

    if stored.expires_at <= utcnow():
        raise AuthError("Could not refresh the session: token has expired.")

    stored.used = True
    access, new_refresh, expires = _issue_pair(
        db, user, request=request, session_id=stored.session_id
    )
    audit.record(
        db,
        action=AuditAction.TOKEN_REFRESH,
        summary=f"Session refreshed for {user.email}",
        actor=user,
        subject_type="user",
        subject_id=user.id,
        request=request,
        detail={"session_id": stored.session_id},
    )
    db.commit()
    assert payload  # decoded above; kept for clarity
    return user, access, new_refresh, expires


def logout(db: Session, *, user: User, session_id: str, request: Request | None = None) -> None:
    db.execute(
        update(RefreshToken)
        .where(RefreshToken.session_id == session_id, RefreshToken.user_id == user.id)
        .values(revoked=True)
    )
    audit.record(
        db,
        action=AuditAction.LOGOUT,
        summary=f"{user.full_name} signed out",
        actor=user,
        subject_type="user",
        subject_id=user.id,
        request=request,
        detail={"session_id": session_id},
    )
    db.commit()


def session_is_live(db: Session, *, session_id: str, user_id: int) -> bool:
    """An access token is only honoured while its session has a usable refresh token."""
    row = db.scalar(
        select(RefreshToken.id).where(
            RefreshToken.session_id == session_id,
            RefreshToken.user_id == user_id,
            RefreshToken.revoked.is_(False),
        )
    )
    return row is not None


ACCESS_TYPE = ACCESS_TOKEN_TYPE
TTL_MINUTES = settings.access_token_ttl_minutes
