"""Password hashing and JWT issuing/verification.

Design notes
------------
* Passwords use Argon2id (memory-hard) rather than bcrypt, per current OWASP
  password-storage guidance. Hashes carry their own parameters, so raising the
  cost later re-hashes transparently on next successful login.
* Access tokens are short-lived (15 min) and stateless.
* Refresh tokens are long-lived but are *stored server-side as a hash* and are
  rotated on every use, so a stolen refresh token can be detected and revoked.
"""
from __future__ import annotations

import hashlib
import secrets
import uuid
from datetime import datetime, timedelta, timezone

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError

from app.core.config import settings

_hasher = PasswordHasher(
    memory_cost=settings.argon2_memory_cost,
    time_cost=settings.argon2_time_cost,
    parallelism=settings.argon2_parallelism,
)

ACCESS_TOKEN_TYPE = "access"  # noqa: S105 - not a secret, a discriminator
REFRESH_TOKEN_TYPE = "refresh"  # noqa: S105


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


# --------------------------------------------------------------------------
# Passwords
# --------------------------------------------------------------------------
def hash_password(plain: str) -> str:
    return _hasher.hash(plain)


def verify_password(plain: str, hashed: str) -> bool:
    """True only for a matching password.

    ``VerificationError`` is the base of ``VerifyMismatchError`` and is also what
    argon2 raises for a hash it cannot decode, so catching it covers both "wrong
    password" and "corrupt stored hash" without letting either escape as a 500.
    """
    try:
        _hasher.verify(hashed, plain)
        return True
    except (VerificationError, InvalidHashError, ValueError):
        return False


def password_needs_rehash(hashed: str) -> bool:
    try:
        return _hasher.check_needs_rehash(hashed)
    except (InvalidHashError, ValueError):
        return True


def password_problems(password: str) -> list[str]:
    """Return a list of human-readable reasons the password is unacceptable."""
    problems: list[str] = []
    if len(password) < 12:
        problems.append("must be at least 12 characters long")
    if not any(c.islower() for c in password):
        problems.append("must contain a lowercase letter")
    if not any(c.isupper() for c in password):
        problems.append("must contain an uppercase letter")
    if not any(c.isdigit() for c in password):
        problems.append("must contain a digit")
    if password.lower() in {
        "password1234", "administrator", "dronedrone12", "letmein12345",
    }:
        problems.append("is a commonly used password")
    return problems


# --------------------------------------------------------------------------
# JWT
# --------------------------------------------------------------------------
def _encode(payload: dict) -> str:
    return jwt.encode(payload, settings.secret_key, algorithm=settings.jwt_algorithm)


def create_access_token(*, user_id: int, role: str, session_id: str) -> tuple[str, datetime]:
    expires = utcnow() + timedelta(minutes=settings.access_token_ttl_minutes)
    token = _encode(
        {
            "sub": str(user_id),
            "role": role,
            "sid": session_id,
            "type": ACCESS_TOKEN_TYPE,
            "iat": int(utcnow().timestamp()),
            "exp": int(expires.timestamp()),
            "jti": uuid.uuid4().hex,
        }
    )
    return token, expires


def create_refresh_token(*, user_id: int, session_id: str) -> tuple[str, str, datetime]:
    """Return (raw_token, sha256_of_token, expiry).

    Only the digest is persisted; the raw value exists solely in the client's
    httpOnly cookie / response body.
    """
    expires = utcnow() + timedelta(days=settings.refresh_token_ttl_days)
    raw = _encode(
        {
            "sub": str(user_id),
            "sid": session_id,
            "type": REFRESH_TOKEN_TYPE,
            "iat": int(utcnow().timestamp()),
            "exp": int(expires.timestamp()),
            "jti": uuid.uuid4().hex,
            "nonce": secrets.token_urlsafe(16),
        }
    )
    return raw, token_digest(raw), expires


def token_digest(raw: str) -> str:
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class TokenError(Exception):
    """Raised when a token is missing, malformed, expired or of the wrong type."""


def decode_token(token: str, *, expected_type: str) -> dict:
    try:
        payload = jwt.decode(
            token,
            settings.secret_key,
            algorithms=[settings.jwt_algorithm],
            options={"require": ["exp", "sub", "type"]},
        )
    except jwt.ExpiredSignatureError as exc:
        raise TokenError("token has expired") from exc
    except jwt.InvalidTokenError as exc:
        raise TokenError("token is invalid") from exc

    if payload.get("type") != expected_type:
        article = "an" if expected_type[:1].lower() in "aeiou" else "a"
        raise TokenError(
            f"expected {article} {expected_type} token, got {payload.get('type')!r}"
        )
    return payload


def new_session_id() -> str:
    return uuid.uuid4().hex
