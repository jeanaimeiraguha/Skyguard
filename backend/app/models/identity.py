"""Users and refresh-token sessions."""
from __future__ import annotations

from datetime import datetime

from sqlalchemy import Boolean, Enum, ForeignKey, Index, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, TimestampMixin, UtcDateTime
from app.models.enums import Role


class User(Base, TimestampMixin):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(primary_key=True)
    email: Mapped[str] = mapped_column(String(320), unique=True, index=True, nullable=False)
    full_name: Mapped[str] = mapped_column(String(160), nullable=False)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    role: Mapped[Role] = mapped_column(
        Enum(Role, native_enum=False, length=16, validate_strings=True), nullable=False
    )
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    last_login_at: Mapped[datetime | None] = mapped_column(UtcDateTime)
    failed_login_count: Mapped[int] = mapped_column(default=0, nullable=False)
    locked_until: Mapped[datetime | None] = mapped_column(UtcDateTime)

    # --- Pilot credentials ---
    # A mission's pre-flight check refuses to start if the commander starting it
    # holds a licence that has expired. Kept on the user rather than in a
    # separate pilots table: the pilot of record is always an app user, and a
    # second table would let the two drift apart.
    pilot_licence_number: Mapped[str | None] = mapped_column(String(64))
    pilot_licence_expires_at: Mapped[datetime | None] = mapped_column(UtcDateTime)

    @property
    def pilot_licence_is_valid(self) -> bool:
        """True only for a licence that exists and has not expired.

        A user with no licence recorded is *not* treated as licensed. Defaulting
        the other way would let an unlicensed account start a flight.
        """
        if self.pilot_licence_number is None or self.pilot_licence_expires_at is None:
            return False
        from app.db.base import utcnow

        return self.pilot_licence_expires_at > utcnow()

    refresh_tokens: Mapped[list["RefreshToken"]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"<User {self.id} {self.email} {self.role}>"


class RefreshToken(Base):
    """One row per issued refresh token.

    Tokens are rotated: using one marks it ``used`` and issues a successor.
    Presenting an already-used token means the token was stolen, so the whole
    session chain is revoked.
    """

    __tablename__ = "refresh_tokens"
    __table_args__ = (Index("ix_refresh_tokens_session", "session_id", "used"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False
    )
    session_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    token_hash: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    issued_at: Mapped[datetime] = mapped_column(UtcDateTime, nullable=False)
    expires_at: Mapped[datetime] = mapped_column(UtcDateTime, nullable=False)
    used: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    revoked: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    user_agent: Mapped[str | None] = mapped_column(String(300))
    ip_address: Mapped[str | None] = mapped_column(String(64))

    user: Mapped[User] = relationship(back_populates="refresh_tokens")
