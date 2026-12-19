"""First-run seeding: create the schema and the initial accounts.

Only ever creates what is missing. It never resets a password or re-enables a
disabled account, so running it against an existing database is safe.
"""
from __future__ import annotations

import logging

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.security import hash_password
from app.db.base import Base
from app.db.session import SessionLocal, engine
from app.models.enums import AuditAction, Role
from app.models.identity import User
from app.services import audit

log = logging.getLogger(__name__)

# Demo accounts exist so the roles can be shown on stage without an Admin having
# to create four users live. They are only created when BOOTSTRAP_DEMO_USERS is
# true, which the production compose file sets to false.
DEMO_USERS: tuple[tuple[str, str, Role, str], ...] = (
    ("commander@dronearmy.local", "Cdr. Alice Mutesi", Role.COMMANDER, "Commander!2026"),
    ("operator@dronearmy.local", "Op. Brian Habimana", Role.OPERATOR, "Operator!2026"),
    ("viewer@dronearmy.local", "Obs. Chantal Uwase", Role.VIEWER, "Viewer!2026xy"),
)


def create_schema() -> None:
    """Create any missing tables.

    Alembic owns the schema in production; this exists so tests and a fresh
    developer clone work without running migrations first.
    """
    import app.models  # noqa: F401 - registers every mapper

    Base.metadata.create_all(bind=engine)


def seed_accounts(db: Session) -> list[str]:
    created: list[str] = []

    admin_email = settings.bootstrap_admin_email.strip().lower()
    if db.scalar(select(User.id).where(User.email == admin_email)) is None:
        admin = User(
            email=admin_email,
            full_name="System Administrator",
            password_hash=hash_password(settings.bootstrap_admin_password),
            role=Role.ADMIN,
            is_active=True,
        )
        db.add(admin)
        db.flush()
        audit.record(
            db,
            action=AuditAction.USER_CREATED,
            summary=f"Bootstrap created the initial administrator {admin.email}",
            subject_type="user",
            subject_id=admin.id,
            detail={"bootstrap": True, "role": str(Role.ADMIN)},
        )
        created.append(admin_email)

    if settings.bootstrap_demo_users:
        for email, name, role, password in DEMO_USERS:
            if db.scalar(select(User.id).where(User.email == email)) is not None:
                continue
            user = User(
                email=email,
                full_name=name,
                password_hash=hash_password(password),
                role=role,
                is_active=True,
            )
            db.add(user)
            db.flush()
            audit.record(
                db,
                action=AuditAction.USER_CREATED,
                summary=f"Bootstrap created demo account {email} with role {role}",
                subject_type="user",
                subject_id=user.id,
                detail={"bootstrap": True, "demo": True, "role": str(role)},
            )
            created.append(email)

    if created:
        db.commit()
    return created


def run() -> list[str]:
    create_schema()
    with SessionLocal() as db:
        created = seed_accounts(db)
    if created:
        log.info("Bootstrap created accounts: %s", ", ".join(created))
    return created
