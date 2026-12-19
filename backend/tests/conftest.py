"""Shared test fixtures.

The environment is configured *before* any application module is imported,
because ``app.core.config`` builds a settings singleton at import time. Each test
session gets its own throwaway SQLite file, so tests never touch the developer's
development database.
"""
from __future__ import annotations

import os
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest

_TMP_DB = Path(tempfile.gettempdir()) / "skyguard_test.db"
for suffix in ("", "-wal", "-shm"):
    Path(str(_TMP_DB) + suffix).unlink(missing_ok=True)

os.environ["ENVIRONMENT"] = "test"
os.environ["DATABASE_URL"] = f"sqlite:///{_TMP_DB.as_posix()}"
os.environ["SECRET_KEY"] = "test-secret-key-not-used-anywhere-real-000000"
os.environ["BOOTSTRAP_DEMO_USERS"] = "false"
# Keep Argon2 cheap in tests; production values are in Settings' defaults.
os.environ["ARGON2_MEMORY_COST"] = "8192"
os.environ["ARGON2_TIME_COST"] = "1"

from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

from app.core.config import settings  # noqa: E402
from app.core.security import hash_password  # noqa: E402
from app.db.base import Base  # noqa: E402
from app.db.session import SessionLocal, engine  # noqa: E402
from app.main import app  # noqa: E402
from app.models.enums import Role  # noqa: E402
from app.models.identity import User  # noqa: E402

API = settings.api_prefix

PASSWORDS: dict[Role, str] = {
    Role.ADMIN: "AdminPass!2026xyz",
    Role.COMMANDER: "CmdrPass!2026xyz",
    Role.OPERATOR: "OperPass!2026xyz",
    Role.VIEWER: "ViewPass!2026xyz",
}


@pytest.fixture(scope="session", autouse=True)
def _schema() -> Iterator[None]:
    import app.models  # noqa: F401 - register mappers

    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    # Mirror the migration's append-only guarantee so tests exercise the real rule.
    from sqlalchemy import text

    with engine.begin() as conn:
        conn.execute(
            text(
                "CREATE TRIGGER IF NOT EXISTS audit_logs_no_update "
                "BEFORE UPDATE ON audit_logs BEGIN SELECT RAISE(ABORT, "
                "'audit_logs is append-only: UPDATE is not permitted'); END;"
            )
        )
        conn.execute(
            text(
                "CREATE TRIGGER IF NOT EXISTS audit_logs_no_delete "
                "BEFORE DELETE ON audit_logs BEGIN SELECT RAISE(ABORT, "
                "'audit_logs is append-only: DELETE is not permitted'); END;"
            )
        )
    yield
    engine.dispose()


@pytest.fixture
def db() -> Iterator[Session]:
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()


@pytest.fixture(autouse=True)
def _clean_tables(_schema: None) -> Iterator[None]:
    """Empty every table between tests, bypassing the append-only trigger.

    Dropping the trigger is a test-harness concession, not an application
    capability: the application itself has no code that can do this.
    """
    from sqlalchemy import text

    yield
    with engine.begin() as conn:
        conn.execute(text("DROP TRIGGER IF EXISTS audit_logs_no_delete"))
        for table in reversed(Base.metadata.sorted_tables):
            conn.execute(text(f"DELETE FROM {table.name}"))
        conn.execute(
            text(
                "CREATE TRIGGER IF NOT EXISTS audit_logs_no_delete "
                "BEFORE DELETE ON audit_logs BEGIN SELECT RAISE(ABORT, "
                "'audit_logs is append-only: DELETE is not permitted'); END;"
            )
        )


@pytest.fixture
def client() -> Iterator[TestClient]:
    with TestClient(app) as c:
        yield c


def make_user(
    db: Session,
    role: Role,
    *,
    email: str | None = None,
    password: str | None = None,
    is_active: bool = True,
) -> User:
    user = User(
        email=email or f"{role.value.lower()}@test.local",
        full_name=f"Test {role.value.title()}",
        password_hash=hash_password(password or PASSWORDS[role]),
        role=role,
        is_active=is_active,
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


@pytest.fixture
def users(db: Session) -> dict[Role, User]:
    return {role: make_user(db, role) for role in Role}


def login(client: TestClient, email: str, password: str) -> dict:
    response = client.post(f"{API}/auth/login", json={"email": email, "password": password})
    assert response.status_code == 200, response.text
    return response.json()


def auth_headers(client: TestClient, user: User, password: str | None = None) -> dict[str, str]:
    tokens = login(client, user.email, password or PASSWORDS[user.role])
    return {"Authorization": f"Bearer {tokens['access_token']}"}


@pytest.fixture
def as_role(client: TestClient, users: dict[Role, User]):
    """Return a callable giving auth headers for any role."""

    def _headers(role: Role) -> dict[str, str]:
        return auth_headers(client, users[role])

    return _headers
