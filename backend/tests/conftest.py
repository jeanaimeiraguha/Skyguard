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
# A shorter heartbeat timeout exercises exactly the same watchdog code as the
# 5-second production default, without every link test having to wait 6 seconds.
# One test (marked slow) uses the real default to prove the documented timing.
os.environ["HEARTBEAT_TIMEOUT_SECONDS"] = "1.0"
os.environ["COMMAND_ACK_TIMEOUT_SECONDS"] = "2.0"
# Run simulated time 30x faster so a full route finishes inside a test.
os.environ["SIMULATOR_TIME_SCALE"] = "30.0"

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


# --------------------------------------------------------------------------
# Fleet fixtures
# --------------------------------------------------------------------------
@pytest.fixture(autouse=True)
def _close_links() -> Iterator[None]:
    """Close every drone link and clear the hub after each test.

    The link manager and the event hub are process-wide singletons, as they are
    in production. Without this a drone left connected by one test keeps
    emitting telemetry into the next one.
    """
    yield
    import asyncio

    from app.services.drone_link import manager
    from app.ws.hub import hub

    async def _shutdown() -> None:
        await manager.stop_watchdog()
        await manager.disconnect_all()

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        asyncio.run(_shutdown())
    hub.reset()


@pytest.fixture
def licensed_commander(db: Session, users: dict[Role, User]) -> User:
    """A commander holding a licence valid for another year."""
    from datetime import timedelta

    from app.db.base import utcnow

    commander = users[Role.COMMANDER]
    commander.pilot_licence_number = "RW-UAS-04417"
    commander.pilot_licence_expires_at = utcnow() + timedelta(days=365)
    db.commit()
    db.refresh(commander)
    return commander


def make_drone(
    db: Session,
    *,
    name: str = "Drone 2",
    simulated: bool = True,
    battery_percent: float | None = 95.0,
    in_maintenance: bool = False,
    heartbeat_age_seconds: float | None = 0.0,
    gps_fix: str | None = "FIX_3D",
    satellites: int = 11,
):
    """Insert a drone directly, with its live state preset.

    Presetting telemetry lets a test describe the situation it cares about
    (offline, flat battery, no GPS) without having to fly a drone into it.
    """
    from datetime import timedelta

    from app.db.base import utcnow
    from app.models.enums import AutopilotType, ConnectionKind, GpsFixType, LinkState
    from app.models.fleet import Drone

    heartbeat = (
        None if heartbeat_age_seconds is None
        else utcnow() - timedelta(seconds=heartbeat_age_seconds)
    )
    drone = Drone(
        name=name,
        autopilot_type=AutopilotType.SIMULATOR if simulated else AutopilotType.ARDUPILOT,
        connection_kind=ConnectionKind.SIMULATOR if simulated else ConnectionKind.UDP,
        connection_uri="simulator" if simulated else "udpin:0.0.0.0:14550",
        is_simulated=simulated,
        in_maintenance=in_maintenance,
        maintenance_note="Propeller replacement" if in_maintenance else None,
        link_state=LinkState.NEVER_CONNECTED if heartbeat is None else LinkState.ONLINE,
        last_heartbeat_at=heartbeat,
        battery_percent=battery_percent,
        signal_percent=92.0,
        latitude=-1.9441,
        longitude=30.0619,
        altitude_m=0.0,
        gps_fix_type=GpsFixType(gps_fix) if gps_fix else None,
        satellites=satellites,
        flight_mode="STANDBY",
        home_latitude=-1.9441,
        home_longitude=30.0619,
    )
    db.add(drone)
    db.commit()
    db.refresh(drone)
    return drone


#: A short patrol route near Kigali, about 2.5 km in total.
DEMO_ROUTE = [
    {"latitude": -1.9441, "longitude": 30.0700, "altitude_m": 40.0},
    {"latitude": -1.9380, "longitude": 30.0700, "altitude_m": 40.0},
    {"latitude": -1.9380, "longitude": 30.0619, "altitude_m": 40.0},
]


def make_mission(
    db: Session,
    *,
    drone_id: int | None,
    creator: User,
    name: str = "Flood search sector 4",
    route: list[dict] | None = None,
    state: str = "READY",
):
    from app.models.enums import MissionKind, MissionState
    from app.models.fleet import Mission

    mission = Mission(
        name=name,
        kind=MissionKind.SEARCH_GRID,
        state=MissionState(state),
        drone_id=drone_id,
        created_by_user_id=creator.id,
        route=[{**w, "seq": i, "hold_seconds": 0.0} for i, w in enumerate(route or DEMO_ROUTE)],
        cruise_speed_mps=8.0,
    )
    db.add(mission)
    db.commit()
    db.refresh(mission)
    return mission


@pytest.fixture
def as_role(client: TestClient, users: dict[Role, User]):
    """Return a callable giving auth headers for any role."""

    def _headers(role: Role) -> dict[str, str]:
        return auth_headers(client, users[role])

    return _headers
