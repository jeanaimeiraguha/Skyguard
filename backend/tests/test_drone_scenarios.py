"""The twelve drone-link scenarios, numbered to match the test plan.

Every test here drives the real application through its HTTP API or the real
adapter, never a stub of either. Where a scenario needs a fault (link loss, flat
battery, no GPS) the fault is injected into the built-in simulator through the
same route an operator would use.

Timing: the heartbeat timeout is shortened to 1 second in the test environment so
the watchdog's behaviour can be asserted without a six-second wait in every test.
It is the identical code path as the 5-second production default; scenario 2b
proves the real default with a genuine wall-clock wait.
"""
from __future__ import annotations

import asyncio
import time

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.audit import AuditLog
from app.models.enums import AuditAction, CommandState, LinkState, MissionState, Role
from app.models.fleet import Drone, DroneCommand, Mission
from app.core.geo import haversine_metres
from app.models.identity import User
from tests.conftest import API, DEMO_ROUTE, make_drone, make_mission


def _connect(client: TestClient, headers: dict, drone_id: int) -> dict:
    response = client.post(f"{API}/drones/{drone_id}/connect", headers=headers)
    assert response.status_code == 200, response.text
    return response.json()


def _fault(client: TestClient, headers: dict, drone_id: int, fault: str, value=None) -> dict:
    body: dict = {"fault": fault}
    if value is not None:
        body["value"] = value
    response = client.post(f"{API}/drones/{drone_id}/faults", headers=headers, json=body)
    assert response.status_code == 200, response.text
    return response.json()


def _await_link_state(
    client: TestClient, headers: dict, drone_id: int, expected: str, timeout: float = 4.0
) -> dict:
    """Wait until the drone reaches a link state, however it is noticed.

    The background watchdog runs continuously, so it often detects a dropped
    heartbeat before a test can ask. Asserting on the resulting *state* rather
    than on which caller observed the change is both more realistic and not a
    race.
    """
    deadline = time.monotonic() + timeout
    last: dict = {}
    while time.monotonic() < deadline:
        client.post(f"{API}/drones/check-links", headers=headers)
        last = client.get(f"{API}/drones/{drone_id}/status", headers=headers).json()
        if last["link"] and last["link"]["link_state"] == expected:
            return last
        time.sleep(0.15)
    raise AssertionError(
        f"drone {drone_id} did not reach {expected} within {timeout}s; "
        f"last seen {last.get('link', {}).get('link_state')}"
    )


def _audit_actions(db: Session) -> set[AuditAction]:
    db.expire_all()
    return set(db.scalars(select(AuditLog.action)))


# ==========================================================================
# Scenario 1 - register a drone, power it on, see it become Online
# ==========================================================================
def test_s01_registering_a_drone_and_powering_it_on_brings_it_online(
    client: TestClient, db: Session, as_role
) -> None:
    admin_headers = as_role(Role.ADMIN)

    created = client.post(
        f"{API}/drones",
        headers=admin_headers,
        json={
            "name": "Drone 2",
            "autopilot_type": "SIMULATOR",
            "connection_kind": "SIMULATOR",
            "connection_uri": "simulator",
            "home_latitude": -1.9441,
            "home_longitude": 30.0619,
        },
    )
    assert created.status_code == 201, created.text
    drone = created.json()
    assert drone["is_simulated"] is True
    # A freshly registered drone has never reported in.
    assert drone["link_state"] == "NEVER_CONNECTED"

    body = _connect(client, as_role(Role.COMMANDER), drone["id"])
    assert body["is_simulated"] is True
    assert body["link_label"] == "Simulation"

    status = client.get(f"{API}/drones/{drone['id']}/status", headers=admin_headers).json()
    assert status["connected"] is True
    assert status["link"]["link_state"] == "ONLINE"
    assert status["link"]["telemetry"]["is_simulated"] is True
    assert status["link"]["seconds_since_heartbeat"] < 2.0

    actions = _audit_actions(db)
    assert AuditAction.DRONE_REGISTERED in actions
    assert AuditAction.DRONE_CONNECTED in actions


def test_s01_a_simulated_drone_is_labelled_simulation_everywhere(
    client: TestClient, db: Session, as_role
) -> None:
    drone = make_drone(db, name="Drone 2")
    headers = as_role(Role.COMMANDER)
    _connect(client, headers, drone.id)

    listed = client.get(f"{API}/drones", headers=headers).json()["items"][0]
    assert listed["is_simulated"] is True

    status = client.get(f"{API}/drones/{drone.id}/status", headers=headers).json()
    assert status["link_label"] == "Simulation"

    assignable = client.get(f"{API}/drones/assignable", headers=headers).json()[0]
    assert assignable["link_label"] == "Simulation"

    entry = db.scalar(
        select(AuditLog)
        .where(AuditLog.action == AuditAction.DRONE_CONNECTED)
        .order_by(AuditLog.id.desc())
    )
    assert "[Simulation]" in entry.summary


# ==========================================================================
# Scenario 2 - heartbeat stops: Offline with a warning, then link recovered
# ==========================================================================
def test_s02_stopping_the_heartbeat_takes_the_drone_offline_and_back(
    client: TestClient, db: Session, as_role
) -> None:
    drone = make_drone(db, name="Drone 2")
    headers = as_role(Role.COMMANDER)
    _connect(client, headers, drone.id)

    # --- link goes down ---
    _fault(client, headers, drone.id, "STOP_HEARTBEAT")
    time.sleep(1.3)  # longer than the 1 s test timeout
    status = _await_link_state(client, headers, drone.id, "OFFLINE")
    assert status["link"]["seconds_since_heartbeat"] >= 1.0

    db.expire_all()
    assert db.get(Drone, drone.id).link_state is LinkState.OFFLINE

    # The operator-facing warning carries the drone name and says the position
    # on the map is no longer current.
    from app.ws.hub import hub

    warning = hub.latest("drones")
    assert warning is not None
    assert warning["to"] == "OFFLINE"
    assert "Link lost" in warning["message"]
    assert "out of date" in warning["message"]

    # --- link comes back ---
    _fault(client, headers, drone.id, "RESUME_HEARTBEAT")
    _await_link_state(client, headers, drone.id, "ONLINE")
    recovery = hub.latest("drones")
    assert recovery["to"] == "ONLINE"
    assert "Link recovered" in recovery["message"]

    # --- both events are in the audit log ---
    actions = _audit_actions(db)
    assert AuditAction.DRONE_LINK_LOST in actions
    assert AuditAction.DRONE_LINK_RECOVERED in actions

    lost_entry = db.scalar(
        select(AuditLog).where(AuditLog.action == AuditAction.DRONE_LINK_LOST)
    )
    assert lost_entry.success is False
    assert lost_entry.detail["timeout_seconds"] == 1.0

    recovered_entry = db.scalar(
        select(AuditLog).where(AuditLog.action == AuditAction.DRONE_LINK_RECOVERED)
    )
    assert recovered_entry.success is True


@pytest.mark.slow
def test_s02b_the_real_five_second_default_declares_a_drone_offline(db: Session) -> None:
    """The production default, proven with a genuine wall-clock wait.

    Every other link test shortens the timeout for speed; this one does not, so
    the documented "no heartbeat for about 5 seconds" behaviour is verified
    rather than assumed.
    """
    from app.adapters.simulator import SimulatorAdapter
    from app.models.enums import FaultKind
    from app.services.drone_link import DroneLinkManager, LinkedDrone

    drone = make_drone(db, name="Drone SLOW")

    async def run() -> tuple[bool, bool, float]:
        manager = DroneLinkManager(heartbeat_timeout=5.0)
        adapter = SimulatorAdapter(drone_id=drone.id, name=drone.name, time_scale=1.0)
        await adapter.connect()
        manager._links[drone.id] = LinkedDrone(adapter)

        await manager.check_links()
        online = adapter.is_online(timeout_seconds=5.0)

        adapter.inject_fault(FaultKind.STOP_HEARTBEAT)
        await asyncio.sleep(5.4)
        elapsed = adapter.seconds_since_heartbeat() or 0.0
        transitions = await manager.check_links()
        offline = any(t["to"] == "OFFLINE" for t in transitions)
        await adapter.disconnect()
        return online, offline, elapsed

    was_online, went_offline, elapsed = asyncio.run(run())
    assert was_online is True
    assert went_offline is True, "a 5.4 s gap must trip the 5 s timeout"
    assert elapsed >= 5.0


# ==========================================================================
# Scenario 3 - assignment: unsuitable drones greyed out with the reason
# ==========================================================================
def test_s03_offline_low_battery_and_maintenance_drones_cannot_be_assigned(
    client: TestClient, db: Session, as_role
) -> None:
    good = make_drone(db, name="Drone 1 Ready", battery_percent=88.0)
    offline = make_drone(db, name="Drone 3 Offline", heartbeat_age_seconds=600)
    flat = make_drone(db, name="Drone 4 Flat", battery_percent=12.0)
    servicing = make_drone(db, name="Drone 5 Servicing", in_maintenance=True)
    unseen = make_drone(db, name="Drone 6 New", heartbeat_age_seconds=None)

    rows = {
        row["name"]: row
        for row in client.get(f"{API}/drones/assignable", headers=as_role(Role.COMMANDER)).json()
    }

    assert rows[good.name]["selectable"] is True
    assert rows[good.name]["availability"] == "AVAILABLE"

    assert rows[offline.name]["selectable"] is False
    assert rows[offline.name]["availability"] == "OFFLINE"
    assert rows[offline.name]["reason"].startswith("Offline, last seen ")

    assert rows[flat.name]["selectable"] is False
    assert rows[flat.name]["availability"] == "BATTERY_TOO_LOW"
    assert "12%" in rows[flat.name]["reason"]
    assert "30%" in rows[flat.name]["reason"]

    assert rows[servicing.name]["selectable"] is False
    assert rows[servicing.name]["availability"] == "IN_MAINTENANCE"
    assert "Propeller replacement" in rows[servicing.name]["reason"]

    assert rows[unseen.name]["selectable"] is False
    assert rows[unseen.name]["availability"] == "NEVER_CONNECTED"


def test_s03_a_drone_on_an_active_mission_cannot_be_picked_again(
    client: TestClient, db: Session, as_role, users: dict[Role, User]
) -> None:
    drone = make_drone(db, name="Drone 2")
    busy = make_mission(
        db, drone_id=drone.id, creator=users[Role.COMMANDER], name="Perimeter patrol"
    )
    busy.state = MissionState.ACTIVE
    db.commit()

    headers = as_role(Role.COMMANDER)
    row = next(
        r
        for r in client.get(f"{API}/drones/assignable", headers=headers).json()
        if r["name"] == drone.name
    )
    assert row["selectable"] is False
    assert row["availability"] == "ON_ANOTHER_MISSION"
    assert "Perimeter patrol" in row["reason"]

    # The server refuses the assignment too, not only the list.
    refused = client.post(
        f"{API}/missions",
        headers=headers,
        json={
            "name": "Second mission",
            "kind": "SEARCH_GRID",
            "route": DEMO_ROUTE,
            "drone_id": drone.id,
        },
    )
    assert refused.status_code == 409
    assert "Perimeter patrol" in str(refused.json()["detail"])


def test_s03_the_server_refuses_an_offline_drone_even_if_the_ui_is_bypassed(
    client: TestClient, db: Session, as_role
) -> None:
    offline = make_drone(db, name="Drone 3 Offline", heartbeat_age_seconds=600)
    response = client.post(
        f"{API}/missions",
        headers=as_role(Role.COMMANDER),
        json={
            "name": "Attempt with offline drone",
            "kind": "PATROL_ROUTE",
            "route": DEMO_ROUTE,
            "drone_id": offline.id,
        },
    )
    assert response.status_code == 409
    assert "Offline" in str(response.json()["detail"])


# ==========================================================================
# Scenario 4 - pre-flight checks block the start and name the failing check
# ==========================================================================
@pytest.mark.parametrize(
    ("situation", "expected_check"),
    [
        ("offline", "DRONE_ONLINE"),
        ("flat_battery", "BATTERY_SUFFICIENT"),
        ("no_gps", "GPS_FIX"),
        ("no_route", "ROUTE_LOADED"),
        ("maintenance", "DRONE_NOT_IN_MAINTENANCE"),
    ],
)
def test_s04_each_failing_check_blocks_the_start_and_is_named(
    client: TestClient,
    db: Session,
    as_role,
    licensed_commander: User,
    situation: str,
    expected_check: str,
) -> None:
    kwargs: dict = {"name": f"Drone {situation}"}
    if situation == "offline":
        kwargs["heartbeat_age_seconds"] = 600
    if situation == "flat_battery":
        kwargs["battery_percent"] = 9.0
    if situation == "no_gps":
        kwargs["gps_fix"] = "NO_FIX"
        kwargs["satellites"] = 0
    if situation == "maintenance":
        kwargs["in_maintenance"] = True

    drone = make_drone(db, **kwargs)
    mission = make_mission(db, drone_id=drone.id, creator=licensed_commander)
    if situation == "no_route":
        mission.route = []
        db.commit()

    headers = as_role(Role.COMMANDER)

    report = client.get(f"{API}/missions/{mission.id}/preflight", headers=headers).json()
    assert report["all_passed"] is False
    assert expected_check in report["failed_checks"], report["failed_checks"]

    start = client.post(
        f"{API}/missions/{mission.id}/start", headers=headers, json={"confirmed": True}
    )
    assert start.status_code == 409
    detail = start.json()["detail"]
    assert expected_check in detail["failed_checks"]
    assert detail["message"].startswith("Cannot start:")

    db.expire_all()
    assert db.get(Mission, mission.id).state is not MissionState.ACTIVE
    assert AuditAction.MISSION_PREFLIGHT in _audit_actions(db)


def test_s04_an_expired_pilot_licence_blocks_the_start(
    client: TestClient, db: Session, as_role, users: dict[Role, User]
) -> None:
    from datetime import timedelta

    from app.db.base import utcnow

    commander = users[Role.COMMANDER]
    commander.pilot_licence_number = "RW-UAS-00001"
    commander.pilot_licence_expires_at = utcnow() - timedelta(days=3)
    db.commit()

    drone = make_drone(db, name="Drone 2")
    mission = make_mission(db, drone_id=drone.id, creator=commander)
    headers = as_role(Role.COMMANDER)

    report = client.get(f"{API}/missions/{mission.id}/preflight", headers=headers).json()
    assert "PILOT_LICENCE_VALID" in report["failed_checks"]
    licence_check = next(c for c in report["checks"] if c["check"] == "PILOT_LICENCE_VALID")
    assert "expired" in licence_check["detail"]

    start = client.post(
        f"{API}/missions/{mission.id}/start", headers=headers, json={"confirmed": True}
    )
    assert start.status_code == 409
    assert "PILOT_LICENCE_VALID" in start.json()["detail"]["failed_checks"]


def test_s04_a_missing_licence_is_not_treated_as_a_valid_one(
    client: TestClient, db: Session, as_role, users: dict[Role, User]
) -> None:
    drone = make_drone(db, name="Drone 2")
    mission = make_mission(db, drone_id=drone.id, creator=users[Role.COMMANDER])
    report = client.get(
        f"{API}/missions/{mission.id}/preflight", headers=as_role(Role.COMMANDER)
    ).json()
    assert "PILOT_LICENCE_VALID" in report["failed_checks"]


def test_s04_all_checks_pass_for_a_healthy_drone(
    client: TestClient, db: Session, as_role, licensed_commander: User
) -> None:
    drone = make_drone(db, name="Drone 2", battery_percent=92.0)
    mission = make_mission(db, drone_id=drone.id, creator=licensed_commander)
    report = client.get(
        f"{API}/missions/{mission.id}/preflight", headers=as_role(Role.COMMANDER)
    ).json()
    assert report["all_passed"] is True, report["failed_checks"]
    assert report["blocking_reason"] is None
    assert len(report["checks"]) == 7
    assert all(c["passed"] for c in report["checks"])


# ==========================================================================
# Scenario 5 - every flight command needs confirmation
# ==========================================================================
@pytest.mark.parametrize("kind", ["START_MISSION", "PAUSE_MISSION", "RETURN_TO_LAUNCH"])
def test_s05_without_confirmation_nothing_is_sent(
    client: TestClient, db: Session, as_role, licensed_commander: User, kind: str
) -> None:
    drone = make_drone(db, name="Drone 2")
    mission = make_mission(db, drone_id=drone.id, creator=licensed_commander)
    headers = as_role(Role.COMMANDER)
    _connect(client, headers, drone.id)

    response = client.post(
        f"{API}/missions/{mission.id}/commands",
        headers=headers,
        json={"kind": kind, "confirmed": False},
    )
    assert response.status_code == 400
    detail = response.json()["detail"]
    assert detail["requires_confirmation"] is True
    assert "Drone 2" in detail["prompt"]
    assert "[Simulation]" in detail["prompt"]
    assert "was not sent" in detail["message"]

    # Nothing was transmitted, so no command row reached the drone.
    db.expire_all()
    sent = db.scalars(select(DroneCommand).where(DroneCommand.drone_id == drone.id)).all()
    assert sent == [], "an unconfirmed command must not create a sent command"

    # The attempt is still audited.
    attempt = db.scalar(
        select(AuditLog)
        .where(AuditLog.action == AuditAction.COMMAND_ISSUED)
        .order_by(AuditLog.id.desc())
    )
    assert attempt is not None
    assert attempt.success is False
    assert attempt.detail["transmitted"] is False


def test_s05_omitting_the_confirmation_field_entirely_is_refused(
    client: TestClient, db: Session, as_role, licensed_commander: User
) -> None:
    """Defaulting to 'not confirmed' is the safe direction."""
    drone = make_drone(db, name="Drone 2")
    mission = make_mission(db, drone_id=drone.id, creator=licensed_commander)
    headers = as_role(Role.COMMANDER)
    _connect(client, headers, drone.id)

    response = client.post(
        f"{API}/missions/{mission.id}/commands",
        headers=headers,
        json={"kind": "RETURN_TO_LAUNCH"},
    )
    assert response.status_code == 400
    assert response.json()["detail"]["requires_confirmation"] is True


def test_s05_after_confirmation_the_command_is_sent_and_acknowledged(
    client: TestClient, db: Session, as_role, licensed_commander: User
) -> None:
    drone = make_drone(db, name="Drone 2")
    mission = make_mission(db, drone_id=drone.id, creator=licensed_commander)
    headers = as_role(Role.COMMANDER)
    _connect(client, headers, drone.id)

    started = client.post(
        f"{API}/missions/{mission.id}/start", headers=headers, json={"confirmed": True}
    )
    assert started.status_code == 200, started.text
    body = started.json()
    assert body["started"] is True
    assert body["command"]["succeeded"] is True
    assert body["command"]["state"] == "ACKNOWLEDGED"
    assert body["command"]["latency_ms"] is not None
    assert body["command"]["is_simulated"] is True

    db.expire_all()
    assert db.get(Mission, mission.id).state is MissionState.ACTIVE

    command = db.scalar(select(DroneCommand).order_by(DroneCommand.id.desc()))
    assert command.operator_confirmed is True
    assert command.state is CommandState.ACKNOWLEDGED
    assert command.sent_at is not None and command.resolved_at is not None


# ==========================================================================
# Scenario 6 - a refused or missing acknowledgement is reported as FAILED
# ==========================================================================
def test_s06_a_refused_command_is_reported_as_failed(
    client: TestClient, db: Session, as_role, licensed_commander: User
) -> None:
    drone = make_drone(db, name="Drone 2")
    mission = make_mission(db, drone_id=drone.id, creator=licensed_commander)
    headers = as_role(Role.COMMANDER)
    _connect(client, headers, drone.id)
    client.post(f"{API}/missions/{mission.id}/start", headers=headers, json={"confirmed": True})

    _fault(client, headers, drone.id, "REFUSE_ACK")
    response = client.post(
        f"{API}/missions/{mission.id}/commands",
        headers=headers,
        json={"kind": "RETURN_TO_LAUNCH", "confirmed": True},
    )
    assert response.status_code == 200
    command = response.json()["command"]
    assert command["succeeded"] is False
    assert command["state"] == "REJECTED"
    assert "FAILED" in command["message"]

    db.expire_all()
    row = db.scalar(select(DroneCommand).where(DroneCommand.kind == "RETURN_TO_LAUNCH"))
    assert row.state is CommandState.REJECTED
    assert row.failure_reason is not None

    result = db.scalar(
        select(AuditLog)
        .where(AuditLog.action == AuditAction.COMMAND_RESULT)
        .order_by(AuditLog.id.desc())
    )
    assert result.success is False
    assert "FAILED" in result.summary


def test_s06_a_missing_acknowledgement_times_out_and_is_reported_as_failed(
    client: TestClient, db: Session, as_role, licensed_commander: User
) -> None:
    """An acknowledgement that never arrives must not be reported as success."""
    drone = make_drone(db, name="Drone 2")
    mission = make_mission(db, drone_id=drone.id, creator=licensed_commander)
    headers = as_role(Role.COMMANDER)
    _connect(client, headers, drone.id)
    client.post(f"{API}/missions/{mission.id}/start", headers=headers, json={"confirmed": True})

    # Delay the ack past the 2 s test timeout.
    _fault(client, headers, drone.id, "DELAY_ACK", value=10)
    response = client.post(
        f"{API}/missions/{mission.id}/commands",
        headers=headers,
        json={"kind": "PAUSE_MISSION", "confirmed": True},
    )
    assert response.status_code == 200
    command = response.json()["command"]
    assert command["succeeded"] is False
    assert command["state"] == "TIMED_OUT"
    assert "FAILED" in command["message"]
    assert "No acknowledgement" in command["message"]

    db.expire_all()
    # The mission stayed ACTIVE: bookkeeping follows the drone, not the request.
    assert db.get(Mission, mission.id).state is MissionState.ACTIVE


def test_s06_a_command_to_a_drone_with_no_link_fails(
    client: TestClient, db: Session, as_role, licensed_commander: User
) -> None:
    drone = make_drone(db, name="Drone 2")
    mission = make_mission(db, drone_id=drone.id, creator=licensed_commander)
    headers = as_role(Role.COMMANDER)
    # Deliberately not connected.

    response = client.post(
        f"{API}/missions/{mission.id}/commands",
        headers=headers,
        json={"kind": "RETURN_TO_LAUNCH", "confirmed": True},
    )
    assert response.status_code == 200
    command = response.json()["command"]
    assert command["succeeded"] is False
    assert command["state"] == "FAILED"
    assert "no open link" in command["message"].lower()


# ==========================================================================
# Scenario 7 - Operators and Viewers are refused by the SERVER
# ==========================================================================
@pytest.mark.parametrize("role", [Role.OPERATOR, Role.VIEWER])
def test_s07_operators_and_viewers_cannot_send_flight_commands(
    client: TestClient, db: Session, as_role, licensed_commander: User, role: Role
) -> None:
    drone = make_drone(db, name="Drone 2")
    mission = make_mission(db, drone_id=drone.id, creator=licensed_commander)
    _connect(client, as_role(Role.COMMANDER), drone.id)

    headers = as_role(role)
    for path, body in (
        (
            f"{API}/missions/{mission.id}/commands",
            {"kind": "RETURN_TO_LAUNCH", "confirmed": True},
        ),
        (f"{API}/missions/{mission.id}/start", {"confirmed": True}),
        (f"{API}/drones/{drone.id}/connect", {}),
    ):
        response = client.post(path, headers=headers, json=body)
        assert response.status_code == 403, f"{path} allowed {role}"
        assert "not permitted" in response.json()["detail"].lower()

    # Refusals are audited, so probing leaves a trace.
    denied = db.scalars(
        select(AuditLog).where(AuditLog.action == AuditAction.PERMISSION_DENIED)
    ).all()
    assert len(denied) >= 3
    assert all(entry.success is False for entry in denied)


@pytest.mark.parametrize("role", [Role.OPERATOR, Role.VIEWER])
def test_s07_they_can_still_watch(
    client: TestClient, db: Session, as_role, role: Role
) -> None:
    """Refusing to let someone act must not stop them seeing the situation."""
    drone = make_drone(db, name="Drone 2")
    _connect(client, as_role(Role.COMMANDER), drone.id)

    headers = as_role(role)
    assert client.get(f"{API}/drones", headers=headers).status_code == 200
    assert client.get(f"{API}/drones/{drone.id}/status", headers=headers).status_code == 200
    assert client.get(f"{API}/missions", headers=headers).status_code == 200


def test_s07_only_an_admin_can_register_a_drone(client: TestClient, as_role) -> None:
    body = {
        "name": "Rogue drone",
        "autopilot_type": "SIMULATOR",
        "connection_kind": "SIMULATOR",
        "connection_uri": "simulator",
    }
    for role in (Role.COMMANDER, Role.OPERATOR, Role.VIEWER):
        response = client.post(f"{API}/drones", headers=as_role(role), json=body)
        assert response.status_code == 403, f"{role} was allowed to register a drone"


# ==========================================================================
# Scenario 8 - battery drops to 15%: warning, and RTL still available
# ==========================================================================
def test_s08_low_battery_is_visible_and_return_to_launch_still_works(
    client: TestClient, db: Session, as_role, licensed_commander: User
) -> None:
    drone = make_drone(db, name="Drone 2")
    mission = make_mission(db, drone_id=drone.id, creator=licensed_commander)
    headers = as_role(Role.COMMANDER)
    _connect(client, headers, drone.id)
    client.post(f"{API}/missions/{mission.id}/start", headers=headers, json={"confirmed": True})

    _fault(client, headers, drone.id, "SET_BATTERY", value=15)
    time.sleep(0.3)

    status = client.get(f"{API}/drones/{drone.id}/status", headers=headers).json()
    assert status["link"]["telemetry"]["battery_percent"] == pytest.approx(15.0, abs=0.5)

    # Below the 30% minimum, so it would not be assignable to a new mission...
    row = next(
        r
        for r in client.get(f"{API}/drones/assignable", headers=headers).json()
        if r["id"] == drone.id
    )
    assert row["selectable"] is False
    assert row["availability"] in ("BATTERY_TOO_LOW", "ON_ANOTHER_MISSION")

    # ...but the drone already in the air can still be told to come home.
    rtl = client.post(
        f"{API}/missions/{mission.id}/commands",
        headers=headers,
        json={"kind": "RETURN_TO_LAUNCH", "confirmed": True},
    )
    assert rtl.status_code == 200
    assert rtl.json()["command"]["succeeded"] is True


# ==========================================================================
# Scenario 9 - GPS lost mid-flight
# ==========================================================================
def test_s09_losing_gps_is_reported_and_blocks_a_new_launch(
    client: TestClient, db: Session, as_role, licensed_commander: User
) -> None:
    drone = make_drone(db, name="Drone 2")
    mission = make_mission(db, drone_id=drone.id, creator=licensed_commander)
    headers = as_role(Role.COMMANDER)
    _connect(client, headers, drone.id)
    client.post(f"{API}/missions/{mission.id}/start", headers=headers, json={"confirmed": True})

    _fault(client, headers, drone.id, "LOSE_GPS")
    time.sleep(0.3)

    status = client.get(f"{API}/drones/{drone.id}/status", headers=headers).json()
    telemetry = status["link"]["telemetry"]
    assert telemetry["gps_fix_type"] == "NO_FIX"
    assert telemetry["satellites"] == 0

    # A second mission cannot be launched without a fix.
    second = make_mission(db, drone_id=drone.id, creator=licensed_commander, name="Second sortie")
    report = client.get(f"{API}/missions/{second.id}/preflight", headers=headers).json()
    assert "GPS_FIX" in report["failed_checks"]

    _fault(client, headers, drone.id, "RESTORE_GPS")
    time.sleep(0.3)
    restored = client.get(f"{API}/drones/{drone.id}/status", headers=headers).json()
    assert restored["link"]["telemetry"]["gps_fix_type"] == "FIX_3D"


# ==========================================================================
# Scenario 10 - link lost mid-flight: last known position marked out of date
# ==========================================================================
def test_s10_link_lost_mid_flight_keeps_the_last_position_and_marks_it_stale(
    client: TestClient, db: Session, as_role, licensed_commander: User
) -> None:
    drone = make_drone(db, name="Drone 2")
    mission = make_mission(db, drone_id=drone.id, creator=licensed_commander)
    headers = as_role(Role.COMMANDER)
    _connect(client, headers, drone.id)
    client.post(f"{API}/missions/{mission.id}/start", headers=headers, json={"confirmed": True})
    time.sleep(0.5)

    before = client.get(f"{API}/drones/{drone.id}/status", headers=headers).json()
    flying_position = (
        before["link"]["telemetry"]["latitude"],
        before["link"]["telemetry"]["longitude"],
    )
    assert before["link"]["telemetry"]["is_stale"] is False

    _fault(client, headers, drone.id, "STOP_HEARTBEAT")
    time.sleep(1.3)
    after = _await_link_state(client, headers, drone.id, "OFFLINE")

    from app.ws.hub import hub as _hub

    warning = _hub.latest("drones")
    assert warning["to"] == "OFFLINE"
    assert "last known position" in warning["message"]
    assert "out of date" in warning["message"]

    # The last known position is still reported - not wiped, not zeroed - and it
    # is where the drone was when the link died, close to where it was flying.
    frozen = (
        after["link"]["telemetry"]["latitude"],
        after["link"]["telemetry"]["longitude"],
    )
    assert frozen[0] != 0.0 and frozen[1] != 0.0
    assert haversine_metres(*flying_position, *frozen) < 200, (
        "the retained position must be the drone's last real one, not an arbitrary value"
    )

    # Crucially it does not keep advancing while the link is down: with no
    # heartbeat there is no new information, so the map must not animate.
    time.sleep(0.8)
    still = client.get(f"{API}/drones/{drone.id}/status", headers=headers).json()
    assert (
        still["link"]["telemetry"]["latitude"],
        still["link"]["telemetry"]["longitude"],
    ) == frozen, "a drone with no link must not appear to move"

    from app.ws.hub import hub

    cached = hub.latest("telemetry")
    assert cached is not None
    assert cached["is_stale"] is True, "the broadcast position must be marked out of date"
    assert cached["link_state"] == "OFFLINE"

    assert AuditAction.DRONE_LINK_LOST in _audit_actions(db)


# ==========================================================================
# Scenario 11 - mission completes: flight log saved, totals updated
# ==========================================================================
def test_s11_completing_a_mission_writes_the_flight_log_and_updates_totals(
    client: TestClient, db: Session, as_role, licensed_commander: User
) -> None:
    drone = make_drone(db, name="Drone 2", battery_percent=96.0)
    before_seconds = drone.total_flight_seconds
    before_flights = drone.total_flights

    mission = make_mission(db, drone_id=drone.id, creator=licensed_commander)
    headers = as_role(Role.COMMANDER)
    _connect(client, headers, drone.id)
    client.post(f"{API}/missions/{mission.id}/start", headers=headers, json={"confirmed": True})

    time.sleep(1.2)  # let it fly and record telemetry

    stopped = client.post(
        f"{API}/missions/{mission.id}/stop", headers=headers, json={"confirmed": True}
    )
    assert stopped.status_code == 200, stopped.text
    log = stopped.json()["flight_log"]
    assert log is not None
    assert log["drone_name"] == "Drone 2"
    assert log["pilot_name"] == licensed_commander.full_name
    assert log["duration_seconds"] >= 1
    assert log["distance_meters"] > 0, "a flying drone must have covered some ground"
    assert log["max_altitude_m"] > 0
    assert log["outcome"] == "COMPLETED"
    assert log["is_simulated"] is True

    db.expire_all()
    refreshed = db.get(Drone, drone.id)
    assert refreshed.total_flights == before_flights + 1
    assert refreshed.total_flight_seconds > before_seconds

    assert db.get(Mission, mission.id).state is MissionState.COMPLETED
    assert AuditAction.MISSION_COMPLETED in _audit_actions(db)

    fetched = client.get(f"{API}/missions/{mission.id}/flight-log", headers=headers)
    assert fetched.status_code == 200
    assert fetched.json()["id"] == log["id"]


def test_s11_stopping_a_mission_also_requires_confirmation(
    client: TestClient, db: Session, as_role, licensed_commander: User
) -> None:
    drone = make_drone(db, name="Drone 2")
    mission = make_mission(db, drone_id=drone.id, creator=licensed_commander)
    headers = as_role(Role.COMMANDER)
    _connect(client, headers, drone.id)
    client.post(f"{API}/missions/{mission.id}/start", headers=headers, json={"confirmed": True})

    response = client.post(
        f"{API}/missions/{mission.id}/stop", headers=headers, json={"confirmed": False}
    )
    assert response.status_code == 400
    assert response.json()["detail"]["requires_confirmation"] is True
    db.expire_all()
    assert db.get(Mission, mission.id).state is MissionState.ACTIVE


def test_s11_telemetry_is_recorded_while_a_mission_is_active(
    client: TestClient, db: Session, as_role, licensed_commander: User
) -> None:
    from app.models.fleet import TelemetrySample

    drone = make_drone(db, name="Drone 2")
    mission = make_mission(db, drone_id=drone.id, creator=licensed_commander)
    headers = as_role(Role.COMMANDER)
    _connect(client, headers, drone.id)
    client.post(f"{API}/missions/{mission.id}/start", headers=headers, json={"confirmed": True})
    time.sleep(1.2)

    db.expire_all()
    samples = db.scalars(
        select(TelemetrySample).where(TelemetrySample.mission_id == mission.id)
    ).all()
    assert len(samples) >= 2, "a running mission must be recorded for replay"
    assert all(s.is_simulated for s in samples)
    assert all(not s.is_stale for s in samples)


# ==========================================================================
# Scenario 12 - two operators see the same live state
# ==========================================================================
def test_s12_two_dashboards_receive_the_same_live_messages(
    client: TestClient, db: Session, as_role, users: dict[Role, User]
) -> None:
    drone = make_drone(db, name="Drone 2")
    _connect(client, as_role(Role.COMMANDER), drone.id)

    operator_token = client.post(
        f"{API}/auth/login",
        json={"email": users[Role.OPERATOR].email, "password": "OperPass!2026xyz"},
    ).json()["access_token"]
    viewer_token = client.post(
        f"{API}/auth/login",
        json={"email": users[Role.VIEWER].email, "password": "ViewPass!2026xyz"},
    ).json()["access_token"]

    received: dict[str, list[dict]] = {"operator": [], "viewer": []}
    with client.websocket_connect(f"/ws/live?token={operator_token}&topics=telemetry") as ws_a:
        with client.websocket_connect(f"/ws/live?token={viewer_token}&topics=telemetry") as ws_b:
            hello_a = ws_a.receive_json()
            hello_b = ws_b.receive_json()
            assert hello_a["event"] == "connected"
            assert hello_a["user"]["role"] == "OPERATOR"
            assert hello_b["user"]["role"] == "VIEWER"

            for _ in range(3):
                received["operator"].append(ws_a.receive_json())
                received["viewer"].append(ws_b.receive_json())

    def positions(items: list[dict]) -> list[tuple]:
        return [
            (m.get("latitude"), m.get("longitude"), m.get("battery_percent"))
            for m in items
            if m.get("topic") == "telemetry"
        ]

    assert positions(received["operator"]), "no telemetry reached the operator"
    assert positions(received["operator"]) == positions(received["viewer"])
    assert all(
        m["is_simulated"] is True
        for m in received["operator"]
        if m.get("topic") == "telemetry"
    )


def test_s12_the_live_feed_refuses_an_invalid_token(client: TestClient) -> None:
    from starlette.websockets import WebSocketDisconnect

    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws/live?token=not-a-real-token") as ws:
            ws.receive_json()


def test_s12_the_live_feed_refuses_a_logged_out_session(
    client: TestClient, db: Session, users: dict[Role, User]
) -> None:
    from starlette.websockets import WebSocketDisconnect

    tokens = client.post(
        f"{API}/auth/login",
        json={"email": users[Role.VIEWER].email, "password": "ViewPass!2026xyz"},
    ).json()
    headers = {"Authorization": f"Bearer {tokens['access_token']}"}
    client.post(f"{API}/auth/logout", headers=headers)

    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect(f"/ws/live?token={tokens['access_token']}") as ws:
            ws.receive_json()
