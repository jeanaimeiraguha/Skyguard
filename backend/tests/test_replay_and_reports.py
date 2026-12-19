"""Replay and PDF reports.

The tests build a mission that has already been flown - telemetry with a
deliberate link-loss gap in the middle, real detections, an alert that was
escalated and one that was dismissed, a command that failed - and then check
that the replay reports all of that faithfully, and that the PDF is a
structurally valid file containing the facts.
"""
from __future__ import annotations

import re
from datetime import timedelta

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.base import utcnow
from app.models.audit import AuditLog
from app.models.enums import (
    AlertActionKind,
    AlertSeverity,
    AlertState,
    AuditAction,
    CommandKind,
    CommandState,
    DetectionClass,
    GpsFixType,
    MissionState,
    Role,
)
from app.models.fleet import DroneCommand, FlightLog, TelemetrySample
from app.models.surveillance import Alert, AlertAction, Detection
from tests.conftest import API, make_drone, make_mission

#: The recording stops for this long in the middle of the flight. It is longer
#: than replay.GAP_THRESHOLD_SECONDS, so it must be reported as a gap.
GAP_SECONDS = 22


@pytest.fixture
def flown_mission(db: Session, users):
    """A mission that was flown, recorded, and then stopped."""
    commander = users[Role.COMMANDER]
    drone = make_drone(db, name="Drone 2")
    mission = make_mission(db, drone_id=drone.id, creator=commander, state="COMPLETED")

    start = utcnow() - timedelta(minutes=10)
    mission.started_at = start
    mission.started_by_user_id = commander.id
    mission.ended_at = start + timedelta(seconds=60 + GAP_SECONDS)
    mission.state = MissionState.COMPLETED

    # 0-20 s, then a GAP_SECONDS hole, then 20 s more.
    seconds = list(range(0, 21)) + list(range(21 + GAP_SECONDS, 41 + GAP_SECONDS))
    for index, offset in enumerate(seconds):
        db.add(
            TelemetrySample(
                drone_id=drone.id,
                mission_id=mission.id,
                recorded_at=start + timedelta(seconds=offset),
                latitude=-1.9441 + index * 0.0002,
                longitude=30.0619 + index * 0.0001,
                altitude_m=1567.0 + index,
                relative_altitude_m=min(40.0, index * 2.0),
                ground_speed_mps=8.0,
                heading_deg=45.0,
                battery_percent=95.0 - index * 0.6,
                signal_percent=92.0,
                gps_fix_type=GpsFixType.FIX_3D,
                satellites=11,
                flight_mode="AUTO",
                armed=True,
                is_simulated=True,
            )
        )

    person = Detection(
        mission_id=mission.id,
        drone_id=drone.id,
        detected_at=start + timedelta(seconds=14),
        video_timestamp_seconds=14.0,
        frame_number=350,
        object_class=DetectionClass.PERSON,
        model_label="person",
        confidence=0.81,
        box_x=0.42,
        box_y=0.33,
        box_width=0.06,
        box_height=0.14,
        latitude=-1.9428,
        longitude=30.0631,
        position_source="nadir_projection",
        is_simulated=True,
    )
    smoke = Detection(
        mission_id=mission.id,
        drone_id=drone.id,
        detected_at=start + timedelta(seconds=31 + GAP_SECONDS),
        video_timestamp_seconds=53.0,
        frame_number=1320,
        object_class=DetectionClass.SMOKE,
        model_label="smoke",
        confidence=0.52,
        box_x=0.10,
        box_y=0.60,
        box_width=0.20,
        box_height=0.18,
        is_simulated=True,
    )
    db.add_all([person, smoke])
    db.flush()

    escalated = Alert(
        rule="person_in_search_area",
        title="Person detected in search area",
        message="A person was detected inside Search sector 4.",
        severity=AlertSeverity.HIGH,
        state=AlertState.ESCALATED,
        detection_id=person.id,
        mission_id=mission.id,
        drone_id=drone.id,
        latitude=person.latitude,
        longitude=person.longitude,
        is_simulated=True,
        created_at=start + timedelta(seconds=15),
    )
    dismissed = Alert(
        rule="fire_or_smoke_anywhere",
        title="Smoke detected",
        message="Smoke was detected in the camera view.",
        severity=AlertSeverity.MEDIUM,
        state=AlertState.DISMISSED,
        detection_id=smoke.id,
        mission_id=mission.id,
        drone_id=drone.id,
        is_simulated=True,
        created_at=start + timedelta(seconds=32 + GAP_SECONDS),
    )
    db.add_all([escalated, dismissed])
    db.flush()

    db.add_all(
        [
            AlertAction(
                alert_id=escalated.id,
                actor_user_id=commander.id,
                actor_email=commander.email,
                actor_role=str(commander.role),
                kind=AlertActionKind.ESCALATE,
                note="Rescue team notified by radio.",
                acted_at=start + timedelta(seconds=19),
                resulting_state=AlertState.ESCALATED,
            ),
            AlertAction(
                alert_id=dismissed.id,
                actor_user_id=commander.id,
                actor_email=commander.email,
                actor_role=str(commander.role),
                kind=AlertActionKind.DISMISS,
                note="Cooking smoke, not a fire.",
                acted_at=start + timedelta(seconds=40 + GAP_SECONDS),
                resulting_state=AlertState.DISMISSED,
            ),
        ]
    )

    db.add_all(
        [
            DroneCommand(
                drone_id=drone.id,
                mission_id=mission.id,
                issued_by_user_id=commander.id,
                kind=CommandKind.START_MISSION,
                state=CommandState.ACKNOWLEDGED,
                operator_confirmed=True,
                sent_at=start,
                resolved_at=start + timedelta(milliseconds=150),
                ack_latency_ms=150,
                is_simulated=True,
                created_at=start,
            ),
            DroneCommand(
                drone_id=drone.id,
                mission_id=mission.id,
                issued_by_user_id=commander.id,
                kind=CommandKind.RETURN_TO_LAUNCH,
                state=CommandState.TIMED_OUT,
                operator_confirmed=True,
                sent_at=start + timedelta(seconds=22),
                failure_reason="No acknowledgement within 5 s - the link was down.",
                is_simulated=True,
                created_at=start + timedelta(seconds=22),
            ),
        ]
    )

    db.add(
        FlightLog(
            mission_id=mission.id,
            drone_id=drone.id,
            pilot_user_id=commander.id,
            drone_name=drone.name,
            pilot_name=commander.full_name,
            started_at=start,
            ended_at=mission.ended_at,
            duration_seconds=60 + GAP_SECONDS,
            distance_meters=2480.0,
            max_altitude_m=40.0,
            start_battery_percent=95.0,
            end_battery_percent=71.0,
            waypoints_reached=3,
            outcome="COMPLETED",
            is_simulated=True,
        )
    )
    db.commit()
    db.refresh(mission)
    return mission


# --- the replay itself --------------------------------------------------


def test_replay_lists_only_missions_that_were_actually_flown(
    client, as_role, db, users, flown_mission
):
    never_flown = make_mission(
        db, drone_id=None, creator=users[Role.COMMANDER], name="Not yet flown"
    )
    response = client.get(f"{API}/replay", headers=as_role(Role.VIEWER))
    assert response.status_code == 200, response.text
    names = [item["name"] for item in response.json()["items"]]
    assert flown_mission.name in names
    assert never_flown.name not in names


def test_replay_reports_the_link_loss_gap_instead_of_drawing_across_it(
    client, as_role, flown_mission
):
    response = client.get(
        f"{API}/missions/{flown_mission.id}/replay", headers=as_role(Role.VIEWER)
    )
    assert response.status_code == 200, response.text
    payload = response.json()

    assert len(payload["track"]) == 41
    assert len(payload["gaps"]) == 1
    gap = payload["gaps"][0]
    assert gap["after_seconds"] == pytest.approx(20.0)
    assert gap["duration_seconds"] == pytest.approx(float(GAP_SECONDS + 1))
    assert "the link was down" in gap["note"]

    # Exactly one point begins a new leg: the first one after the gap.
    new_legs = [point for point in payload["track"] if point["starts_new_leg"]]
    assert len(new_legs) == 1
    assert new_legs[0]["t"] == pytest.approx(float(21 + GAP_SECONDS))


def test_replay_carries_detections_alerts_and_operator_decisions(
    client, as_role, flown_mission
):
    payload = client.get(
        f"{API}/missions/{flown_mission.id}/replay", headers=as_role(Role.VIEWER)
    ).json()

    assert payload["summary"]["detections"] == 2
    assert payload["summary"]["detections_by_class"] == {"PERSON": 1, "SMOKE": 1}

    person = next(d for d in payload["detections"] if d["object_class"] == "PERSON")
    assert person["has_position"] is True
    assert person["position_source"] == "nadir_projection"
    smoke = next(d for d in payload["detections"] if d["object_class"] == "SMOKE")
    # Smoke had no altitude-based projection, so it must not be given a position.
    assert smoke["has_position"] is False
    assert smoke["latitude"] is None

    decisions = {
        action["kind"] for alert in payload["alerts"] for action in alert["history"]
    }
    assert decisions == {"ESCALATE", "DISMISS"}

    assert payload["summary"]["failed_commands"] == 1
    failed = next(c for c in payload["commands"] if not c["succeeded"])
    assert failed["kind"] == "RETURN_TO_LAUNCH"
    assert "No acknowledgement" in failed["failure_reason"]


def test_replay_is_labelled_as_simulation(client, as_role, flown_mission):
    payload = client.get(
        f"{API}/missions/{flown_mission.id}/replay", headers=as_role(Role.VIEWER)
    ).json()
    assert payload["is_simulated"] is True
    assert payload["drone"]["link_label"] == "Simulation"


def test_a_mission_that_never_started_cannot_be_replayed(client, as_role, db, users):
    mission = make_mission(db, drone_id=None, creator=users[Role.COMMANDER])
    response = client.get(
        f"{API}/missions/{mission.id}/replay", headers=as_role(Role.VIEWER)
    )
    assert response.status_code == 409
    assert "never started" in response.json()["detail"]


def test_viewing_a_replay_is_written_to_the_audit_log(
    client, as_role, db, flown_mission
):
    client.get(f"{API}/missions/{flown_mission.id}/replay", headers=as_role(Role.VIEWER))
    entry = db.scalar(
        select(AuditLog)
        .where(AuditLog.action == AuditAction.VIEWED_MISSION)
        .order_by(AuditLog.id.desc())
    )
    assert entry is not None
    assert entry.subject_id == flown_mission.id
    assert "opened the replay" in entry.summary


# --- the PDF report -------------------------------------------------------


def _assert_valid_pdf(raw: bytes) -> None:
    """Every cross-reference offset must land on its object header."""
    assert raw.startswith(b"%PDF-1.4")
    assert raw.rstrip().endswith(b"%%EOF")
    match = re.search(rb"startxref\s+(\d+)", raw)
    assert match, "no startxref"
    start = int(match.group(1))
    assert raw[start : start + 4] == b"xref"
    lines = raw[start:].split(b"trailer")[0].split(b"\n")
    count = int(lines[1].split()[1])
    for index, line in enumerate(lines[3 : 3 + count - 1], start=1):
        offset = int(line.split()[0])
        header = f"{index} 0 obj".encode()
        assert raw[offset : offset + len(header)] == header, (
            f"xref entry {index} points at {raw[offset:offset + 20]!r}"
        )


def test_report_is_a_valid_pdf_stamped_as_simulation(client, as_role, flown_mission):
    response = client.get(
        f"{API}/missions/{flown_mission.id}/report", headers=as_role(Role.COMMANDER)
    )
    assert response.status_code == 200, response.text
    assert response.headers["content-type"] == "application/pdf"
    assert f"mission-{flown_mission.id}" in response.headers["content-disposition"]

    raw = response.content
    _assert_valid_pdf(raw)
    assert b"SIMULATION" in raw
    assert b"No real aircraft was involved" in raw


def test_report_contains_the_detections_actions_and_failed_command(
    client, as_role, flown_mission
):
    raw = client.get(
        f"{API}/missions/{flown_mission.id}/report", headers=as_role(Role.COMMANDER)
    ).content
    for expected in (
        b"Person detected in search area",
        b"Rescue team notified by radio",
        b"Cooking smoke, not a fire",
        b"ESCALATE",
        b"DISMISS",
        b"FAILED",
        b"Drone 2",
    ):
        assert expected in raw, f"missing from the report: {expected!r}"


def test_report_states_what_a_simulated_flight_does_not_prove(
    client, as_role, flown_mission
):
    raw = client.get(
        f"{API}/missions/{flown_mission.id}/report", headers=as_role(Role.COMMANDER)
    ).content
    assert b"does not prove radio range" in raw


def test_exporting_a_report_is_written_to_the_audit_log(
    client, as_role, db, flown_mission
):
    client.get(f"{API}/missions/{flown_mission.id}/report", headers=as_role(Role.COMMANDER))
    entry = db.scalar(
        select(AuditLog)
        .where(AuditLog.action == AuditAction.REPORT_EXPORTED)
        .order_by(AuditLog.id.desc())
    )
    assert entry is not None
    assert entry.detail["detections"] == 2
    assert entry.detail["bytes"] > 1000


def test_a_viewer_cannot_export_a_report(client, as_role, flown_mission):
    response = client.get(
        f"{API}/missions/{flown_mission.id}/report", headers=as_role(Role.VIEWER)
    )
    assert response.status_code == 403


def test_replay_requires_authentication(client, flown_mission):
    assert client.get(f"{API}/missions/{flown_mission.id}/replay").status_code == 401
    assert client.get(f"{API}/replay").status_code == 401
