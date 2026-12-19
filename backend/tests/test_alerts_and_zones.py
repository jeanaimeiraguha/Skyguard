"""Zones, alert rules, and the operator decisions taken on alerts."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.base import utcnow
from app.models.audit import AuditLog
from app.models.enums import (
    AlertActionKind,
    AlertSeverity,
    AlertState,
    AuditAction,
    DetectionClass,
    Role,
    ZoneKind,
)
from app.models.identity import User
from app.models.surveillance import Alert, AlertAction, Detection, Zone
from app.services import alerts as alert_service
from tests.conftest import API

# A ~1.1 km square near Kigali, used as the standard test zone.
SQUARE = [[-1.950, 30.060], [-1.950, 30.070], [-1.940, 30.070], [-1.940, 30.060]]
INSIDE = (-1.945, 30.065)
OUTSIDE = (-2.500, 29.000)


def make_zone(
    db: Session,
    *,
    name: str = "Zone A",
    kind: ZoneKind = ZoneKind.RESTRICTED,
    polygon: list[list[float]] | None = None,
    severity: AlertSeverity = AlertSeverity.HIGH,
    watch_classes: list[str] | None = None,
    is_active: bool = True,
) -> Zone:
    zone = Zone(
        name=name,
        kind=kind,
        polygon=polygon or SQUARE,
        severity=severity,
        watch_classes=watch_classes or [],
        is_active=is_active,
    )
    db.add(zone)
    db.commit()
    db.refresh(zone)
    return zone


def make_detection(
    db: Session,
    *,
    object_class: DetectionClass = DetectionClass.PERSON,
    position: tuple[float, float] | None = INSIDE,
    confidence: float = 0.88,
    mission_id: int | None = None,
) -> Detection:
    detection = Detection(
        detected_at=utcnow(),
        object_class=object_class,
        model_label=object_class.value.lower(),
        confidence=confidence,
        box_x=120.0,
        box_y=80.0,
        box_width=64.0,
        box_height=140.0,
        latitude=position[0] if position else None,
        longitude=position[1] if position else None,
        position_source="drone_nadir" if position else None,
        mission_id=mission_id,
        is_simulated=True,
        model_name="yolov8n",
        threshold_used=0.35,
    )
    db.add(detection)
    db.commit()
    db.refresh(detection)
    return detection


# ==========================================================================
# Zone drawing and validation
# ==========================================================================
def test_an_operator_can_draw_a_zone(client: TestClient, db: Session, as_role) -> None:
    response = client.post(
        f"{API}/zones",
        headers=as_role(Role.OPERATOR),
        json={
            "name": "Zone A - North perimeter",
            "kind": "RESTRICTED",
            "polygon": SQUARE,
            "severity": "HIGH",
            "watch_classes": ["PERSON", "VEHICLE"],
        },
    )
    assert response.status_code == 201, response.text
    zone = response.json()
    assert zone["is_active"] is True
    assert zone["watch_classes"] == ["PERSON", "VEHICLE"]
    assert len(zone["polygon"]) == 4

    assert AuditAction.ZONE_CREATED in set(db.scalars(select(AuditLog.action)))


@pytest.mark.parametrize(
    ("polygon", "expected"),
    [
        ([[0.0, 0.0], [0.0, 1.0]], "at least 3 corners"),
        ([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]], "same place"),
        ([[95.0, 0.0], [0.0, 1.0], [1.0, 1.0]], "latitude must be between"),
        ([[0.0, 200.0], [0.0, 1.0], [1.0, 1.0]], "longitude must be between"),
        ([[-80.0, -170.0], [80.0, 170.0], [0.0, 0.0]], "larger than"),
    ],
)
def test_a_badly_drawn_zone_is_refused_with_a_readable_reason(
    client: TestClient, as_role, polygon: list, expected: str
) -> None:
    response = client.post(
        f"{API}/zones",
        headers=as_role(Role.OPERATOR),
        json={"name": "Bad zone", "kind": "RESTRICTED", "polygon": polygon},
    )
    assert response.status_code == 400, response.text
    assert expected.lower() in response.json()["detail"].lower()


def test_an_unknown_watch_class_is_refused(client: TestClient, as_role) -> None:
    response = client.post(
        f"{API}/zones",
        headers=as_role(Role.OPERATOR),
        json={
            "name": "Zone A",
            "kind": "RESTRICTED",
            "polygon": SQUARE,
            "watch_classes": ["PERSON", "SPACESHIP"],
        },
    )
    assert response.status_code == 400
    assert "SPACESHIP" in response.json()["detail"]


def test_a_viewer_cannot_draw_or_change_zones(client: TestClient, db: Session, as_role) -> None:
    zone = make_zone(db)
    headers = as_role(Role.VIEWER)
    assert (
        client.post(
            f"{API}/zones",
            headers=headers,
            json={"name": "Z", "kind": "RESTRICTED", "polygon": SQUARE},
        ).status_code
        == 403
    )
    assert client.patch(f"{API}/zones/{zone.id}", headers=headers, json={"name": "X"}).status_code == 403
    assert client.delete(f"{API}/zones/{zone.id}", headers=headers).status_code == 403
    # ...but they can see them.
    assert client.get(f"{API}/zones", headers=headers).status_code == 200


def test_deactivating_a_zone_keeps_it_so_past_alerts_stay_explainable(
    client: TestClient, db: Session, as_role
) -> None:
    zone = make_zone(db, name="Zone A")
    response = client.delete(f"{API}/zones/{zone.id}", headers=as_role(Role.OPERATOR))
    assert response.status_code == 200
    assert response.json()["zone"]["is_active"] is False
    assert "not deleted" in response.json()["message"]

    db.expire_all()
    assert db.get(Zone, zone.id) is not None, "a zone must never be hard-deleted"
    assert AuditAction.ZONE_DELETED in set(db.scalars(select(AuditLog.action)))


# ==========================================================================
# Alert rules
# ==========================================================================
def test_a_person_inside_a_restricted_zone_raises_an_alert(
    db: Session, client: TestClient, as_role
) -> None:
    make_zone(db, name="Zone A", kind=ZoneKind.RESTRICTED)
    detection = make_detection(db)

    raised = alert_service.evaluate_and_raise(db, detection=detection)
    assert len(raised) == 1
    alert = raised[0]
    assert alert.rule == "detection_in_zone"
    assert alert.state is AlertState.OPEN
    assert alert.severity is AlertSeverity.HIGH
    assert "Zone A" in alert.title
    assert "88%" in alert.message
    assert alert.is_simulated is True

    assert AuditAction.ALERT_RAISED in set(db.scalars(select(AuditLog.action)))

    feed = client.get(f"{API}/alerts", headers=as_role(Role.OPERATOR)).json()
    assert feed["total"] == 1
    assert feed["open_count"] == 1


def test_a_person_outside_every_zone_raises_nothing(db: Session) -> None:
    make_zone(db, name="Zone A")
    detection = make_detection(db, position=OUTSIDE)
    assert alert_service.evaluate_and_raise(db, detection=detection) == []
    assert db.scalars(select(Alert)).all() == []


def test_a_detection_with_no_ground_position_raises_no_zone_alert(db: Session) -> None:
    """Without a position there is no way to know which zone it was in."""
    make_zone(db, name="Zone A")
    detection = make_detection(db, position=None)
    raised = alert_service.evaluate_and_raise(db, detection=detection)
    assert raised == []


def test_an_inactive_zone_raises_nothing(db: Session) -> None:
    make_zone(db, name="Switched off", is_active=False)
    detection = make_detection(db)
    assert alert_service.evaluate_and_raise(db, detection=detection) == []


def test_a_safe_zone_does_not_raise_alerts_for_presence(db: Session) -> None:
    make_zone(db, name="Base camp", kind=ZoneKind.SAFE)
    detection = make_detection(db)
    assert alert_service.evaluate_and_raise(db, detection=detection) == []


def test_a_zone_only_raises_for_the_classes_it_watches(db: Session) -> None:
    make_zone(db, name="Vehicle gate", watch_classes=["VEHICLE"])

    person = make_detection(db, object_class=DetectionClass.PERSON)
    assert alert_service.evaluate_and_raise(db, detection=person) == []

    vehicle = make_detection(db, object_class=DetectionClass.VEHICLE)
    assert len(alert_service.evaluate_and_raise(db, detection=vehicle)) == 1


def test_fire_is_reported_even_outside_every_zone(db: Session) -> None:
    detection = make_detection(db, object_class=DetectionClass.FIRE, position=OUTSIDE)
    raised = alert_service.evaluate_and_raise(db, detection=detection)
    assert len(raised) == 1
    assert raised[0].rule == "fire_or_smoke"
    assert raised[0].severity is AlertSeverity.CRITICAL


def test_smoke_is_high_but_not_critical(db: Session) -> None:
    detection = make_detection(db, object_class=DetectionClass.SMOKE, position=OUTSIDE)
    raised = alert_service.evaluate_and_raise(db, detection=detection)
    assert raised[0].severity is AlertSeverity.HIGH


def test_a_person_in_a_search_area_is_reported_as_a_possible_rescue(db: Session) -> None:
    make_zone(db, name="Rooftop search grid", kind=ZoneKind.SEARCH_AREA)
    detection = make_detection(db)
    raised = alert_service.evaluate_and_raise(db, detection=detection)
    assert len(raised) == 1
    assert raised[0].rule == "person_in_search_area"
    assert "needing rescue" in raised[0].message


def test_one_detection_never_produces_more_than_one_alert(db: Session) -> None:
    """Overlapping zones must not flood the feed for a single sighting."""
    make_zone(db, name="Zone A", kind=ZoneKind.RESTRICTED)
    make_zone(db, name="Rooftop search grid", kind=ZoneKind.SEARCH_AREA)
    make_zone(db, name="Hazard area", kind=ZoneKind.HAZARD)

    detection = make_detection(db)
    raised = alert_service.evaluate_and_raise(db, detection=detection)
    assert len(raised) == 1, f"expected a single alert, got {[a.rule for a in raised]}"
    # The other zones are still named, so no context is lost.
    assert "Also inside" in raised[0].message


# ==========================================================================
# Operator decisions
# ==========================================================================
@pytest.mark.parametrize(
    ("endpoint", "expected_state"),
    [
        ("acknowledge", "ACKNOWLEDGED"),
        ("escalate", "ESCALATED"),
        ("dismiss", "DISMISSED"),
    ],
)
def test_an_operator_can_act_on_an_alert_and_it_is_logged(
    client: TestClient,
    db: Session,
    as_role,
    users: dict[Role, User],
    endpoint: str,
    expected_state: str,
) -> None:
    make_zone(db, name="Zone A")
    detection = make_detection(db)
    alert = alert_service.evaluate_and_raise(db, detection=detection)[0]

    response = client.post(
        f"{API}/alerts/{alert.id}/{endpoint}",
        headers=as_role(Role.OPERATOR),
        json={"note": "Confirmed on the video feed."},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["alert"]["state"] == expected_state
    assert body["action"]["kind"] == endpoint.upper()
    assert body["action"]["note"] == "Confirmed on the video feed."

    db.expire_all()
    actions = db.scalars(select(AlertAction).where(AlertAction.alert_id == alert.id)).all()
    assert len(actions) == 1
    assert actions[0].actor_email == users[Role.OPERATOR].email
    assert actions[0].actor_role == "OPERATOR"
    assert actions[0].acted_at is not None

    entry = db.scalar(
        select(AuditLog)
        .where(AuditLog.action == AuditAction.ALERT_ACTION)
        .order_by(AuditLog.id.desc())
    )
    assert entry is not None
    assert users[Role.OPERATOR].email in entry.summary
    assert entry.detail["resulting_state"] == expected_state


def test_the_decision_history_is_append_only(
    client: TestClient, db: Session, as_role
) -> None:
    make_zone(db, name="Zone A")
    detection = make_detection(db)
    alert = alert_service.evaluate_and_raise(db, detection=detection)[0]
    headers = as_role(Role.OPERATOR)

    client.post(f"{API}/alerts/{alert.id}/acknowledge", headers=headers, json={"note": "Seen"})
    client.post(
        f"{API}/alerts/{alert.id}/escalate", headers=headers, json={"note": "Sending a team"}
    )

    detail = client.get(f"{API}/alerts/{alert.id}", headers=headers).json()
    history = detail["history"]
    assert len(history) == 2, "both decisions must be kept, not overwritten"
    assert [h["kind"] for h in history] == ["ACKNOWLEDGE", "ESCALATE"]
    assert [h["resulting_state"] for h in history] == ["ACKNOWLEDGED", "ESCALATED"]
    assert detail["state"] == "ESCALATED"


def test_a_dismissed_alert_is_not_reopened(client: TestClient, db: Session, as_role) -> None:
    make_zone(db, name="Zone A")
    detection = make_detection(db)
    alert = alert_service.evaluate_and_raise(db, detection=detection)[0]
    headers = as_role(Role.OPERATOR)

    dismissed = client.post(
        f"{API}/alerts/{alert.id}/dismiss", headers=headers, json={"note": "Cooking smoke"}
    )
    assert dismissed.status_code == 200

    again = client.post(f"{API}/alerts/{alert.id}/acknowledge", headers=headers, json={})
    assert again.status_code == 409
    assert "already dismissed" in again.json()["detail"]


def test_a_viewer_cannot_act_on_alerts_but_can_read_them(
    client: TestClient, db: Session, as_role
) -> None:
    make_zone(db, name="Zone A")
    detection = make_detection(db)
    alert = alert_service.evaluate_and_raise(db, detection=detection)[0]
    headers = as_role(Role.VIEWER)

    for endpoint in ("acknowledge", "escalate", "dismiss"):
        response = client.post(f"{API}/alerts/{alert.id}/{endpoint}", headers=headers, json={})
        assert response.status_code == 403, f"a Viewer was allowed to {endpoint}"

    assert client.get(f"{API}/alerts", headers=headers).status_code == 200
    assert client.get(f"{API}/alerts/{alert.id}", headers=headers).status_code == 200


def test_the_feed_can_be_filtered_by_state_and_severity(
    client: TestClient, db: Session, as_role
) -> None:
    make_zone(db, name="Zone A", kind=ZoneKind.RESTRICTED, severity=AlertSeverity.HIGH)
    first = alert_service.evaluate_and_raise(db, detection=make_detection(db))[0]
    alert_service.evaluate_and_raise(
        db, detection=make_detection(db, object_class=DetectionClass.FIRE)
    )

    headers = as_role(Role.OPERATOR)
    client.post(f"{API}/alerts/{first.id}/dismiss", headers=headers, json={})

    open_only = client.get(f"{API}/alerts", headers=headers, params={"state": "OPEN"}).json()
    assert all(a["state"] == "OPEN" for a in open_only["items"])
    assert open_only["total"] == 1

    critical = client.get(
        f"{API}/alerts", headers=headers, params={"severity": "CRITICAL"}
    ).json()
    assert all(a["severity"] == "CRITICAL" for a in critical["items"])


def test_acting_on_a_missing_alert_is_a_clean_404(client: TestClient, as_role) -> None:
    response = client.post(
        f"{API}/alerts/9999/acknowledge", headers=as_role(Role.OPERATOR), json={}
    )
    assert response.status_code == 404
    assert "No such alert" in response.json()["detail"]
