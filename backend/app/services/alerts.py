"""Alert rules, and the operator decisions taken on alerts.

The rules are deliberately small and explicit. Each one answers a single
question about a detection, returns a reason in plain language, and is tested
directly. "Person detected in restricted zone" is the canonical example; the
others follow the same shape, so adding one is adding a function rather than
editing a decision tree.

Operator decisions are append-only: acknowledging, escalating or dismissing an
alert writes a new ``AlertAction`` row recording who acted, when, and any note.
The alert's ``state`` is a convenience summary of those rows - the rows are the
record, and they are never rewritten.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from fastapi import Request
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.geo import point_in_polygon
from app.db.base import utcnow
from app.models.enums import (
    AlertActionKind,
    AlertSeverity,
    AlertState,
    AuditAction,
    DetectionClass,
    ZoneKind,
)
from app.models.identity import User
from app.models.surveillance import Alert, AlertAction, Detection, Zone
from app.services import audit


class AlertError(Exception):
    def __init__(self, message: str, *, status: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status = status


#: Which decisions move an alert into which state.
_RESULTING_STATE: dict[AlertActionKind, AlertState] = {
    AlertActionKind.ACKNOWLEDGE: AlertState.ACKNOWLEDGED,
    AlertActionKind.ESCALATE: AlertState.ESCALATED,
    AlertActionKind.DISMISS: AlertState.DISMISSED,
}


@dataclass(frozen=True, slots=True)
class RuleMatch:
    """A rule fired. ``reason`` is what the operator reads in the alert feed."""

    rule: str
    title: str
    message: str
    severity: AlertSeverity
    zone_id: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule": self.rule,
            "title": self.title,
            "message": self.message,
            "severity": str(self.severity),
            "zone_id": self.zone_id,
        }


# --------------------------------------------------------------------------
# Rules
# --------------------------------------------------------------------------
#: Classes that are urgent wherever they appear, zone or no zone.
_ALWAYS_URGENT: dict[DetectionClass, AlertSeverity] = {
    DetectionClass.FIRE: AlertSeverity.CRITICAL,
    DetectionClass.SMOKE: AlertSeverity.HIGH,
}

#: A zone kind's own wording, so the message reads naturally.
_ZONE_PHRASING: dict[ZoneKind, str] = {
    ZoneKind.RESTRICTED: "restricted zone",
    ZoneKind.SEARCH_AREA: "search area",
    ZoneKind.SAFE: "safe zone",
    ZoneKind.HAZARD: "hazard zone",
}


def zones_containing(
    detection: Detection, zones: Iterable[Zone]
) -> list[Zone]:
    """Active zones whose polygon contains the detection's ground position."""
    if not detection.has_position:
        return []
    inside: list[Zone] = []
    for zone in zones:
        if not zone.is_active or len(zone.polygon) < 3:
            continue
        if point_in_polygon(detection.latitude, detection.longitude, zone.vertices):
            inside.append(zone)
    return inside


def rule_detection_in_zone(detection: Detection, zone: Zone) -> RuleMatch | None:
    """"Person detected in restricted zone" and its siblings.

    A SAFE zone is the one kind where presence is not itself notable, so nothing
    is raised for it - otherwise a safe zone would generate exactly the noise it
    exists to suppress.
    """
    if zone.kind is ZoneKind.SAFE:
        return None
    if not zone.watches(detection.object_class):
        return None

    noun = detection.object_class.value.replace("_", " ").lower()
    phrasing = _ZONE_PHRASING.get(zone.kind, "zone")
    severity = zone.severity
    # Fire or smoke anywhere outranks whatever the zone was configured with.
    if detection.object_class in _ALWAYS_URGENT:
        severity = max(
            severity,
            _ALWAYS_URGENT[detection.object_class],
            key=_SEVERITY_ORDER.__getitem__,
        )

    return RuleMatch(
        rule="detection_in_zone",
        title=f"{noun.capitalize()} in {zone.name}",
        message=(
            f"A {noun} was detected inside the {phrasing} \"{zone.name}\" "
            f"with {detection.confidence * 100:.0f}% confidence."
        ),
        severity=severity,
        zone_id=zone.id,
    )


def rule_fire_or_smoke_anywhere(detection: Detection) -> RuleMatch | None:
    """Fire and smoke are reported wherever they are seen, zone or not."""
    severity = _ALWAYS_URGENT.get(detection.object_class)
    if severity is None:
        return None
    noun = detection.object_class.value.lower()
    where = (
        f" at {detection.latitude:.5f}, {detection.longitude:.5f}"
        if detection.has_position
        else " (ground position unknown)"
    )
    return RuleMatch(
        rule="fire_or_smoke",
        title=f"{noun.capitalize()} detected",
        message=(
            f"{noun.capitalize()} was detected with "
            f"{detection.confidence * 100:.0f}% confidence{where}."
        ),
        severity=severity,
    )


def rule_person_in_search_area(detection: Detection, zones: Sequence[Zone]) -> RuleMatch | None:
    """A person inside a search area is the find a rescue mission exists for."""
    if detection.object_class is not DetectionClass.PERSON:
        return None
    for zone in zones:
        if zone.kind is ZoneKind.SEARCH_AREA and zone.is_active:
            return RuleMatch(
                rule="person_in_search_area",
                title=f"Person found in {zone.name}",
                message=(
                    f"A person was detected inside the search area \"{zone.name}\" "
                    f"with {detection.confidence * 100:.0f}% confidence. "
                    f"This may be someone needing rescue."
                ),
                severity=AlertSeverity.HIGH,
                zone_id=zone.id,
            )
    return None


_SEVERITY_ORDER: dict[AlertSeverity, int] = {
    AlertSeverity.INFO: 0,
    AlertSeverity.LOW: 1,
    AlertSeverity.MEDIUM: 2,
    AlertSeverity.HIGH: 3,
    AlertSeverity.CRITICAL: 4,
}


#: Tie-break when two rules are equally severe: the more specific wins, because
#: "Person found in Rooftop search grid" tells an operator more than "person in
#: zone" does.
_RULE_SPECIFICITY: dict[str, int] = {
    "person_in_search_area": 3,
    "fire_or_smoke": 2,
    "detection_in_zone": 1,
}


def evaluate(detection: Detection, zones: Sequence[Zone]) -> RuleMatch | None:
    """Decide the one alert, if any, that this detection should raise.

    At most one. A person standing inside a zone that is both a search area and
    a restricted area is still one person: raising an alert per matching rule,
    or per overlapping zone, would put three entries in the feed for a single
    sighting. Alert fatigue is a safety problem in its own right - an operator
    who has learned to clear duplicates quickly will clear the real one too.

    The winner is the most severe match, and on a tie the most specific rule.
    Any other zones the detection fell inside are named in the message, so
    collapsing to one alert does not lose the context.
    """
    inside = zones_containing(detection, zones)
    candidates: list[RuleMatch] = []

    for zone in inside:
        match = rule_detection_in_zone(detection, zone)
        if match is not None:
            candidates.append(match)

    search_match = rule_person_in_search_area(detection, inside)
    if search_match is not None:
        candidates.append(search_match)

    fire_match = rule_fire_or_smoke_anywhere(detection)
    if fire_match is not None:
        candidates.append(fire_match)

    if not candidates:
        return None

    best = max(
        candidates,
        key=lambda m: (_SEVERITY_ORDER[m.severity], _RULE_SPECIFICITY.get(m.rule, 0)),
    )

    other_zones = [
        zone.name for zone in inside if zone.id != best.zone_id and zone.kind is not ZoneKind.SAFE
    ]
    if other_zones:
        joined = ", ".join(f'"{name}"' for name in other_zones)
        best = RuleMatch(
            rule=best.rule,
            title=best.title,
            message=f"{best.message} Also inside: {joined}.",
            severity=best.severity,
            zone_id=best.zone_id,
        )
    return best


# --------------------------------------------------------------------------
# Raising
# --------------------------------------------------------------------------
def raise_alert(
    db: Session,
    *,
    detection: Detection,
    match: RuleMatch,
    commit: bool = True,
) -> Alert:
    alert = Alert(
        rule=match.rule,
        title=match.title,
        message=match.message,
        severity=match.severity,
        state=AlertState.OPEN,
        detection_id=detection.id,
        zone_id=match.zone_id,
        mission_id=detection.mission_id,
        drone_id=detection.drone_id,
        latitude=detection.latitude,
        longitude=detection.longitude,
        is_simulated=detection.is_simulated,
    )
    db.add(alert)
    db.flush()

    audit.record(
        db,
        action=AuditAction.ALERT_RAISED,
        summary=(
            f"Alert raised: {match.title} ({match.severity})"
            + (" [Simulation]" if detection.is_simulated else "")
        ),
        subject_type="alert",
        subject_id=alert.id,
        detail={
            "rule": match.rule,
            "severity": str(match.severity),
            "detection_id": detection.id,
            "object_class": str(detection.object_class),
            "confidence": round(detection.confidence, 3),
            "zone_id": match.zone_id,
            "is_simulated": detection.is_simulated,
        },
    )
    if commit:
        db.commit()
    return alert


def evaluate_and_raise(
    db: Session, *, detection: Detection, commit: bool = True
) -> list[Alert]:
    """Evaluate the rules for a detection and persist whatever fired."""
    zones = list(db.scalars(select(Zone).where(Zone.is_active.is_(True))))
    match = evaluate(detection, zones)
    raised = [] if match is None else [
        raise_alert(db, detection=detection, match=match, commit=False)
    ]
    if commit:
        db.commit()
    return raised


# --------------------------------------------------------------------------
# Operator decisions
# --------------------------------------------------------------------------
def act_on_alert(
    db: Session,
    *,
    alert: Alert,
    kind: AlertActionKind,
    actor: User,
    note: str | None = None,
    request: Request | None = None,
) -> AlertAction:
    """Record one operator decision. Never edits a previous one."""
    if alert.state in (AlertState.DISMISSED, AlertState.ESCALATED) and kind is not (
        AlertActionKind.ESCALATE
    ):
        # Escalating an already-escalated alert is allowed (it may be escalated
        # again with a new note); reopening a closed one is not.
        if alert.state is AlertState.DISMISSED:
            raise AlertError(
                f"This alert was already dismissed by "
                f"{alert.actions[-1].actor_email if alert.actions else 'an operator'}. "
                f"Dismissed alerts are not reopened; raise a new one if the situation "
                f"has changed.",
                status=409,
            )

    resulting = _RESULTING_STATE[kind]
    action = AlertAction(
        alert_id=alert.id,
        actor_user_id=actor.id,
        actor_email=actor.email,
        actor_role=str(actor.role),
        kind=kind,
        note=note,
        acted_at=utcnow(),
        resulting_state=resulting,
    )
    db.add(action)

    alert.state = resulting
    if resulting in (AlertState.DISMISSED, AlertState.ESCALATED):
        alert.resolved_at = action.acted_at
        alert.resolved_by_user_id = actor.id

    audit.record(
        db,
        action=AuditAction.ALERT_ACTION,
        summary=(
            f"{actor.email} ({actor.role}) {kind.value.lower()}d alert "
            f"#{alert.id} \"{alert.title}\""
            + (f": {note}" if note else "")
        ),
        actor=actor,
        subject_type="alert",
        subject_id=alert.id,
        request=request,
        detail={
            "action": str(kind),
            "resulting_state": str(resulting),
            "note": note,
            "rule": alert.rule,
            "severity": str(alert.severity),
            "is_simulated": alert.is_simulated,
        },
    )
    db.commit()
    db.refresh(action)
    return action


# --------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------
def list_alerts(
    db: Session,
    *,
    state: AlertState | None = None,
    severity: AlertSeverity | None = None,
    mission_id: int | None = None,
    limit: int = 50,
    offset: int = 0,
) -> tuple[list[Alert], int]:
    conditions = []
    if state is not None:
        conditions.append(Alert.state == state)
    if severity is not None:
        conditions.append(Alert.severity == severity)
    if mission_id is not None:
        conditions.append(Alert.mission_id == mission_id)

    total = db.scalar(select(func.count()).select_from(Alert).where(*conditions)) or 0
    rows = list(
        db.scalars(
            select(Alert)
            .where(*conditions)
            .order_by(Alert.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
    )
    return rows, total


def get_alert(db: Session, alert_id: int) -> Alert:
    alert = db.get(Alert, alert_id)
    if alert is None:
        raise AlertError("No such alert.", status=404)
    return alert


def alert_to_dict(alert: Alert, *, include_history: bool = False) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "id": alert.id,
        "rule": alert.rule,
        "title": alert.title,
        "message": alert.message,
        "severity": str(alert.severity),
        "state": str(alert.state),
        "detection_id": alert.detection_id,
        "zone_id": alert.zone_id,
        "mission_id": alert.mission_id,
        "drone_id": alert.drone_id,
        "latitude": alert.latitude,
        "longitude": alert.longitude,
        "is_simulated": alert.is_simulated,
        "created_at": alert.created_at.isoformat() if alert.created_at else None,
        "resolved_at": alert.resolved_at.isoformat() if alert.resolved_at else None,
        "action_count": len(alert.actions),
    }
    if include_history:
        payload["history"] = [action.to_dict() for action in alert.actions]
    return payload
