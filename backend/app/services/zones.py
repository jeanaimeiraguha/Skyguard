"""Zones drawn on the map by an operator."""
from __future__ import annotations

from typing import Any

from fastapi import Request
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.geo import haversine_metres
from app.models.enums import AlertSeverity, AuditAction, DetectionClass, ZoneKind
from app.models.identity import User
from app.models.surveillance import Zone
from app.services import audit

#: Below this a "polygon" is a point or a line and cannot contain anything.
MIN_VERTICES = 3
MAX_VERTICES = 500
#: A zone larger than this is almost certainly a mis-drag on the map rather than
#: an intended area, and would match every detection in the country.
MAX_SPAN_METRES = 200_000


class ZoneError(Exception):
    def __init__(self, message: str, *, status: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status = status


def validate_polygon(polygon: list[list[float]]) -> list[list[float]]:
    """Check a drawn polygon, or explain in plain language what is wrong."""
    if len(polygon) < MIN_VERTICES:
        raise ZoneError(
            f"A zone needs at least {MIN_VERTICES} corners; this one has {len(polygon)}."
        )
    if len(polygon) > MAX_VERTICES:
        raise ZoneError(f"A zone may have at most {MAX_VERTICES} corners.")

    cleaned: list[list[float]] = []
    for index, point in enumerate(polygon, start=1):
        if len(point) != 2:
            raise ZoneError(f"Corner {index} must be a latitude and a longitude.")
        try:
            latitude, longitude = float(point[0]), float(point[1])
        except (TypeError, ValueError) as exc:
            raise ZoneError(f"Corner {index} is not a valid coordinate.") from exc
        if not -90.0 <= latitude <= 90.0:
            raise ZoneError(f"Corner {index}: latitude must be between -90 and 90.")
        if not -180.0 <= longitude <= 180.0:
            raise ZoneError(f"Corner {index}: longitude must be between -180 and 180.")
        cleaned.append([latitude, longitude])

    # Reject a degenerate shape: every corner in the same place.
    first = cleaned[0]
    if all(abs(p[0] - first[0]) < 1e-9 and abs(p[1] - first[1]) < 1e-9 for p in cleaned):
        raise ZoneError("A zone's corners cannot all be in the same place.")

    latitudes = [p[0] for p in cleaned]
    longitudes = [p[1] for p in cleaned]
    span = haversine_metres(min(latitudes), min(longitudes), max(latitudes), max(longitudes))
    if span > MAX_SPAN_METRES:
        raise ZoneError(
            f"This zone spans about {span / 1000:.0f} km, which is larger than the "
            f"{MAX_SPAN_METRES / 1000:.0f} km limit. Draw a smaller area."
        )
    return cleaned


def validate_watch_classes(classes: list[str] | None) -> list[str]:
    if not classes:
        return []
    valid = {str(c) for c in DetectionClass}
    unknown = [c for c in classes if c not in valid]
    if unknown:
        raise ZoneError(
            f"Unknown detection class(es): {', '.join(unknown)}. "
            f"Choose from: {', '.join(sorted(valid))}."
        )
    return list(dict.fromkeys(classes))


def list_zones(
    db: Session, *, active_only: bool = False, limit: int = 200, offset: int = 0
) -> tuple[list[Zone], int]:
    conditions = [Zone.is_active.is_(True)] if active_only else []
    total = db.scalar(select(func.count()).select_from(Zone).where(*conditions)) or 0
    rows = list(
        db.scalars(select(Zone).where(*conditions).order_by(Zone.name).limit(limit).offset(offset))
    )
    return rows, total


def get_zone(db: Session, zone_id: int) -> Zone:
    zone = db.get(Zone, zone_id)
    if zone is None:
        raise ZoneError("No such zone.", status=404)
    return zone


def create_zone(
    db: Session,
    *,
    name: str,
    kind: ZoneKind,
    polygon: list[list[float]],
    severity: AlertSeverity,
    watch_classes: list[str] | None,
    description: str | None,
    actor: User,
    request: Request | None = None,
) -> Zone:
    cleaned = validate_polygon(polygon)
    watched = validate_watch_classes(watch_classes)

    zone = Zone(
        name=name.strip(),
        kind=kind,
        polygon=cleaned,
        severity=severity,
        watch_classes=watched,
        description=description,
        is_active=True,
        created_by_user_id=actor.id,
    )
    db.add(zone)
    db.flush()

    audit.record(
        db,
        action=AuditAction.ZONE_CREATED,
        summary=(
            f"{actor.email} drew {kind.value.lower()} zone \"{zone.name}\" "
            f"with {len(cleaned)} corners"
        ),
        actor=actor,
        subject_type="zone",
        subject_id=zone.id,
        request=request,
        detail={
            "kind": str(kind),
            "severity": str(severity),
            "corners": len(cleaned),
            "watch_classes": watched,
        },
    )
    db.commit()
    return zone


def update_zone(
    db: Session,
    *,
    zone: Zone,
    name: str | None = None,
    kind: ZoneKind | None = None,
    polygon: list[list[float]] | None = None,
    severity: AlertSeverity | None = None,
    watch_classes: list[str] | None = None,
    description: str | None = None,
    is_active: bool | None = None,
    actor: User,
    request: Request | None = None,
) -> Zone:
    changes: dict[str, Any] = {}

    if name is not None and name.strip() != zone.name:
        zone.name = name.strip()
        changes["name"] = zone.name
    if kind is not None and kind is not zone.kind:
        zone.kind = kind
        changes["kind"] = str(kind)
    if polygon is not None:
        zone.polygon = validate_polygon(polygon)
        changes["corners"] = len(zone.polygon)
    if severity is not None and severity is not zone.severity:
        zone.severity = severity
        changes["severity"] = str(severity)
    if watch_classes is not None:
        zone.watch_classes = validate_watch_classes(watch_classes)
        changes["watch_classes"] = zone.watch_classes
    if description is not None and description != zone.description:
        zone.description = description
        changes["description"] = "changed"
    if is_active is not None and is_active != zone.is_active:
        zone.is_active = is_active
        changes["is_active"] = is_active

    if not changes:
        return zone

    audit.record(
        db,
        action=AuditAction.ZONE_UPDATED,
        summary=f"{actor.email} updated zone \"{zone.name}\" ({', '.join(changes)})",
        actor=actor,
        subject_type="zone",
        subject_id=zone.id,
        request=request,
        detail=changes,
    )
    db.commit()
    return zone


def deactivate_zone(
    db: Session, *, zone: Zone, actor: User, request: Request | None = None
) -> Zone:
    """Zones are deactivated, never deleted.

    An alert raised last week names the zone that caused it. Deleting the zone
    would leave that alert unexplainable, so a zone that is no longer wanted is
    switched off and keeps its history.
    """
    zone.is_active = False
    audit.record(
        db,
        action=AuditAction.ZONE_DELETED,
        summary=f"{actor.email} deactivated zone \"{zone.name}\"",
        actor=actor,
        subject_type="zone",
        subject_id=zone.id,
        request=request,
        detail={"is_active": False, "retained": True},
    )
    db.commit()
    return zone


def zone_to_dict(zone: Zone) -> dict[str, Any]:
    return {
        "id": zone.id,
        "name": zone.name,
        "kind": str(zone.kind),
        "polygon": zone.polygon,
        "severity": str(zone.severity),
        "watch_classes": zone.watch_classes,
        "description": zone.description,
        "is_active": zone.is_active,
        "created_at": zone.created_at.isoformat() if zone.created_at else None,
    }
