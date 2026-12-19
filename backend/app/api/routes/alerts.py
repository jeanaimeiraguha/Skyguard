"""Alerts and zones.

Acknowledge, escalate and dismiss are the three decisions an Operator can take.
Each writes an append-only record of who decided what, when, and why, and each
is broadcast to every connected dashboard so a second operator sees that the
alert has been handled rather than working it a second time.
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.api.deps import require
from app.core.permissions import Permission
from app.db.session import get_db
from app.models.enums import (
    AlertActionKind,
    AlertSeverity,
    AlertState,
    ZoneKind,
)
from app.models.identity import User
from app.schemas.common import Page
from app.services import alerts as alert_service
from app.services import zones as zone_service
from app.ws.hub import hub

router = APIRouter(tags=["alerts"])


# --------------------------------------------------------------------------
# Schemas
# --------------------------------------------------------------------------
class AlertActionRequest(BaseModel):
    note: str | None = Field(default=None, max_length=1000)


class ZoneCreate(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    kind: ZoneKind
    # Length and shape are checked by zone_service.validate_polygon, which is
    # also what the drawing tool and the import path go through. Repeating the
    # rule here as a Field constraint would answer "2 corners" with Pydantic's
    # generic validation error instead of "A zone needs at least 3 corners",
    # which is the message the operator needs to see.
    polygon: list[list[float]]
    severity: AlertSeverity = AlertSeverity.MEDIUM
    watch_classes: list[str] = Field(default_factory=list)
    description: str | None = Field(default=None, max_length=2000)


class ZoneUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=120)
    kind: ZoneKind | None = None
    polygon: list[list[float]] | None = None
    severity: AlertSeverity | None = None
    watch_classes: list[str] | None = None
    description: str | None = Field(default=None, max_length=2000)
    is_active: bool | None = None


# --------------------------------------------------------------------------
# Alerts
# --------------------------------------------------------------------------
@router.get("/alerts", summary="The alert feed")
def list_alerts(
    state: AlertState | None = Query(None),
    severity: AlertSeverity | None = Query(None),
    mission_id: int | None = Query(None),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
    _: User = Depends(require(Permission.ALERT_READ)),
) -> dict:
    rows, total = alert_service.list_alerts(
        db, state=state, severity=severity, mission_id=mission_id, limit=limit, offset=offset
    )
    return {
        "items": [alert_service.alert_to_dict(a) for a in rows],
        "total": total,
        "limit": limit,
        "offset": offset,
        "open_count": alert_service.list_alerts(db, state=AlertState.OPEN, limit=1)[1],
    }


@router.get("/alerts/{alert_id}", summary="One alert with its decision history")
def get_alert(
    alert_id: int,
    db: Session = Depends(get_db),
    _: User = Depends(require(Permission.ALERT_READ)),
) -> dict:
    try:
        alert = alert_service.get_alert(db, alert_id)
    except alert_service.AlertError as exc:
        raise HTTPException(status_code=exc.status, detail=exc.message) from exc
    return alert_service.alert_to_dict(alert, include_history=True)


async def _act(
    db: Session,
    *,
    alert_id: int,
    kind: AlertActionKind,
    note: str | None,
    actor: User,
    request: Request,
) -> dict:
    try:
        alert = alert_service.get_alert(db, alert_id)
        action = alert_service.act_on_alert(
            db, alert=alert, kind=kind, actor=actor, note=note, request=request
        )
    except alert_service.AlertError as exc:
        raise HTTPException(status_code=exc.status, detail=exc.message) from exc

    payload = alert_service.alert_to_dict(alert, include_history=True)
    await hub.publish(
        "alerts",
        {
            "event": "alert_actioned",
            "alert_id": alert.id,
            "action": str(kind),
            "state": str(alert.state),
            "by": actor.email,
            "alert": payload,
        },
    )
    return {
        "alert": payload,
        "action": action.to_dict(),
        "message": (
            f"Alert #{alert.id} {kind.value.lower()}d by {actor.full_name}."
        ),
    }


@router.post("/alerts/{alert_id}/acknowledge", summary="Acknowledge an alert")
async def acknowledge_alert(
    alert_id: int,
    payload: AlertActionRequest,
    request: Request,
    db: Session = Depends(get_db),
    actor: User = Depends(require(Permission.ALERT_ACTION)),
) -> dict:
    return await _act(
        db,
        alert_id=alert_id,
        kind=AlertActionKind.ACKNOWLEDGE,
        note=payload.note,
        actor=actor,
        request=request,
    )


@router.post("/alerts/{alert_id}/escalate", summary="Escalate an alert")
async def escalate_alert(
    alert_id: int,
    payload: AlertActionRequest,
    request: Request,
    db: Session = Depends(get_db),
    actor: User = Depends(require(Permission.ALERT_ACTION)),
) -> dict:
    return await _act(
        db,
        alert_id=alert_id,
        kind=AlertActionKind.ESCALATE,
        note=payload.note,
        actor=actor,
        request=request,
    )


@router.post("/alerts/{alert_id}/dismiss", summary="Dismiss an alert as a false alarm")
async def dismiss_alert(
    alert_id: int,
    payload: AlertActionRequest,
    request: Request,
    db: Session = Depends(get_db),
    actor: User = Depends(require(Permission.ALERT_ACTION)),
) -> dict:
    return await _act(
        db,
        alert_id=alert_id,
        kind=AlertActionKind.DISMISS,
        note=payload.note,
        actor=actor,
        request=request,
    )


# --------------------------------------------------------------------------
# Zones
# --------------------------------------------------------------------------
@router.get("/zones", summary="Zones drawn on the map")
def list_zones(
    active_only: bool = Query(False),
    db: Session = Depends(get_db),
    _: User = Depends(require(Permission.ZONE_READ)),
) -> dict:
    rows, total = zone_service.list_zones(db, active_only=active_only)
    return {"items": [zone_service.zone_to_dict(z) for z in rows], "total": total}


@router.post("/zones", status_code=status.HTTP_201_CREATED, summary="Draw a zone")
def create_zone(
    payload: ZoneCreate,
    request: Request,
    db: Session = Depends(get_db),
    actor: User = Depends(require(Permission.ZONE_MANAGE)),
) -> dict:
    try:
        zone = zone_service.create_zone(
            db,
            name=payload.name,
            kind=payload.kind,
            polygon=payload.polygon,
            severity=payload.severity,
            watch_classes=payload.watch_classes,
            description=payload.description,
            actor=actor,
            request=request,
        )
    except zone_service.ZoneError as exc:
        raise HTTPException(status_code=exc.status, detail=exc.message) from exc
    return zone_service.zone_to_dict(zone)


@router.patch("/zones/{zone_id}", summary="Change a zone")
def update_zone(
    zone_id: int,
    payload: ZoneUpdate,
    request: Request,
    db: Session = Depends(get_db),
    actor: User = Depends(require(Permission.ZONE_MANAGE)),
) -> dict:
    try:
        zone = zone_service.get_zone(db, zone_id)
        zone = zone_service.update_zone(
            db,
            zone=zone,
            name=payload.name,
            kind=payload.kind,
            polygon=payload.polygon,
            severity=payload.severity,
            watch_classes=payload.watch_classes,
            description=payload.description,
            is_active=payload.is_active,
            actor=actor,
            request=request,
        )
    except zone_service.ZoneError as exc:
        raise HTTPException(status_code=exc.status, detail=exc.message) from exc
    return zone_service.zone_to_dict(zone)


@router.delete("/zones/{zone_id}", summary="Deactivate a zone (history is kept)")
def deactivate_zone(
    zone_id: int,
    request: Request,
    db: Session = Depends(get_db),
    actor: User = Depends(require(Permission.ZONE_MANAGE)),
) -> dict:
    try:
        zone = zone_service.get_zone(db, zone_id)
        zone = zone_service.deactivate_zone(db, zone=zone, actor=actor, request=request)
    except zone_service.ZoneError as exc:
        raise HTTPException(status_code=exc.status, detail=exc.message) from exc
    return {
        "zone": zone_service.zone_to_dict(zone),
        "message": (
            f"Zone \"{zone.name}\" is switched off. It is kept, not deleted, so past "
            f"alerts still name the zone that raised them."
        ),
    }
