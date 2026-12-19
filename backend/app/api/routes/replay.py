"""Replay and reports: play a past mission back, and export it as a PDF.

Replay is read-only. It reads what was recorded and nothing else: if the link
dropped for twenty seconds the track has a twenty-second hole in it, and the
hole is reported rather than smoothed over. Viewing a replay is itself written
to the audit log, because "who viewed what" is one of the things the audit log
is required to answer.
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status
from sqlalchemy.orm import Session

from app.api.deps import require
from app.core.permissions import Permission
from app.db.session import get_db
from app.models.enums import AuditAction
from app.models.identity import User
from app.services import audit
from app.services import missions as mission_service
from app.services import replay as replay_service
from app.services import reports as report_service

router = APIRouter(tags=["replay"])


@router.get("/replay", summary="Missions that can be replayed")
def list_replays(
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
    _: User = Depends(require(Permission.REPLAY_READ)),
) -> dict[str, object]:
    items = replay_service.list_replayable(db, limit=limit, offset=offset)
    return {"items": items, "limit": limit, "offset": offset}


def _load(db: Session, mission_id: int):
    try:
        return mission_service.get_mission(db, mission_id)
    except mission_service.MissionError as exc:
        raise HTTPException(status_code=exc.status, detail=exc.message) from exc


def _build(db: Session, mission):
    try:
        return replay_service.build_replay(db, mission=mission)
    except replay_service.ReplayError as exc:
        raise HTTPException(status_code=exc.status, detail=exc.message) from exc


@router.get("/missions/{mission_id}/replay", summary="Replay one mission")
def get_replay(
    mission_id: int,
    request: Request,
    db: Session = Depends(get_db),
    actor: User = Depends(require(Permission.REPLAY_READ)),
) -> dict[str, object]:
    mission = _load(db, mission_id)
    payload = _build(db, mission)
    audit.record(
        db,
        action=AuditAction.VIEWED_MISSION,
        summary=f'{actor.email} opened the replay of mission "{mission.name}"',
        actor=actor,
        subject_type="mission",
        subject_id=mission.id,
        request=request,
        detail={"is_simulated": payload["is_simulated"]},
    )
    db.commit()
    return payload


@router.get(
    "/missions/{mission_id}/report",
    summary="Export a mission report as PDF",
    response_class=Response,
    responses={200: {"content": {"application/pdf": {}}}},
)
def export_report(
    mission_id: int,
    request: Request,
    db: Session = Depends(get_db),
    actor: User = Depends(require(Permission.REPORT_EXPORT)),
) -> Response:
    mission = _load(db, mission_id)
    payload = _build(db, mission)
    try:
        pdf = report_service.build_mission_report(payload, exported_by=actor.full_name)
    except report_service.ReportUnavailable as exc:
        # Honest failure: say the export could not be produced and why, rather
        # than returning an empty or half-written file.
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc

    audit.record(
        db,
        action=AuditAction.REPORT_EXPORTED,
        summary=f'{actor.email} exported the PDF report for mission "{mission.name}"',
        actor=actor,
        subject_type="mission",
        subject_id=mission.id,
        request=request,
        detail={
            "bytes": len(pdf),
            "is_simulated": payload["is_simulated"],
            "detections": payload["summary"]["detections"],
            "alerts": payload["summary"]["alerts"],
        },
    )
    db.commit()

    safe = "".join(c if c.isalnum() or c in "-_" else "-" for c in mission.name)[:60]
    return Response(
        content=pdf,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="mission-{mission.id}-{safe}.pdf"'
        },
    )
