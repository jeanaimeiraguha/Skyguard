"""Missions: create, assign, pre-flight, start, pause, stop, and flight logs.

Starting a mission is the most safety-critical route in the application. It
requires, in this order: the ``mission:control`` permission, an explicit
operator confirmation, all pre-flight checks passing, the route accepted by the
autopilot, and the start command acknowledged by the drone. A failure at any
step leaves the mission un-started and says which step failed.
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import require
from app.core.permissions import Permission
from app.db.session import get_db
from app.models.enums import CommandKind, MissionState
from app.models.fleet import FlightLog, Mission
from app.models.identity import User
from app.schemas.common import Page
from app.schemas.fleet import (
    AssignDroneRequest,
    CommandRequest,
    FlightLogRead,
    MissionCreate,
    MissionRead,
    StartMissionRequest,
)
from app.services import commands as command_service
from app.services import drones as drone_service
from app.services import missions as mission_service
from app.services.drone_link import manager
from app.ws.hub import hub

router = APIRouter(prefix="/missions", tags=["missions"])


def _fail(exc) -> HTTPException:
    return HTTPException(
        status_code=exc.status,
        detail=exc.message if not getattr(exc, "detail", None) else
        {"message": exc.message, **(exc.detail if isinstance(exc.detail, dict) else {})},
    )


@router.get("", response_model=Page[MissionRead], summary="List missions")
def list_missions(
    state: MissionState | None = Query(None),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
    _: User = Depends(require(Permission.MISSION_READ)),
) -> Page[MissionRead]:
    rows, total = mission_service.list_missions(db, state=state, limit=limit, offset=offset)
    return Page[MissionRead](
        items=[MissionRead.model_validate(m) for m in rows],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.post(
    "", response_model=MissionRead, status_code=status.HTTP_201_CREATED, summary="Create a mission"
)
def create_mission(
    payload: MissionCreate,
    request: Request,
    db: Session = Depends(get_db),
    actor: User = Depends(require(Permission.MISSION_CREATE)),
) -> MissionRead:
    try:
        mission = mission_service.create_mission(
            db,
            name=payload.name,
            kind=payload.kind,
            route=[w.model_dump() for w in payload.route],
            drone_id=payload.drone_id,
            cruise_speed_mps=payload.cruise_speed_mps,
            area_of_interest=payload.area_of_interest,
            notes=payload.notes,
            actor=actor,
            request=request,
        )
    except (mission_service.MissionError, drone_service.DroneError) as exc:
        raise _fail(exc) from exc
    return MissionRead.model_validate(mission)


@router.get("/{mission_id}", response_model=MissionRead, summary="One mission")
def get_mission(
    mission_id: int,
    db: Session = Depends(get_db),
    _: User = Depends(require(Permission.MISSION_READ)),
) -> MissionRead:
    try:
        return MissionRead.model_validate(mission_service.get_mission(db, mission_id))
    except mission_service.MissionError as exc:
        raise _fail(exc) from exc


@router.post("/{mission_id}/drone", response_model=MissionRead, summary="Assign a drone")
def assign_drone(
    mission_id: int,
    payload: AssignDroneRequest,
    request: Request,
    db: Session = Depends(get_db),
    actor: User = Depends(require(Permission.MISSION_CREATE)),
) -> MissionRead:
    try:
        mission = mission_service.get_mission(db, mission_id)
        mission = mission_service.assign_drone(
            db, mission=mission, drone_id=payload.drone_id, actor=actor, request=request
        )
    except (mission_service.MissionError, drone_service.DroneError) as exc:
        raise _fail(exc) from exc
    return MissionRead.model_validate(mission)


@router.get("/{mission_id}/preflight", summary="Run the pre-flight checks and show each result")
def preflight(
    mission_id: int,
    db: Session = Depends(get_db),
    actor: User = Depends(require(Permission.MISSION_READ)),
) -> dict:
    try:
        mission = mission_service.get_mission(db, mission_id)
    except mission_service.MissionError as exc:
        raise _fail(exc) from exc
    return mission_service.preflight_report(db, mission=mission, pilot=actor)


@router.post("/{mission_id}/start", summary="Start a mission (confirmation required)")
async def start_mission(
    mission_id: int,
    payload: StartMissionRequest,
    request: Request,
    db: Session = Depends(get_db),
    actor: User = Depends(require(Permission.MISSION_CONTROL, Permission.DRONE_COMMAND)),
) -> dict:
    try:
        mission = mission_service.get_mission(db, mission_id)
    except mission_service.MissionError as exc:
        raise _fail(exc) from exc

    if mission.state in (MissionState.ACTIVE, MissionState.PAUSED):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Mission \"{mission.name}\" is already running.",
        )
    if mission.drone_id is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Assign a drone to this mission before starting it.",
        )

    drone = drone_service.get_drone(db, mission.drone_id)

    # 1. Pre-flight. Checked before confirmation is even considered, so the
    #    operator is never asked to confirm a flight that cannot legally start.
    report = mission_service.preflight_report(db, mission=mission, pilot=actor)
    from app.models.enums import AuditAction
    from app.services import audit

    audit.record(
        db,
        action=AuditAction.MISSION_PREFLIGHT,
        summary=(
            f"Pre-flight for \"{mission.name}\": "
            + ("all checks passed" if report["all_passed"] else
               f"FAILED - {', '.join(report['failed_checks'])}")
        ),
        actor=actor,
        subject_type="mission",
        subject_id=mission.id,
        success=report["all_passed"],
        request=request,
        detail=report,
    )
    db.commit()

    if not report["all_passed"]:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "message": report["blocking_reason"],
                "failed_checks": report["failed_checks"],
                "checks": report["checks"],
            },
        )

    # 2. Upload the route, then 3. send START_MISSION - both must be acknowledged.
    waypoints = mission_service.route_waypoints(mission)
    upload = await manager.upload_route(mission.drone_id, waypoints)
    if not upload.accepted:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail={
                "message": f"The route could not be uploaded to {drone.name}. {upload.detail}",
                "stage": "route_upload",
                "state": str(upload.state),
            },
        )

    try:
        command, result = await command_service.issue_command(
            db,
            manager=manager,
            drone=drone,
            kind=CommandKind.START_MISSION,
            actor=actor,
            confirmed=payload.confirmed,
            mission=mission,
            real_aircraft_phrase=payload.real_aircraft_phrase,
            request=request,
        )
    except command_service.CommandError as exc:
        raise _fail(exc) from exc

    if not result.accepted:
        return {
            "started": False,
            "mission": MissionRead.model_validate(mission).model_dump(mode="json"),
            "command": command_service.command_response(command, result, drone),
            "message": (
                f"The mission was NOT started: {drone.name} did not acknowledge the "
                f"start command. {result.detail}"
            ),
        }

    mission = mission_service.mark_started(db, mission=mission, pilot=actor, request=request)
    link = manager.link(mission.drone_id)
    if link is not None:
        link.reset_flight_totals(drone.battery_percent)

    await hub.publish(
        "missions",
        {
            "event": "mission_started",
            "mission_id": mission.id,
            "mission_name": mission.name,
            "drone_id": drone.id,
            "drone_name": drone.name,
            "is_simulated": drone.is_simulated,
        },
    )
    return {
        "started": True,
        "mission": MissionRead.model_validate(mission).model_dump(mode="json"),
        "command": command_service.command_response(command, result, drone),
        "preflight": report,
        "message": f"Mission \"{mission.name}\" started with {drone.name}.",
    }


@router.post("/{mission_id}/commands", summary="Send a flight command (confirmation required)")
async def send_mission_command(
    mission_id: int,
    payload: CommandRequest,
    request: Request,
    db: Session = Depends(get_db),
    actor: User = Depends(require(Permission.DRONE_COMMAND)),
) -> dict:
    try:
        mission = mission_service.get_mission(db, mission_id)
    except mission_service.MissionError as exc:
        raise _fail(exc) from exc
    if mission.drone_id is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail="This mission has no drone assigned."
        )
    drone = drone_service.get_drone(db, mission.drone_id)

    parameters = {"altitude_m": payload.altitude_m} if payload.altitude_m else None
    try:
        command, result = await command_service.issue_command(
            db,
            manager=manager,
            drone=drone,
            kind=payload.kind,
            actor=actor,
            confirmed=payload.confirmed,
            mission=mission,
            parameters=parameters,
            real_aircraft_phrase=payload.real_aircraft_phrase,
            request=request,
        )
    except command_service.CommandError as exc:
        raise _fail(exc) from exc

    # Mission bookkeeping follows the drone's answer, never the request.
    if result.accepted:
        if payload.kind is CommandKind.PAUSE_MISSION:
            mission.state = MissionState.PAUSED
            db.commit()
        elif payload.kind is CommandKind.RESUME_MISSION:
            mission.state = MissionState.ACTIVE
            db.commit()
        elif payload.kind is CommandKind.RETURN_TO_LAUNCH:
            await hub.publish(
                "missions",
                {
                    "event": "returning_to_launch",
                    "mission_id": mission.id,
                    "drone_id": drone.id,
                    "drone_name": drone.name,
                    "is_simulated": drone.is_simulated,
                },
            )

    return {
        "command": command_service.command_response(command, result, drone),
        "mission_state": str(mission.state),
    }


@router.post("/{mission_id}/stop", summary="End a mission and write its flight log")
async def stop_mission(
    mission_id: int,
    payload: StartMissionRequest,
    request: Request,
    db: Session = Depends(get_db),
    actor: User = Depends(require(Permission.MISSION_CONTROL)),
) -> dict:
    try:
        mission = mission_service.get_mission(db, mission_id)
    except mission_service.MissionError as exc:
        raise _fail(exc) from exc

    if not payload.confirmed:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "message": f"Stop mission \"{mission.name}\"? Confirm to proceed.",
                "requires_confirmation": True,
            },
        )

    link = manager.link(mission.drone_id) if mission.drone_id else None
    flight_log = mission_service.finish_mission(
        db,
        mission=mission,
        actor=actor,
        outcome="COMPLETED",
        request=request,
        distance_m=link.distance_m if link else None,
        max_altitude_m=link.max_altitude_m if link else None,
    )

    await hub.publish(
        "missions",
        {
            "event": "mission_ended",
            "mission_id": mission.id,
            "mission_name": mission.name,
            "outcome": "COMPLETED",
        },
    )
    return {
        "mission": MissionRead.model_validate(mission).model_dump(mode="json"),
        "flight_log": (
            FlightLogRead.model_validate(flight_log).model_dump(mode="json")
            if flight_log
            else None
        ),
        "message": f"Mission \"{mission.name}\" ended.",
    }


@router.get(
    "/{mission_id}/flight-log", response_model=FlightLogRead, summary="The mission's flight log"
)
def mission_flight_log(
    mission_id: int,
    db: Session = Depends(get_db),
    _: User = Depends(require(Permission.MISSION_READ)),
) -> FlightLogRead:
    log = db.scalar(select(FlightLog).where(FlightLog.mission_id == mission_id))
    if log is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="This mission has no flight log; it may not have been started or ended yet.",
        )
    return FlightLogRead.model_validate(log)
