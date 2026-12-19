"""Drone registry, live status, link control and simulator fault injection."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from sqlalchemy.orm import Session

from app.api.deps import require
from app.core.permissions import Permission
from app.db.session import get_db
from app.models.enums import AuditAction, FaultKind
from app.models.identity import User
from app.schemas.common import Message, Page
from app.schemas.fleet import DroneCreate, DroneRead, FaultRequest, MaintenanceUpdate
from app.services import audit
from app.services import drones as drone_service
from app.services.drone_link import manager
from app.adapters.simulator import SimulatorAdapter

router = APIRouter(prefix="/drones", tags=["drones"])


def _read(drone) -> DroneRead:
    """Serialise a drone with its link state recomputed from the heartbeat."""
    payload = DroneRead.model_validate(drone)
    return payload.model_copy(
        update={"link_state": str(drone_service.effective_link_state(drone))}
    )


@router.get("", response_model=Page[DroneRead], summary="List registered drones")
def list_drones(
    limit: int = Query(100, ge=1, le=200),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
    _: User = Depends(require(Permission.DRONE_READ)),
) -> Page[DroneRead]:
    rows, total = drone_service.list_drones(db, limit=limit, offset=offset)
    return Page[DroneRead](
        items=[_read(d) for d in rows], total=total, limit=limit, offset=offset
    )


@router.get(
    "/assignable",
    summary="Drones for the 'Assign drone' list, with the reason each is or is not selectable",
)
def assignable_drones(
    mission_id: int | None = Query(None),
    db: Session = Depends(get_db),
    _: User = Depends(require(Permission.DRONE_READ)),
) -> list[dict]:
    rows, _total = drone_service.list_drones(db, limit=200)
    return [
        drone_service.describe_for_assignment(db, drone, exclude_mission_id=mission_id)
        for drone in rows
    ]


@router.post(
    "",
    response_model=DroneRead,
    status_code=status.HTTP_201_CREATED,
    summary="Register a drone (Admin only)",
)
def register_drone(
    payload: DroneCreate,
    request: Request,
    db: Session = Depends(get_db),
    actor: User = Depends(require(Permission.DRONE_REGISTER)),
) -> DroneRead:
    try:
        drone = drone_service.register_drone(
            db,
            name=payload.name,
            autopilot_type=payload.autopilot_type,
            connection_kind=payload.connection_kind,
            connection_uri=payload.connection_uri,
            home_latitude=payload.home_latitude,
            home_longitude=payload.home_longitude,
            notes=payload.notes,
            actor=actor,
            request=request,
        )
    except drone_service.DroneError as exc:
        raise HTTPException(status_code=exc.status, detail=exc.message) from exc
    return _read(drone)


@router.get("/{drone_id}", response_model=DroneRead, summary="One drone")
def get_drone(
    drone_id: int,
    db: Session = Depends(get_db),
    _: User = Depends(require(Permission.DRONE_READ)),
) -> DroneRead:
    try:
        return _read(drone_service.get_drone(db, drone_id))
    except drone_service.DroneError as exc:
        raise HTTPException(status_code=exc.status, detail=exc.message) from exc


@router.get("/{drone_id}/status", summary="Live link status and latest telemetry")
def drone_status(
    drone_id: int,
    db: Session = Depends(get_db),
    _: User = Depends(require(Permission.DRONE_READ)),
) -> dict:
    try:
        drone = drone_service.get_drone(db, drone_id)
    except drone_service.DroneError as exc:
        raise HTTPException(status_code=exc.status, detail=exc.message) from exc

    live = manager.status(drone_id)
    return {
        "drone": _read(drone).model_dump(mode="json"),
        "link": live,
        "connected": live is not None,
        "is_simulated": drone.is_simulated,
        "link_label": "Simulation" if drone.is_simulated else "REAL AIRCRAFT",
    }


@router.patch(
    "/{drone_id}/maintenance", response_model=DroneRead, summary="Flag or clear maintenance"
)
def set_maintenance(
    drone_id: int,
    payload: MaintenanceUpdate,
    request: Request,
    db: Session = Depends(get_db),
    actor: User = Depends(require(Permission.DRONE_REGISTER)),
) -> DroneRead:
    try:
        drone = drone_service.get_drone(db, drone_id)
        drone = drone_service.set_maintenance(
            db,
            drone=drone,
            in_maintenance=payload.in_maintenance,
            note=payload.note,
            actor=actor,
            request=request,
        )
    except drone_service.DroneError as exc:
        raise HTTPException(status_code=exc.status, detail=exc.message) from exc
    return _read(drone)


# --------------------------------------------------------------------------
# Link control
# --------------------------------------------------------------------------
@router.post("/{drone_id}/connect", summary="Open the link to a drone (power it on)")
async def connect_drone(
    drone_id: int,
    request: Request,
    db: Session = Depends(get_db),
    actor: User = Depends(require(Permission.DRONE_COMMAND)),
) -> dict:
    try:
        drone = drone_service.get_drone(db, drone_id)
    except drone_service.DroneError as exc:
        raise HTTPException(status_code=exc.status, detail=exc.message) from exc

    try:
        adapter = await manager.connect(drone)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Could not open the link to {drone.name}: {exc}",
        ) from exc

    await manager.check_links()
    return {
        "detail": f"Link open to {drone.name}.",
        "is_simulated": adapter.is_simulated,
        "link_label": adapter.link_label,
        "status": manager.status(drone_id),
    }


@router.post("/{drone_id}/disconnect", response_model=Message, summary="Close the link")
async def disconnect_drone(
    drone_id: int,
    db: Session = Depends(get_db),
    actor: User = Depends(require(Permission.DRONE_COMMAND)),
) -> Message:
    try:
        drone = drone_service.get_drone(db, drone_id)
    except drone_service.DroneError as exc:
        raise HTTPException(status_code=exc.status, detail=exc.message) from exc
    await manager.disconnect(drone_id, reason=f"closed by {actor.email}")
    return Message(detail=f"Link to {drone.name} closed.")


@router.post("/check-links", summary="Run the heartbeat watchdog once, now")
async def check_links(
    _: User = Depends(require(Permission.DRONE_READ)),
) -> dict:
    transitions = await manager.check_links()
    return {"transitions": transitions, "checked": manager.drone_ids}


# --------------------------------------------------------------------------
# Fault injection (simulated drones only)
# --------------------------------------------------------------------------
@router.post(
    "/{drone_id}/faults",
    summary="Inject a fault into a SIMULATED drone, for testing without hardware",
)
async def inject_fault(
    drone_id: int,
    payload: FaultRequest,
    request: Request,
    db: Session = Depends(get_db),
    actor: User = Depends(require(Permission.DRONE_COMMAND)),
) -> dict:
    try:
        drone = drone_service.get_drone(db, drone_id)
    except drone_service.DroneError as exc:
        raise HTTPException(status_code=exc.status, detail=exc.message) from exc

    adapter = manager.get(drone_id)
    if adapter is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"There is no open link to {drone.name}. Connect it first.",
        )
    if not isinstance(adapter, SimulatorAdapter):
        # Faults are a property of the fake drone. Refusing here means there is
        # no code path that can inject a fault into a real or SITL aircraft.
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                f"{drone.name} is not the built-in simulator, so faults cannot be "
                f"injected into it. To test a fault on a real MAVLink link, stop the "
                f"autopilot process or unplug the radio instead."
            ),
        )

    try:
        description = adapter.inject_fault(payload.fault, value=payload.value)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    audit.record(
        db,
        action=AuditAction.DRONE_FAULT_INJECTED,
        summary=f"{actor.email} injected fault {payload.fault} into {drone.name} [Simulation]",
        actor=actor,
        subject_type="drone",
        subject_id=drone_id,
        request=request,
        detail={
            "fault": str(payload.fault),
            "value": payload.value,
            "description": description,
            "is_simulated": True,
        },
    )
    db.commit()

    transitions = await manager.check_links()
    return {
        "detail": description,
        "fault": str(payload.fault),
        "is_simulated": True,
        "faults_active": adapter.faults.as_dict(),
        "transitions": transitions,
    }


@router.get("/{drone_id}/faults", summary="Which faults are currently injected")
def list_faults(
    drone_id: int,
    _: User = Depends(require(Permission.DRONE_READ)),
) -> dict:
    adapter = manager.get(drone_id)
    if not isinstance(adapter, SimulatorAdapter):
        return {"is_simulator": False, "faults": None}
    return {
        "is_simulator": True,
        "faults": adapter.faults.as_dict(),
        "any_active": adapter.faults.any_active,
        "available": [str(f) for f in FaultKind],
        "snapshot": adapter.snapshot(),
    }
