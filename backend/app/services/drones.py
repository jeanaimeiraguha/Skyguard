"""The drone registry, and deciding which drones may be assigned a mission.

The availability rules exist in one function, ``assignment_availability``, so the
"Assign drone" list and the pre-flight check cannot disagree with each other. A
drone that the list greys out is refused by the server for the same stated
reason, which is what stops the UI from being the only thing enforcing the rule.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any

from fastapi import Request
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.base import utcnow
from app.models.enums import (
    AuditAction,
    AutopilotType,
    ConnectionKind,
    DroneAvailability,
    LinkState,
    MissionState,
)
from app.models.fleet import Drone, Mission
from app.models.identity import User
from app.services import audit


class DroneError(Exception):
    def __init__(self, message: str, *, status: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status = status


# --------------------------------------------------------------------------
# Link state
# --------------------------------------------------------------------------
def effective_link_state(
    drone: Drone, *, now: datetime | None = None, timeout: float | None = None
) -> LinkState:
    """Link state computed from the heartbeat, not merely read from the row.

    The stored value can be stale - the process may have restarted, or the
    watchdog may not have ticked yet - so anything that gates a flight recomputes
    it from ``last_heartbeat_at``.
    """
    if drone.last_heartbeat_at is None:
        return LinkState.NEVER_CONNECTED
    limit = timeout if timeout is not None else settings.heartbeat_timeout_seconds
    elapsed = ((now or utcnow()) - drone.last_heartbeat_at).total_seconds()
    return LinkState.ONLINE if elapsed <= limit else LinkState.OFFLINE


def seconds_since_heartbeat(drone: Drone, *, now: datetime | None = None) -> float | None:
    if drone.last_heartbeat_at is None:
        return None
    return ((now or utcnow()) - drone.last_heartbeat_at).total_seconds()


# --------------------------------------------------------------------------
# Availability for assignment
# --------------------------------------------------------------------------
def active_mission_for(db: Session, drone_id: int, *, exclude_mission_id: int | None = None) -> Mission | None:
    query = select(Mission).where(
        Mission.drone_id == drone_id,
        Mission.state.in_([MissionState.ACTIVE, MissionState.PAUSED, MissionState.READY]),
    )
    if exclude_mission_id is not None:
        query = query.where(Mission.id != exclude_mission_id)
    return db.scalar(query)


def assignment_availability(
    db: Session,
    drone: Drone,
    *,
    now: datetime | None = None,
    exclude_mission_id: int | None = None,
) -> tuple[DroneAvailability, str]:
    """Can this drone be given a mission, and if not, why not?

    Returns the reason in plain language, because that exact string is what the
    operator sees next to the greyed-out drone.
    """
    moment = now or utcnow()
    link = effective_link_state(drone, now=moment)

    if drone.in_maintenance:
        note = f": {drone.maintenance_note}" if drone.maintenance_note else ""
        return (
            DroneAvailability.IN_MAINTENANCE,
            f"In maintenance{note}",
        )

    if link is LinkState.NEVER_CONNECTED:
        return (
            DroneAvailability.NEVER_CONNECTED,
            "Never connected - this drone has not reported in since it was registered",
        )

    if link is LinkState.OFFLINE:
        last_seen = drone.last_heartbeat_at
        stamp = last_seen.strftime("%H:%M") if last_seen else "unknown"
        return (DroneAvailability.OFFLINE, f"Offline, last seen {stamp}")

    battery = drone.battery_percent
    if battery is not None and battery < settings.min_takeoff_battery_percent:
        return (
            DroneAvailability.BATTERY_TOO_LOW,
            f"Battery {battery:.0f}% - below the {settings.min_takeoff_battery_percent}% "
            f"minimum for take-off",
        )

    conflicting = active_mission_for(db, drone.id, exclude_mission_id=exclude_mission_id)
    if conflicting is not None:
        return (
            DroneAvailability.ON_ANOTHER_MISSION,
            f"Already assigned to mission \"{conflicting.name}\" ({conflicting.state.value.lower()})",
        )

    return (DroneAvailability.AVAILABLE, "Available")


def describe_for_assignment(
    db: Session, drone: Drone, *, now: datetime | None = None, exclude_mission_id: int | None = None
) -> dict[str, Any]:
    """One row of the 'Assign drone' list."""
    availability, reason = assignment_availability(
        db, drone, now=now, exclude_mission_id=exclude_mission_id
    )
    return {
        "id": drone.id,
        "name": drone.name,
        "autopilot_type": str(drone.autopilot_type),
        "connection_kind": str(drone.connection_kind),
        "is_simulated": drone.is_simulated,
        "link_label": "Simulation" if drone.is_simulated else "REAL AIRCRAFT",
        "link_state": str(effective_link_state(drone, now=now)),
        "seconds_since_heartbeat": (
            round(s, 1) if (s := seconds_since_heartbeat(drone, now=now)) is not None else None
        ),
        "battery_percent": drone.battery_percent,
        "signal_percent": drone.signal_percent,
        "gps_fix_type": str(drone.gps_fix_type) if drone.gps_fix_type else None,
        "satellites": drone.satellites,
        "flight_mode": drone.flight_mode,
        "armed": drone.armed,
        "in_maintenance": drone.in_maintenance,
        "availability": str(availability),
        "selectable": availability.can_be_assigned,
        "reason": reason,
    }


# --------------------------------------------------------------------------
# Registry operations
# --------------------------------------------------------------------------
def list_drones(db: Session, *, limit: int = 100, offset: int = 0) -> tuple[list[Drone], int]:
    total = db.scalar(select(func.count()).select_from(Drone)) or 0
    rows = list(db.scalars(select(Drone).order_by(Drone.name).limit(limit).offset(offset)))
    return rows, total


def get_drone(db: Session, drone_id: int) -> Drone:
    drone = db.get(Drone, drone_id)
    if drone is None:
        raise DroneError("No such drone.", status=404)
    return drone


def register_drone(
    db: Session,
    *,
    name: str,
    autopilot_type: AutopilotType,
    connection_kind: ConnectionKind,
    connection_uri: str,
    home_latitude: float | None,
    home_longitude: float | None,
    actor: User,
    request: Request | None = None,
    notes: str | None = None,
) -> Drone:
    cleaned = name.strip()
    if db.scalar(select(Drone.id).where(Drone.name == cleaned)) is not None:
        raise DroneError("A drone with that name is already registered.", status=409)

    # Simulated unless the drone is explicitly a real autopilot on a real
    # transport. Defaulting this way means a mistake produces a simulation that
    # is labelled as one, never a simulation presented as a real aircraft.
    is_simulated = (
        connection_kind is ConnectionKind.SIMULATOR
        or autopilot_type is AutopilotType.SIMULATOR
        or _looks_like_sitl(connection_uri)
    )

    drone = Drone(
        name=cleaned,
        autopilot_type=autopilot_type,
        connection_kind=connection_kind,
        connection_uri=connection_uri.strip(),
        is_simulated=is_simulated,
        link_state=LinkState.NEVER_CONNECTED,
        home_latitude=home_latitude,
        home_longitude=home_longitude,
        maintenance_note=notes,
        registered_by_user_id=actor.id,
    )
    db.add(drone)
    db.flush()

    audit.record(
        db,
        action=AuditAction.DRONE_REGISTERED,
        summary=(
            f"{actor.email} registered drone {drone.name} "
            f"({autopilot_type}, {connection_kind})"
            f"{' [Simulation]' if is_simulated else ' [REAL AIRCRAFT]'}"
        ),
        actor=actor,
        subject_type="drone",
        subject_id=drone.id,
        request=request,
        detail={
            "name": drone.name,
            "autopilot_type": str(autopilot_type),
            "connection_kind": str(connection_kind),
            "connection_uri": drone.connection_uri,
            "is_simulated": is_simulated,
        },
    )
    db.commit()
    return drone


def _looks_like_sitl(uri: str) -> bool:
    """SITL runs the real autopilot software against a virtual airframe.

    It speaks real MAVLink, so it uses the real adapter - but nothing it reports
    comes from a real aircraft, so it is still labelled Simulation.
    """
    lowered = uri.lower()
    return any(token in lowered for token in ("sitl", "127.0.0.1", "localhost", "host.docker.internal"))


def set_maintenance(
    db: Session,
    *,
    drone: Drone,
    in_maintenance: bool,
    note: str | None,
    actor: User,
    request: Request | None = None,
) -> Drone:
    if in_maintenance:
        active = active_mission_for(db, drone.id)
        if active is not None and active.state in (MissionState.ACTIVE, MissionState.PAUSED):
            raise DroneError(
                f"{drone.name} is flying mission \"{active.name}\". End the mission "
                f"before putting the drone into maintenance.",
                status=409,
            )

    drone.in_maintenance = in_maintenance
    drone.maintenance_note = note if in_maintenance else None
    audit.record(
        db,
        action=AuditAction.DRONE_UPDATED,
        summary=(
            f"{actor.email} {'placed' if in_maintenance else 'released'} {drone.name} "
            f"{'into' if in_maintenance else 'from'} maintenance"
            + (f": {note}" if in_maintenance and note else "")
        ),
        actor=actor,
        subject_type="drone",
        subject_id=drone.id,
        request=request,
        detail={"in_maintenance": in_maintenance, "note": note},
    )
    db.commit()
    return drone
