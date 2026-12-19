"""Missions: creation, assignment, pre-flight checks, start/stop and flight logs.

The pre-flight checks are the safety gate. ``run_preflight`` returns every check
with its own pass/fail and a plain-language reason, and ``start_mission``
refuses unless all of them pass - naming the ones that failed. The UI shows the
same list, but the UI is not what enforces it.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any

from fastapi import Request
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.adapters.base import Waypoint
from app.core.config import settings
from app.core.geo import route_length_metres
from app.db.base import utcnow
from app.models.enums import (
    AuditAction,
    DroneAvailability,
    GpsFixType,
    LinkState,
    MissionKind,
    MissionState,
    PreflightCheck,
)
from app.models.fleet import Drone, FlightLog, Mission, TelemetrySample
from app.models.identity import User
from app.services import audit
from app.services import drones as drone_service


class MissionError(Exception):
    def __init__(self, message: str, *, status: int = 400, detail: Any = None) -> None:
        super().__init__(message)
        self.message = message
        self.status = status
        self.detail = detail


@dataclass(frozen=True, slots=True)
class CheckResult:
    check: PreflightCheck
    passed: bool
    label: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "check": str(self.check),
            "passed": self.passed,
            "label": self.label,
            "detail": self.detail,
        }


CHECK_LABELS: dict[PreflightCheck, str] = {
    PreflightCheck.DRONE_ONLINE: "Drone online",
    PreflightCheck.BATTERY_SUFFICIENT: "Battery above safe level",
    PreflightCheck.GPS_FIX: "GPS fix acquired",
    PreflightCheck.ROUTE_LOADED: "Route loaded",
    PreflightCheck.DRONE_NOT_IN_MAINTENANCE: "Drone not in maintenance",
    PreflightCheck.DRONE_NOT_ON_ANOTHER_MISSION: "Drone not on another mission",
    PreflightCheck.PILOT_LICENCE_VALID: "Pilot licence valid",
}


# --------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------
def validate_route(route: list[dict[str, Any]]) -> list[Waypoint]:
    """Turn raw waypoint dicts into validated waypoints, or explain the problem."""
    if not route:
        raise MissionError("A mission needs at least one waypoint.")
    if len(route) > 200:
        raise MissionError("A route may contain at most 200 waypoints.")

    waypoints: list[Waypoint] = []
    for index, raw in enumerate(route):
        try:
            waypoint = Waypoint.from_dict(raw, seq=index)
        except (KeyError, TypeError, ValueError) as exc:
            raise MissionError(f"Waypoint {index + 1} is not valid: {exc}") from exc
        if not -90.0 <= waypoint.latitude <= 90.0:
            raise MissionError(f"Waypoint {index + 1}: latitude must be between -90 and 90.")
        if not -180.0 <= waypoint.longitude <= 180.0:
            raise MissionError(f"Waypoint {index + 1}: longitude must be between -180 and 180.")
        if not 0.0 < waypoint.altitude_m <= 500.0:
            raise MissionError(
                f"Waypoint {index + 1}: altitude must be above 0 and at most 500 m."
            )
        waypoints.append(waypoint)
    return [
        Waypoint(
            seq=i,
            latitude=w.latitude,
            longitude=w.longitude,
            altitude_m=w.altitude_m,
            hold_seconds=w.hold_seconds,
        )
        for i, w in enumerate(waypoints)
    ]


def route_waypoints(mission: Mission) -> list[Waypoint]:
    return [Waypoint.from_dict(raw, seq=i) for i, raw in enumerate(mission.route or [])]


def route_distance_metres(mission: Mission) -> float:
    points = [(w.latitude, w.longitude) for w in route_waypoints(mission)]
    return route_length_metres(points) if len(points) > 1 else 0.0


# --------------------------------------------------------------------------
# CRUD
# --------------------------------------------------------------------------
def get_mission(db: Session, mission_id: int) -> Mission:
    mission = db.get(Mission, mission_id)
    if mission is None:
        raise MissionError("No such mission.", status=404)
    return mission


def list_missions(
    db: Session, *, state: MissionState | None = None, limit: int = 50, offset: int = 0
) -> tuple[list[Mission], int]:
    conditions = [Mission.state == state] if state is not None else []
    total = db.scalar(select(func.count()).select_from(Mission).where(*conditions)) or 0
    rows = list(
        db.scalars(
            select(Mission)
            .where(*conditions)
            .order_by(Mission.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
    )
    return rows, total


def create_mission(
    db: Session,
    *,
    name: str,
    kind: MissionKind,
    route: list[dict[str, Any]],
    drone_id: int | None,
    cruise_speed_mps: float,
    area_of_interest: str | None,
    notes: str | None,
    actor: User,
    request: Request | None = None,
) -> Mission:
    waypoints = validate_route(route)

    drone: Drone | None = None
    if drone_id is not None:
        drone = drone_service.get_drone(db, drone_id)
        availability, reason = drone_service.assignment_availability(db, drone)
        if not availability.can_be_assigned:
            raise MissionError(
                f"{drone.name} cannot be assigned: {reason}.",
                status=409,
                detail={"availability": str(availability), "reason": reason},
            )

    mission = Mission(
        name=name.strip(),
        kind=kind,
        state=MissionState.READY if drone is not None else MissionState.DRAFT,
        drone_id=drone.id if drone else None,
        created_by_user_id=actor.id,
        route=[w.to_dict() for w in waypoints],
        cruise_speed_mps=cruise_speed_mps,
        area_of_interest=area_of_interest,
        notes=notes,
    )
    db.add(mission)
    db.flush()

    audit.record(
        db,
        action=AuditAction.MISSION_CREATED,
        summary=(
            f"{actor.email} created mission \"{mission.name}\" "
            f"({kind}, {len(waypoints)} waypoints"
            + (f", assigned to {drone.name}" if drone else ", no drone assigned")
            + ")"
        ),
        actor=actor,
        subject_type="mission",
        subject_id=mission.id,
        request=request,
        detail={
            "kind": str(kind),
            "waypoints": len(waypoints),
            "route_distance_m": round(route_distance_metres(mission), 1),
            "drone_id": drone.id if drone else None,
            "drone_name": drone.name if drone else None,
            "is_simulated": drone.is_simulated if drone else None,
        },
    )
    db.commit()
    return mission


def assign_drone(
    db: Session,
    *,
    mission: Mission,
    drone_id: int,
    actor: User,
    request: Request | None = None,
) -> Mission:
    if mission.state in (MissionState.ACTIVE, MissionState.PAUSED):
        raise MissionError(
            "This mission is already running. Stop it before changing the drone.", status=409
        )

    drone = drone_service.get_drone(db, drone_id)
    availability, reason = drone_service.assignment_availability(
        db, drone, exclude_mission_id=mission.id
    )
    if not availability.can_be_assigned:
        raise MissionError(
            f"{drone.name} cannot be assigned: {reason}.",
            status=409,
            detail={"availability": str(availability), "reason": reason},
        )

    mission.drone_id = drone.id
    mission.state = MissionState.READY
    audit.record(
        db,
        action=AuditAction.MISSION_CREATED,
        summary=f"{actor.email} assigned {drone.name} to mission \"{mission.name}\"",
        actor=actor,
        subject_type="mission",
        subject_id=mission.id,
        request=request,
        detail={"drone_id": drone.id, "drone_name": drone.name},
    )
    db.commit()
    return mission


# --------------------------------------------------------------------------
# Pre-flight
# --------------------------------------------------------------------------
def run_preflight(
    db: Session, *, mission: Mission, pilot: User, now: datetime | None = None
) -> list[CheckResult]:
    """Run every pre-flight check and report each one individually."""
    moment = now or utcnow()
    results: list[CheckResult] = []
    drone = db.get(Drone, mission.drone_id) if mission.drone_id else None

    def add(check: PreflightCheck, passed: bool, detail: str) -> None:
        results.append(CheckResult(check, passed, CHECK_LABELS[check], detail))

    # --- Drone online ---
    if drone is None:
        add(PreflightCheck.DRONE_ONLINE, False, "No drone is assigned to this mission.")
    else:
        link = drone_service.effective_link_state(drone, now=moment)
        elapsed = drone_service.seconds_since_heartbeat(drone, now=moment)
        if link is LinkState.ONLINE:
            add(
                PreflightCheck.DRONE_ONLINE,
                True,
                f"{drone.name} is online (heartbeat {elapsed:.1f}s ago).",
            )
        elif link is LinkState.NEVER_CONNECTED:
            add(
                PreflightCheck.DRONE_ONLINE,
                False,
                f"{drone.name} has never connected.",
            )
        else:
            stamp = (
                drone.last_heartbeat_at.strftime("%H:%M:%S")
                if drone.last_heartbeat_at
                else "unknown"
            )
            add(
                PreflightCheck.DRONE_ONLINE,
                False,
                f"{drone.name} is OFFLINE - last heartbeat at {stamp}"
                + (f", {elapsed:.0f}s ago." if elapsed is not None else "."),
            )

    # --- Battery ---
    minimum = settings.min_takeoff_battery_percent
    if drone is None or drone.battery_percent is None:
        add(
            PreflightCheck.BATTERY_SUFFICIENT,
            False,
            "Battery level is unknown - the drone has not reported it.",
        )
    elif drone.battery_percent < minimum:
        add(
            PreflightCheck.BATTERY_SUFFICIENT,
            False,
            f"Battery is {drone.battery_percent:.0f}%, below the {minimum}% minimum.",
        )
    else:
        add(
            PreflightCheck.BATTERY_SUFFICIENT,
            True,
            f"Battery is {drone.battery_percent:.0f}% (minimum {minimum}%).",
        )

    # --- GPS ---
    if drone is None or drone.gps_fix_type is None:
        add(PreflightCheck.GPS_FIX, False, "No GPS status has been reported.")
    elif not drone.gps_fix_type.is_usable_for_flight:
        add(
            PreflightCheck.GPS_FIX,
            False,
            f"GPS fix is {drone.gps_fix_type.value} with {drone.satellites or 0} satellites - "
            f"a 3D fix is required.",
        )
    else:
        add(
            PreflightCheck.GPS_FIX,
            True,
            f"GPS fix {drone.gps_fix_type.value} with {drone.satellites or 0} satellites.",
        )

    # --- Route ---
    waypoints = route_waypoints(mission)
    if not waypoints:
        add(PreflightCheck.ROUTE_LOADED, False, "No route has been loaded for this mission.")
    else:
        add(
            PreflightCheck.ROUTE_LOADED,
            True,
            f"{len(waypoints)} waypoints, {route_distance_metres(mission):.0f} m total.",
        )

    # --- Maintenance ---
    if drone is not None and drone.in_maintenance:
        note = f": {drone.maintenance_note}" if drone.maintenance_note else ""
        add(
            PreflightCheck.DRONE_NOT_IN_MAINTENANCE,
            False,
            f"{drone.name} is in maintenance{note}.",
        )
    else:
        add(
            PreflightCheck.DRONE_NOT_IN_MAINTENANCE,
            True,
            "Drone is not flagged for maintenance.",
        )

    # --- Already flying ---
    conflicting = (
        drone_service.active_mission_for(db, drone.id, exclude_mission_id=mission.id)
        if drone is not None
        else None
    )
    if conflicting is not None and conflicting.state in (
        MissionState.ACTIVE,
        MissionState.PAUSED,
    ):
        add(
            PreflightCheck.DRONE_NOT_ON_ANOTHER_MISSION,
            False,
            f"{drone.name} is already flying mission \"{conflicting.name}\".",
        )
    else:
        add(
            PreflightCheck.DRONE_NOT_ON_ANOTHER_MISSION,
            True,
            "Drone is not on another active mission.",
        )

    # --- Pilot licence ---
    if pilot.pilot_licence_is_valid:
        expiry = pilot.pilot_licence_expires_at
        add(
            PreflightCheck.PILOT_LICENCE_VALID,
            True,
            f"Licence {pilot.pilot_licence_number} valid until "
            f"{expiry:%Y-%m-%d}." if expiry else "Licence valid.",
        )
    elif pilot.pilot_licence_number is None:
        add(
            PreflightCheck.PILOT_LICENCE_VALID,
            False,
            f"No pilot licence is recorded for {pilot.full_name}.",
        )
    else:
        expiry = pilot.pilot_licence_expires_at
        add(
            PreflightCheck.PILOT_LICENCE_VALID,
            False,
            f"Pilot licence {pilot.pilot_licence_number} expired on "
            + (f"{expiry:%Y-%m-%d}." if expiry else "an unknown date."),
        )

    return results


def preflight_report(
    db: Session, *, mission: Mission, pilot: User, now: datetime | None = None
) -> dict[str, Any]:
    results = run_preflight(db, mission=mission, pilot=pilot, now=now)
    failed = [r for r in results if not r.passed]
    return {
        "mission_id": mission.id,
        "mission_name": mission.name,
        "all_passed": not failed,
        "checks": [r.to_dict() for r in results],
        "failed_checks": [str(r.check) for r in failed],
        "blocking_reason": (
            None
            if not failed
            else "Cannot start: " + "; ".join(f"{r.label} - {r.detail}" for r in failed)
        ),
    }


# --------------------------------------------------------------------------
# Lifecycle
# --------------------------------------------------------------------------
def mark_started(
    db: Session,
    *,
    mission: Mission,
    pilot: User,
    request: Request | None = None,
) -> Mission:
    mission.state = MissionState.ACTIVE
    mission.started_at = utcnow()
    mission.started_by_user_id = pilot.id
    mission.current_waypoint = 0
    drone = db.get(Drone, mission.drone_id) if mission.drone_id else None
    audit.record(
        db,
        action=AuditAction.MISSION_STARTED,
        summary=(
            f"{pilot.email} started mission \"{mission.name}\""
            + (f" with {drone.name}" if drone else "")
            + (" [Simulation]" if drone and drone.is_simulated else "")
        ),
        actor=pilot,
        subject_type="mission",
        subject_id=mission.id,
        request=request,
        detail={
            "drone_id": drone.id if drone else None,
            "drone_name": drone.name if drone else None,
            "is_simulated": drone.is_simulated if drone else None,
            "waypoints": len(mission.route or []),
        },
    )
    db.commit()
    return mission


def finish_mission(
    db: Session,
    *,
    mission: Mission,
    actor: User | None,
    outcome: str,
    request: Request | None = None,
    distance_m: float | None = None,
    max_altitude_m: float | None = None,
) -> FlightLog | None:
    """End a mission and write its flight log.

    Distance and altitude come from the link manager when it is running, and are
    recomputed from the stored telemetry otherwise, so a mission that ended after
    a restart still produces a log rather than a row of zeros.
    """
    if mission.started_at is None:
        mission.state = (
            MissionState.ABORTED if outcome != "COMPLETED" else MissionState.COMPLETED
        )
        mission.ended_at = utcnow()
        db.commit()
        return None

    ended = utcnow()
    mission.state = (
        MissionState.COMPLETED if outcome == "COMPLETED" else MissionState.ABORTED
    )
    mission.ended_at = ended

    drone = db.get(Drone, mission.drone_id) if mission.drone_id else None
    pilot = db.get(User, mission.started_by_user_id) if mission.started_by_user_id else None

    samples = list(
        db.scalars(
            select(TelemetrySample)
            .where(TelemetrySample.mission_id == mission.id)
            .order_by(TelemetrySample.recorded_at)
        )
    )
    computed_distance = distance_m
    if computed_distance is None:
        points = [(s.latitude, s.longitude) for s in samples]
        computed_distance = route_length_metres(points) if len(points) > 1 else 0.0
    computed_max_alt = max_altitude_m
    if computed_max_alt is None:
        computed_max_alt = max((s.relative_altitude_m for s in samples), default=0.0)

    duration = int((ended - mission.started_at).total_seconds())

    log = FlightLog(
        mission_id=mission.id,
        drone_id=mission.drone_id or 0,
        pilot_user_id=pilot.id if pilot else None,
        drone_name=drone.name if drone else "unknown",
        pilot_name=pilot.full_name if pilot else None,
        started_at=mission.started_at,
        ended_at=ended,
        duration_seconds=duration,
        distance_meters=round(computed_distance, 1),
        max_altitude_m=round(computed_max_alt, 1),
        start_battery_percent=samples[0].battery_percent if samples else None,
        end_battery_percent=samples[-1].battery_percent if samples else None,
        waypoints_reached=mission.current_waypoint,
        outcome=outcome,
        is_simulated=drone.is_simulated if drone else True,
    )
    db.add(log)

    if drone is not None:
        drone.total_flight_seconds += duration
        drone.total_flights += 1

    audit.record(
        db,
        action=(
            AuditAction.MISSION_COMPLETED
            if outcome == "COMPLETED"
            else AuditAction.MISSION_STOPPED
        ),
        summary=(
            f"Mission \"{mission.name}\" {outcome.lower()} after {duration}s, "
            f"{computed_distance:.0f} m flown, max altitude {computed_max_alt:.0f} m"
            + (" [Simulation]" if log.is_simulated else "")
        ),
        actor=actor,
        subject_type="mission",
        subject_id=mission.id,
        request=request,
        detail={
            "outcome": outcome,
            "duration_seconds": duration,
            "distance_m": round(computed_distance, 1),
            "max_altitude_m": round(computed_max_alt, 1),
            "drone_total_flight_seconds": drone.total_flight_seconds if drone else None,
            "drone_total_flights": drone.total_flights if drone else None,
            "is_simulated": log.is_simulated,
        },
    )
    db.commit()
    return log
