"""Request and response schemas for drones, missions and commands."""
from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field, field_validator

from app.models.enums import (
    AutopilotType,
    CommandKind,
    ConnectionKind,
    FaultKind,
    MissionKind,
    MissionState,
)


# --------------------------------------------------------------------------
# Drones
# --------------------------------------------------------------------------
class DroneCreate(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    autopilot_type: AutopilotType
    connection_kind: ConnectionKind
    connection_uri: str = Field(min_length=1, max_length=200)
    home_latitude: float | None = Field(default=None, ge=-90, le=90)
    home_longitude: float | None = Field(default=None, ge=-180, le=180)
    notes: str | None = Field(default=None, max_length=200)

    @field_validator("connection_uri")
    @classmethod
    def _sane_uri(cls, value: str) -> str:
        cleaned = value.strip()
        if any(ch in cleaned for ch in ("\n", "\r", "\x00", ";", "|", "&", "`", "$")):
            raise ValueError("must not contain shell metacharacters or control characters")
        return cleaned


class MaintenanceUpdate(BaseModel):
    in_maintenance: bool
    note: str | None = Field(default=None, max_length=200)


class DroneRead(BaseModel):
    id: int
    name: str
    autopilot_type: AutopilotType
    connection_kind: ConnectionKind
    connection_uri: str
    is_simulated: bool
    in_maintenance: bool
    maintenance_note: str | None
    link_state: str
    last_heartbeat_at: datetime | None
    battery_percent: float | None
    signal_percent: float | None
    latitude: float | None
    longitude: float | None
    altitude_m: float | None
    gps_fix_type: str | None
    satellites: int | None
    flight_mode: str | None
    armed: bool
    total_flight_seconds: int
    total_flights: int
    home_latitude: float | None
    home_longitude: float | None
    created_at: datetime

    model_config = {"from_attributes": True}


# --------------------------------------------------------------------------
# Missions
# --------------------------------------------------------------------------
class WaypointIn(BaseModel):
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    altitude_m: float = Field(default=50.0, gt=0, le=500)
    hold_seconds: float = Field(default=0.0, ge=0, le=600)


class MissionCreate(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    kind: MissionKind = MissionKind.PATROL_ROUTE
    route: list[WaypointIn] = Field(min_length=1, max_length=200)
    drone_id: int | None = None
    cruise_speed_mps: float = Field(default=8.0, gt=0, le=30)
    area_of_interest: str | None = Field(default=None, max_length=160)
    notes: str | None = Field(default=None, max_length=2000)


class AssignDroneRequest(BaseModel):
    drone_id: int


class MissionRead(BaseModel):
    id: int
    name: str
    kind: MissionKind
    state: MissionState
    drone_id: int | None
    created_by_user_id: int | None
    started_by_user_id: int | None
    route: list[dict[str, Any]]
    cruise_speed_mps: float
    area_of_interest: str | None
    notes: str | None
    started_at: datetime | None
    ended_at: datetime | None
    current_waypoint: int
    created_at: datetime

    model_config = {"from_attributes": True}


class FlightLogRead(BaseModel):
    id: int
    mission_id: int
    drone_id: int
    drone_name: str
    pilot_name: str | None
    started_at: datetime
    ended_at: datetime
    duration_seconds: int
    distance_meters: float
    max_altitude_m: float
    start_battery_percent: float | None
    end_battery_percent: float | None
    waypoints_reached: int
    outcome: str
    is_simulated: bool

    model_config = {"from_attributes": True}


# --------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------
class CommandRequest(BaseModel):
    """A flight command.

    ``confirmed`` must be explicitly true. It defaults to false so that a request
    which simply omits it is refused rather than flown - the safe direction.
    """

    kind: CommandKind
    confirmed: bool = False
    mission_id: int | None = None
    altitude_m: float | None = Field(default=None, gt=0, le=500)
    # Required only for a drone registered as a real aircraft.
    real_aircraft_phrase: str | None = Field(default=None, max_length=120)


class StartMissionRequest(BaseModel):
    confirmed: bool = False
    real_aircraft_phrase: str | None = Field(default=None, max_length=120)


class FaultRequest(BaseModel):
    """Inject a fault into a simulated drone. Rejected for real aircraft."""

    fault: FaultKind
    value: float | None = Field(default=None, ge=0, le=100)
