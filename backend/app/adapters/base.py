"""The drone adapter contract.

Everything above this line - the API, the dashboard, the audit log, the mission
logic - talks to a ``DroneAdapter`` and nothing else. It has no way to tell a
simulated drone from ArduPilot SITL from a real aircraft, which is exactly the
point: the code path exercised in testing is the code path flown for real.

Three rules the interface enforces on every implementation:

1. ``send_command`` returns only after the drone has acknowledged, refused, or
   the acknowledgement has timed out. It never reports success optimistically.
2. ``last_heartbeat_at`` is the single source of truth for whether the link is
   up. The watchdog compares it against a timeout; no adapter decides for itself
   that it is "probably still connected".
3. ``is_simulated`` is declared by the adapter, not configured next to it, so a
   simulation cannot be relabelled as real by editing a database row.
"""
from __future__ import annotations

import abc
from collections.abc import AsyncIterator
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Any

from app.db.base import utcnow
from app.models.enums import CommandKind, CommandState, GpsFixType


@dataclass(frozen=True, slots=True)
class Waypoint:
    """One point on a route. ``altitude_m`` is relative to the launch point."""

    seq: int
    latitude: float
    longitude: float
    altitude_m: float = 50.0
    hold_seconds: float = 0.0

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, seq: int | None = None) -> "Waypoint":
        return cls(
            seq=int(data.get("seq", seq if seq is not None else 0)),
            latitude=float(data["latitude"]),
            longitude=float(data["longitude"]),
            altitude_m=float(data.get("altitude_m", 50.0)),
            hold_seconds=float(data.get("hold_seconds", 0.0)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "latitude": self.latitude,
            "longitude": self.longitude,
            "altitude_m": self.altitude_m,
            "hold_seconds": self.hold_seconds,
        }


@dataclass(frozen=True, slots=True)
class Telemetry:
    """One snapshot of what the drone is reporting.

    ``is_stale`` is set when the value is the *last known* reading rather than a
    fresh one, i.e. the link is down. The map draws stale positions differently;
    it never silently shows an old position as current.
    """

    latitude: float
    longitude: float
    altitude_m: float
    battery_percent: float
    gps_fix_type: GpsFixType
    satellites: int
    flight_mode: str
    armed: bool
    is_simulated: bool
    relative_altitude_m: float = 0.0
    ground_speed_mps: float = 0.0
    heading_deg: float = 0.0
    battery_voltage: float | None = None
    signal_percent: float = 100.0
    recorded_at: datetime = field(default_factory=utcnow)
    is_stale: bool = False

    def as_stale(self) -> "Telemetry":
        return replace(self, is_stale=True)

    def to_dict(self) -> dict[str, Any]:
        return {
            "latitude": self.latitude,
            "longitude": self.longitude,
            "altitude_m": round(self.altitude_m, 2),
            "relative_altitude_m": round(self.relative_altitude_m, 2),
            "ground_speed_mps": round(self.ground_speed_mps, 2),
            "heading_deg": round(self.heading_deg, 1),
            "battery_percent": round(self.battery_percent, 1),
            "battery_voltage": (
                round(self.battery_voltage, 2) if self.battery_voltage is not None else None
            ),
            "signal_percent": round(self.signal_percent, 1),
            "gps_fix_type": str(self.gps_fix_type),
            "satellites": self.satellites,
            "flight_mode": self.flight_mode,
            "armed": self.armed,
            "is_simulated": self.is_simulated,
            "is_stale": self.is_stale,
            "recorded_at": self.recorded_at.isoformat(),
        }


@dataclass(frozen=True, slots=True)
class CommandResult:
    """The outcome of one command. ``accepted`` is true only on a real ack."""

    kind: CommandKind
    state: CommandState
    detail: str
    latency_ms: int | None = None

    @property
    def accepted(self) -> bool:
        return self.state is CommandState.ACKNOWLEDGED

    @classmethod
    def acknowledged(cls, kind: CommandKind, latency_ms: int, detail: str = "") -> "CommandResult":
        return cls(
            kind=kind,
            state=CommandState.ACKNOWLEDGED,
            detail=detail or f"{kind} acknowledged by the drone.",
            latency_ms=latency_ms,
        )

    @classmethod
    def rejected(cls, kind: CommandKind, detail: str) -> "CommandResult":
        return cls(kind=kind, state=CommandState.REJECTED, detail=detail)

    @classmethod
    def timed_out(cls, kind: CommandKind, seconds: float) -> "CommandResult":
        return cls(
            kind=kind,
            state=CommandState.TIMED_OUT,
            detail=(
                f"No acknowledgement from the drone within {seconds:g} seconds. "
                f"The {kind} command FAILED - the drone may not have received it."
            ),
        )

    @classmethod
    def failed(cls, kind: CommandKind, detail: str) -> "CommandResult":
        return cls(kind=kind, state=CommandState.FAILED, detail=detail)


class DroneAdapterError(Exception):
    """The adapter could not carry out the request at all."""


class DroneAdapter(abc.ABC):
    """One live link to one aircraft."""

    #: Set by the implementation. Simulated links must never report False.
    is_simulated: bool = True
    #: Human-readable label shown in the UI, e.g. "Simulation" or "ArduPilot SITL".
    link_label: str = "Simulation"

    def __init__(self, *, drone_id: int, name: str, connection_uri: str) -> None:
        self.drone_id = drone_id
        self.name = name
        self.connection_uri = connection_uri
        self._route: list[Waypoint] = []

    # -- Lifecycle ---------------------------------------------------------
    @abc.abstractmethod
    async def connect(self) -> None:
        """Open the link and begin receiving heartbeats."""

    @abc.abstractmethod
    async def disconnect(self) -> None:
        """Close the link and release resources. Must be safe to call twice."""

    @property
    @abc.abstractmethod
    def last_heartbeat_at(self) -> datetime | None:
        """When a heartbeat last arrived, or None if one never has."""

    # -- Telemetry ---------------------------------------------------------
    @abc.abstractmethod
    def latest_telemetry(self) -> Telemetry | None:
        """The most recent reading, or None before the first one arrives."""

    @abc.abstractmethod
    def telemetry_stream(self) -> AsyncIterator[Telemetry]:
        """Yield each new reading as it arrives, for as long as the link is open."""

    # -- Commands ----------------------------------------------------------
    @abc.abstractmethod
    async def upload_route(self, route: list[Waypoint]) -> CommandResult:
        """Send the route to the autopilot and wait for it to confirm receipt."""

    @abc.abstractmethod
    async def send_command(
        self, kind: CommandKind, *, parameters: dict[str, Any] | None = None
    ) -> CommandResult:
        """Send one command and wait for the drone's answer.

        Must never return ``accepted`` unless the drone actually acknowledged.
        """

    # -- Shared helpers ----------------------------------------------------
    def seconds_since_heartbeat(self, *, now: datetime | None = None) -> float | None:
        last = self.last_heartbeat_at
        if last is None:
            return None
        return ((now or utcnow()) - last).total_seconds()

    def is_online(self, *, timeout_seconds: float, now: datetime | None = None) -> bool:
        elapsed = self.seconds_since_heartbeat(now=now)
        return elapsed is not None and elapsed <= timeout_seconds

    @property
    def route(self) -> list[Waypoint]:
        return list(self._route)

    def describe(self) -> dict[str, Any]:
        return {
            "drone_id": self.drone_id,
            "name": self.name,
            "connection_uri": self.connection_uri,
            "is_simulated": self.is_simulated,
            "link_label": self.link_label,
            "last_heartbeat_at": (
                self.last_heartbeat_at.isoformat() if self.last_heartbeat_at else None
            ),
            "waypoints_loaded": len(self._route),
        }
