"""Drones, missions, commands, telemetry and flight logs.

Design notes
------------
* A mission's route is a JSON list of waypoints rather than a child table. The
  route is always read and written as a whole (the operator draws it, the app
  uploads it to the autopilot, the report prints it), so a join buys nothing and
  a table would let a route exist half-saved.
* ``Drone.link_state`` and ``last_heartbeat_at`` are persisted rather than being
  derived purely in memory, so that a restart still knows a drone was Offline
  and does not announce a spurious "link recovered".
* ``is_simulated`` exists on the drone *and* is copied onto every telemetry
  sample and flight log. Denormalising it is deliberate: a report or replay must
  be able to prove it came from a simulation without having to trust that the
  drone record was not edited afterwards.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import (
    Boolean,
    Enum,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.types import JSON

from app.db.base import Base, TimestampMixin, UtcDateTime
from app.models.enums import (
    AutopilotType,
    CommandKind,
    CommandState,
    ConnectionKind,
    GpsFixType,
    LinkState,
    MissionKind,
    MissionState,
)
from app.models.identity import User


def _enum(enum_cls: type, length: int) -> Enum:
    return Enum(enum_cls, native_enum=False, length=length, validate_strings=True)


class Drone(Base, TimestampMixin):
    """One registered aircraft, real or simulated."""

    __tablename__ = "drones"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(80), unique=True, index=True, nullable=False)
    autopilot_type: Mapped[AutopilotType] = mapped_column(
        _enum(AutopilotType, 16), nullable=False
    )
    connection_kind: Mapped[ConnectionKind] = mapped_column(
        _enum(ConnectionKind, 16), nullable=False
    )
    # e.g. "udpin:0.0.0.0:14550", "COM3:57600", or "simulator" for the fake drone.
    connection_uri: Mapped[str] = mapped_column(String(200), nullable=False)

    # True whenever telemetry does not come from a real aircraft. Drives the
    # "Simulation" labelling that must never be hidden.
    is_simulated: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)

    in_maintenance: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    maintenance_note: Mapped[str | None] = mapped_column(String(200))

    # --- Link health, maintained by the heartbeat watchdog ---
    link_state: Mapped[LinkState] = mapped_column(
        _enum(LinkState, 20), default=LinkState.NEVER_CONNECTED, nullable=False
    )
    last_heartbeat_at: Mapped[datetime | None] = mapped_column(UtcDateTime)

    # --- Latest known telemetry, kept for the drone list and the status panel ---
    battery_percent: Mapped[float | None] = mapped_column(Float)
    signal_percent: Mapped[float | None] = mapped_column(Float)
    latitude: Mapped[float | None] = mapped_column(Float)
    longitude: Mapped[float | None] = mapped_column(Float)
    altitude_m: Mapped[float | None] = mapped_column(Float)
    #: Height above the launch point. This, not height above sea level, is what
    #: the camera's ground footprint depends on, so the projection needs it.
    relative_altitude_m: Mapped[float | None] = mapped_column(Float)
    ground_speed_mps: Mapped[float | None] = mapped_column(Float)
    #: Compass heading. With a nadir camera the top of the frame points this
    #: way, so a detection cannot be placed on the ground without it.
    heading_deg: Mapped[float | None] = mapped_column(Float)
    gps_fix_type: Mapped[GpsFixType | None] = mapped_column(_enum(GpsFixType, 10))
    satellites: Mapped[int | None] = mapped_column(Integer)
    flight_mode: Mapped[str | None] = mapped_column(String(32))
    armed: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    #: Horizontal field of view of this airframe's camera, in degrees. Different
    #: drones carry different lenses and the ground footprint scales directly
    #: with this, so it belongs on the drone rather than in global settings.
    camera_fov_deg: Mapped[float | None] = mapped_column(Float)

    # --- Airframe history ---
    total_flight_seconds: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    total_flights: Mapped[int] = mapped_column(Integer, default=0, nullable=False)

    # Home position, used for "return to launch" and as the map's default centre.
    home_latitude: Mapped[float | None] = mapped_column(Float)
    home_longitude: Mapped[float | None] = mapped_column(Float)

    registered_by_user_id: Mapped[int | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL")
    )

    missions: Mapped[list["Mission"]] = relationship(back_populates="drone")

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        sim = " [SIM]" if self.is_simulated else ""
        return f"<Drone {self.id} {self.name}{sim} {self.link_state}>"


class Mission(Base, TimestampMixin):
    """A patrol route or search grid flown by one drone."""

    __tablename__ = "missions"
    __table_args__ = (Index("ix_missions_state_drone", "state", "drone_id"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(120), nullable=False, index=True)
    kind: Mapped[MissionKind] = mapped_column(_enum(MissionKind, 20), nullable=False)
    state: Mapped[MissionState] = mapped_column(
        _enum(MissionState, 16), default=MissionState.DRAFT, nullable=False, index=True
    )

    drone_id: Mapped[int | None] = mapped_column(
        ForeignKey("drones.id", ondelete="SET NULL"), index=True
    )
    created_by_user_id: Mapped[int | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL")
    )
    # The commander who started it; also the pilot of record for the flight log.
    started_by_user_id: Mapped[int | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL")
    )

    # [{"seq": 0, "latitude": .., "longitude": .., "altitude_m": .., "hold_seconds": ..}, ...]
    route: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list, nullable=False)
    cruise_speed_mps: Mapped[float] = mapped_column(Float, default=8.0, nullable=False)

    area_of_interest: Mapped[str | None] = mapped_column(String(160))
    notes: Mapped[str | None] = mapped_column(Text)

    started_at: Mapped[datetime | None] = mapped_column(UtcDateTime)
    ended_at: Mapped[datetime | None] = mapped_column(UtcDateTime)
    # Index of the waypoint the drone is currently flying towards.
    current_waypoint: Mapped[int] = mapped_column(Integer, default=0, nullable=False)

    drone: Mapped[Drone | None] = relationship(back_populates="missions")
    commands: Mapped[list["DroneCommand"]] = relationship(
        back_populates="mission", cascade="all, delete-orphan"
    )
    flight_log: Mapped["FlightLog | None"] = relationship(
        back_populates="mission", uselist=False, cascade="all, delete-orphan"
    )

    @property
    def is_active(self) -> bool:
        return self.state in (MissionState.ACTIVE, MissionState.PAUSED)

    def __repr__(self) -> str:  # pragma: no cover
        return f"<Mission {self.id} {self.name!r} {self.state}>"


class DroneCommand(Base, TimestampMixin):
    """One flight command, from issue through to the drone's acknowledgement.

    A row is written *before* the command is sent and updated with the outcome,
    so a command that is never acknowledged still leaves a record. The app never
    reports success without ``state == ACKNOWLEDGED``.
    """

    __tablename__ = "drone_commands"
    __table_args__ = (Index("ix_drone_commands_drone_issued", "drone_id", "created_at"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    drone_id: Mapped[int] = mapped_column(
        ForeignKey("drones.id", ondelete="CASCADE"), index=True, nullable=False
    )
    mission_id: Mapped[int | None] = mapped_column(
        ForeignKey("missions.id", ondelete="SET NULL"), index=True
    )
    issued_by_user_id: Mapped[int | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"), index=True
    )

    kind: Mapped[CommandKind] = mapped_column(_enum(CommandKind, 20), nullable=False)
    state: Mapped[CommandState] = mapped_column(
        _enum(CommandState, 16), default=CommandState.PENDING, nullable=False, index=True
    )

    # Proof the operator passed through a confirmation step before anything was sent.
    operator_confirmed: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    sent_at: Mapped[datetime | None] = mapped_column(UtcDateTime)
    resolved_at: Mapped[datetime | None] = mapped_column(UtcDateTime)
    # Round-trip time to the acknowledgement, in milliseconds.
    ack_latency_ms: Mapped[int | None] = mapped_column(Integer)
    failure_reason: Mapped[str | None] = mapped_column(String(300))
    is_simulated: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)

    mission: Mapped[Mission | None] = relationship(back_populates="commands")
    drone: Mapped[Drone] = relationship()
    issued_by: Mapped[User | None] = relationship()

    @property
    def succeeded(self) -> bool:
        return self.state is CommandState.ACKNOWLEDGED

    def __repr__(self) -> str:  # pragma: no cover
        return f"<DroneCommand {self.id} {self.kind} {self.state}>"


class TelemetrySample(Base):
    """One telemetry reading, stored so a mission can be replayed afterwards.

    Written roughly once per second while a mission is active. ``is_stale`` marks
    a sample that was carried forward because the link was down - the map shows
    these as out of date rather than pretending the drone is still reporting.
    """

    __tablename__ = "telemetry_samples"
    __table_args__ = (
        Index("ix_telemetry_mission_time", "mission_id", "recorded_at"),
        Index("ix_telemetry_drone_time", "drone_id", "recorded_at"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    drone_id: Mapped[int] = mapped_column(
        ForeignKey("drones.id", ondelete="CASCADE"), nullable=False
    )
    mission_id: Mapped[int | None] = mapped_column(ForeignKey("missions.id", ondelete="CASCADE"))
    recorded_at: Mapped[datetime] = mapped_column(UtcDateTime, nullable=False, index=True)

    latitude: Mapped[float] = mapped_column(Float, nullable=False)
    longitude: Mapped[float] = mapped_column(Float, nullable=False)
    altitude_m: Mapped[float] = mapped_column(Float, nullable=False)
    relative_altitude_m: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    ground_speed_mps: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    heading_deg: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)

    battery_percent: Mapped[float] = mapped_column(Float, nullable=False)
    battery_voltage: Mapped[float | None] = mapped_column(Float)
    signal_percent: Mapped[float] = mapped_column(Float, default=100.0, nullable=False)
    gps_fix_type: Mapped[GpsFixType] = mapped_column(_enum(GpsFixType, 10), nullable=False)
    satellites: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    flight_mode: Mapped[str] = mapped_column(String(32), default="UNKNOWN", nullable=False)
    armed: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    is_simulated: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    is_stale: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)


class FlightLog(Base, TimestampMixin):
    """Written once when a mission ends: what flew, who flew it, and how far."""

    __tablename__ = "flight_logs"
    __table_args__ = (UniqueConstraint("mission_id", name="uq_flight_logs_mission_id"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    mission_id: Mapped[int] = mapped_column(
        ForeignKey("missions.id", ondelete="CASCADE"), nullable=False
    )
    drone_id: Mapped[int] = mapped_column(
        ForeignKey("drones.id", ondelete="CASCADE"), index=True, nullable=False
    )
    pilot_user_id: Mapped[int | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"))

    drone_name: Mapped[str] = mapped_column(String(80), nullable=False)
    pilot_name: Mapped[str | None] = mapped_column(String(160))

    started_at: Mapped[datetime] = mapped_column(UtcDateTime, nullable=False)
    ended_at: Mapped[datetime] = mapped_column(UtcDateTime, nullable=False)
    duration_seconds: Mapped[int] = mapped_column(Integer, nullable=False)
    distance_meters: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    max_altitude_m: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    start_battery_percent: Mapped[float | None] = mapped_column(Float)
    end_battery_percent: Mapped[float | None] = mapped_column(Float)
    waypoints_reached: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    outcome: Mapped[str] = mapped_column(String(32), default="COMPLETED", nullable=False)
    is_simulated: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)

    mission: Mapped[Mission] = relationship(back_populates="flight_log")
