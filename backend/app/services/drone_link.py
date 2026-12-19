"""Live links to the fleet, and the heartbeat watchdog.

This is the only place that decides whether a drone is Online or Offline, and it
decides it one way: by how long ago a heartbeat arrived. No adapter gets to
assert that it is "probably still connected".

Transitions are what matter, not the state itself. Going Online -> Offline
raises a warning and writes DRONE_LINK_LOST; coming back writes
DRONE_LINK_RECOVERED. Both reach the dashboard over the event hub and both are
in the audit log, so an operator can see afterwards exactly when the link
dropped and for how long.

Timeouts here are wall-clock, including for the simulator. A sped-up simulation
still has to wait a real five seconds to be declared Offline, because the
question being asked - "did a message actually arrive recently?" - is a property
of the real link, not of simulated time.
"""
from __future__ import annotations

import asyncio
import contextlib
import logging
from datetime import datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.adapters.base import CommandResult, DroneAdapter, Telemetry, Waypoint
from app.adapters.simulator import SimulatorAdapter
from app.core.config import settings
from app.core.geo import haversine_metres
from app.db.base import utcnow
from app.db.session import SessionLocal
from app.models.enums import (
    AuditAction,
    AutopilotType,
    CommandKind,
    ConnectionKind,
    LinkState,
    MissionState,
)
from app.models.fleet import Drone, Mission, TelemetrySample
from app.services import audit
from app.ws.hub import hub

log = logging.getLogger(__name__)

#: How often the watchdog re-checks every link.
WATCHDOG_INTERVAL_SECONDS = 0.5


class LinkedDrone:
    """One adapter plus the bookkeeping the app keeps alongside it."""

    __slots__ = (
        "adapter",
        "link_state",
        "offline_since",
        "last_sample_at",
        "distance_m",
        "max_altitude_m",
        "start_battery_percent",
        "waypoints_reached",
        "_consumer",
    )

    def __init__(self, adapter: DroneAdapter) -> None:
        self.adapter = adapter
        self.link_state: LinkState = LinkState.NEVER_CONNECTED
        self.offline_since: datetime | None = None
        self.last_sample_at: datetime | None = None
        # Accumulated during a mission, used to write the flight log at the end.
        self.distance_m: float = 0.0
        self.max_altitude_m: float = 0.0
        self.start_battery_percent: float | None = None
        self.waypoints_reached: int = 0
        self._consumer: asyncio.Task | None = None

    def reset_flight_totals(self, battery_percent: float | None) -> None:
        self.distance_m = 0.0
        self.max_altitude_m = 0.0
        self.start_battery_percent = battery_percent
        self.waypoints_reached = 0


class DroneLinkManager:
    """Holds every live link and runs the watchdog over all of them."""

    def __init__(self, *, heartbeat_timeout: float | None = None) -> None:
        self.heartbeat_timeout = (
            heartbeat_timeout
            if heartbeat_timeout is not None
            else settings.heartbeat_timeout_seconds
        )
        self._links: dict[int, LinkedDrone] = {}
        self._watchdog: asyncio.Task | None = None
        #: The last position reported per drone, for distance accumulation.
        self._previous_position: dict[int, tuple[float, float]] = {}

    # ------------------------------------------------------------------
    # Registry
    # ------------------------------------------------------------------
    def get(self, drone_id: int) -> DroneAdapter | None:
        link = self._links.get(drone_id)
        return link.adapter if link else None

    def link(self, drone_id: int) -> LinkedDrone | None:
        return self._links.get(drone_id)

    @property
    def drone_ids(self) -> list[int]:
        return sorted(self._links)

    def build_adapter(self, drone: Drone) -> DroneAdapter:
        """Pick the adapter for a registered drone.

        The choice is made from the drone's own record, and a real connection is
        never selected by accident: anything other than an explicitly real
        autopilot on a real transport gets the simulator.
        """
        if (
            drone.connection_kind is ConnectionKind.SIMULATOR
            or drone.autopilot_type is AutopilotType.SIMULATOR
        ):
            return SimulatorAdapter(
                drone_id=drone.id,
                name=drone.name,
                connection_uri=drone.connection_uri,
                home_latitude=drone.home_latitude if drone.home_latitude is not None else -1.9441,
                home_longitude=(
                    drone.home_longitude if drone.home_longitude is not None else 30.0619
                ),
                battery_percent=(
                    drone.battery_percent if drone.battery_percent is not None else 100.0
                ),
                time_scale=settings.simulator_time_scale,
            )

        # Real MAVLink transport (including ArduPilot SITL, which speaks the
        # identical protocol over UDP).
        from app.adapters.mavlink import MavlinkAdapter

        return MavlinkAdapter(
            drone_id=drone.id,
            name=drone.name,
            connection_uri=drone.connection_uri,
            autopilot=drone.autopilot_type,
            is_simulated=drone.is_simulated,
        )

    async def connect(self, drone: Drone) -> DroneAdapter:
        existing = self._links.get(drone.id)
        if existing is not None:
            return existing.adapter

        adapter = self.build_adapter(drone)
        await adapter.connect()

        linked = LinkedDrone(adapter)
        linked.reset_flight_totals(drone.battery_percent)
        self._links[drone.id] = linked
        linked._consumer = asyncio.create_task(
            self._consume(drone.id), name=f"telemetry-{drone.id}"
        )

        with SessionLocal() as db:
            audit.record(
                db,
                action=AuditAction.DRONE_CONNECTED,
                summary=(
                    f"Link opened to {drone.name}"
                    f"{' [Simulation]' if adapter.is_simulated else ''}"
                ),
                subject_type="drone",
                subject_id=drone.id,
                detail={
                    "connection_uri": drone.connection_uri,
                    "is_simulated": adapter.is_simulated,
                    "link_label": adapter.link_label,
                },
            )
            db.commit()
        return adapter

    async def disconnect(self, drone_id: int, *, reason: str = "operator request") -> None:
        linked = self._links.pop(drone_id, None)
        if linked is None:
            return
        if linked._consumer is not None:
            linked._consumer.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await linked._consumer
        await linked.adapter.disconnect()
        self._previous_position.pop(drone_id, None)

        with SessionLocal() as db:
            drone = db.get(Drone, drone_id)
            if drone is not None:
                drone.link_state = LinkState.OFFLINE
            audit.record(
                db,
                action=AuditAction.DRONE_DISCONNECTED,
                summary=f"Link to {linked.adapter.name} closed ({reason})",
                subject_type="drone",
                subject_id=drone_id,
                detail={"reason": reason},
            )
            db.commit()

    async def disconnect_all(self) -> None:
        for drone_id in list(self._links):
            await self.disconnect(drone_id, reason="shutdown")

    # ------------------------------------------------------------------
    # Commands
    # ------------------------------------------------------------------
    async def send_command(
        self, drone_id: int, kind: CommandKind, *, parameters: dict[str, Any] | None = None
    ) -> CommandResult:
        adapter = self.get(drone_id)
        if adapter is None:
            return CommandResult.failed(
                kind, "There is no open link to this drone, so the command was not sent."
            )
        try:
            return await asyncio.wait_for(
                adapter.send_command(kind, parameters=parameters),
                timeout=settings.command_ack_timeout_seconds,
            )
        except TimeoutError:
            return CommandResult.timed_out(kind, settings.command_ack_timeout_seconds)
        except Exception as exc:  # pragma: no cover - defensive
            log.exception("Command %s to drone %s raised", kind, drone_id)
            return CommandResult.failed(kind, f"The command failed: {exc}")

    async def upload_route(self, drone_id: int, route: list[Waypoint]) -> CommandResult:
        adapter = self.get(drone_id)
        if adapter is None:
            return CommandResult.failed(
                CommandKind.START_MISSION, "There is no open link to this drone."
            )
        try:
            return await asyncio.wait_for(
                adapter.upload_route(route), timeout=settings.command_ack_timeout_seconds * 3
            )
        except TimeoutError:
            return CommandResult.timed_out(
                CommandKind.START_MISSION, settings.command_ack_timeout_seconds * 3
            )

    # ------------------------------------------------------------------
    # Telemetry consumption
    # ------------------------------------------------------------------
    async def _consume(self, drone_id: int) -> None:
        linked = self._links.get(drone_id)
        if linked is None:
            return
        try:
            async for reading in linked.adapter.telemetry_stream():
                await self._handle_reading(drone_id, reading)
        except asyncio.CancelledError:  # pragma: no cover - shutdown
            raise
        except Exception:  # pragma: no cover - defensive
            log.exception("Telemetry stream for drone %s stopped", drone_id)

    async def _handle_reading(self, drone_id: int, reading: Telemetry) -> None:
        linked = self._links.get(drone_id)
        if linked is None:
            return

        previous = self._previous_position.get(drone_id)
        if previous is not None and not reading.is_stale:
            linked.distance_m += haversine_metres(
                previous[0], previous[1], reading.latitude, reading.longitude
            )
        if not reading.is_stale:
            self._previous_position[drone_id] = (reading.latitude, reading.longitude)
        linked.max_altitude_m = max(linked.max_altitude_m, reading.relative_altitude_m)
        linked.last_sample_at = reading.recorded_at

        with SessionLocal() as db:
            drone = db.get(Drone, drone_id)
            if drone is None:
                return
            self._apply_to_drone(drone, reading)

            active = db.scalar(
                select(Mission).where(
                    Mission.drone_id == drone_id,
                    Mission.state.in_([MissionState.ACTIVE, MissionState.PAUSED]),
                )
            )
            if active is not None and not reading.is_stale:
                db.add(
                    TelemetrySample(
                        drone_id=drone_id,
                        mission_id=active.id,
                        recorded_at=reading.recorded_at,
                        latitude=reading.latitude,
                        longitude=reading.longitude,
                        altitude_m=reading.altitude_m,
                        relative_altitude_m=reading.relative_altitude_m,
                        ground_speed_mps=reading.ground_speed_mps,
                        heading_deg=reading.heading_deg,
                        battery_percent=reading.battery_percent,
                        battery_voltage=reading.battery_voltage,
                        signal_percent=reading.signal_percent,
                        gps_fix_type=reading.gps_fix_type,
                        satellites=reading.satellites,
                        flight_mode=reading.flight_mode,
                        armed=reading.armed,
                        is_simulated=reading.is_simulated,
                        is_stale=reading.is_stale,
                    )
                )
            db.commit()

        await hub.publish(
            "telemetry",
            {
                "drone_id": drone_id,
                "drone_name": linked.adapter.name,
                "is_simulated": linked.adapter.is_simulated,
                "link_label": linked.adapter.link_label,
                "link_state": str(linked.link_state),
                **reading.to_dict(),
            },
        )

    @staticmethod
    def _apply_to_drone(drone: Drone, reading: Telemetry) -> None:
        drone.latitude = reading.latitude
        drone.longitude = reading.longitude
        drone.altitude_m = reading.altitude_m
        drone.relative_altitude_m = reading.relative_altitude_m
        drone.ground_speed_mps = reading.ground_speed_mps
        drone.heading_deg = reading.heading_deg
        drone.battery_percent = reading.battery_percent
        drone.signal_percent = reading.signal_percent
        drone.gps_fix_type = reading.gps_fix_type
        drone.satellites = reading.satellites
        drone.flight_mode = reading.flight_mode
        drone.armed = reading.armed
        if drone.home_latitude is None:
            drone.home_latitude = reading.latitude
            drone.home_longitude = reading.longitude

    # ------------------------------------------------------------------
    # Watchdog
    # ------------------------------------------------------------------
    async def start_watchdog(self) -> None:
        if self._watchdog is None or self._watchdog.done():
            self._watchdog = asyncio.create_task(self._watch(), name="heartbeat-watchdog")

    async def stop_watchdog(self) -> None:
        if self._watchdog is not None:
            self._watchdog.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._watchdog
            self._watchdog = None

    async def _watch(self) -> None:
        try:
            while True:
                await asyncio.sleep(WATCHDOG_INTERVAL_SECONDS)
                await self.check_links()
        except asyncio.CancelledError:  # pragma: no cover - shutdown
            raise

    async def check_links(self, *, now: datetime | None = None) -> list[dict[str, Any]]:
        """Evaluate every link once. Returns the transitions that occurred.

        Exposed so a test can drive the watchdog deterministically instead of
        sleeping and hoping.
        """
        moment = now or utcnow()
        transitions: list[dict[str, Any]] = []

        for drone_id, linked in list(self._links.items()):
            adapter = linked.adapter
            heartbeat = adapter.last_heartbeat_at
            if heartbeat is None:
                continue

            online = adapter.is_online(timeout_seconds=self.heartbeat_timeout, now=moment)
            new_state = LinkState.ONLINE if online else LinkState.OFFLINE
            if new_state is linked.link_state:
                continue

            previous = linked.link_state
            linked.link_state = new_state
            transition = await self._record_transition(
                drone_id, linked, previous, new_state, moment
            )
            transitions.append(transition)

        return transitions

    async def _record_transition(
        self,
        drone_id: int,
        linked: LinkedDrone,
        previous: LinkState,
        new_state: LinkState,
        moment: datetime,
    ) -> dict[str, Any]:
        adapter = linked.adapter
        sim = " [Simulation]" if adapter.is_simulated else ""

        if new_state is LinkState.OFFLINE:
            linked.offline_since = adapter.last_heartbeat_at
            elapsed = adapter.seconds_since_heartbeat(now=moment) or 0.0
            action = AuditAction.DRONE_LINK_LOST
            summary = (
                f"Link lost to {adapter.name}{sim}: no heartbeat for "
                f"{elapsed:.1f} s (limit {self.heartbeat_timeout:g} s)"
            )
            message = (
                f"Link lost to {adapter.name}. The last known position is shown on the "
                f"map and is out of date."
            )
            detail = {
                "seconds_without_heartbeat": round(elapsed, 2),
                "timeout_seconds": self.heartbeat_timeout,
                "last_heartbeat_at": (
                    adapter.last_heartbeat_at.isoformat() if adapter.last_heartbeat_at else None
                ),
            }
        elif previous is LinkState.NEVER_CONNECTED:
            # First contact is not a recovery. Calling it one would put a
            # "link recovered" line in the log for a drone that had never been
            # connected, which reads as though an outage had occurred.
            action = AuditAction.DRONE_CONNECTED
            summary = f"Link established to {adapter.name}{sim} (first heartbeat received)"
            message = f"{adapter.name} is online."
            detail = {"first_contact": True}
            linked.offline_since = None
        else:
            outage = None
            if linked.offline_since is not None and adapter.last_heartbeat_at is not None:
                outage = (adapter.last_heartbeat_at - linked.offline_since).total_seconds()
            action = AuditAction.DRONE_LINK_RECOVERED
            summary = (
                f"Link recovered to {adapter.name}{sim}"
                + (f" after {outage:.1f} s offline" if outage is not None else "")
            )
            message = f"Link recovered to {adapter.name}."
            detail = {"outage_seconds": round(outage, 2) if outage is not None else None}
            linked.offline_since = None

        with SessionLocal() as db:
            drone = db.get(Drone, drone_id)
            if drone is not None:
                drone.link_state = new_state
                if adapter.last_heartbeat_at is not None:
                    drone.last_heartbeat_at = adapter.last_heartbeat_at
            audit.record(
                db,
                action=action,
                summary=summary,
                subject_type="drone",
                subject_id=drone_id,
                success=(new_state is LinkState.ONLINE),
                detail={**detail, "is_simulated": adapter.is_simulated},
            )
            db.commit()

        log.warning("%s", summary) if new_state is LinkState.OFFLINE else log.info("%s", summary)

        transition = {
            "drone_id": drone_id,
            "drone_name": adapter.name,
            "from": str(previous),
            "to": str(new_state),
            "message": message,
            "is_simulated": adapter.is_simulated,
            "at": moment.isoformat(),
            **detail,
        }
        await hub.publish("drones", {"event": "link_state_changed", **transition})

        # While the link is down the dashboard still needs a position to draw,
        # explicitly marked as out of date rather than silently frozen.
        if new_state is LinkState.OFFLINE:
            last = adapter.latest_telemetry()
            if last is not None:
                await hub.publish(
                    "telemetry",
                    {
                        "drone_id": drone_id,
                        "drone_name": adapter.name,
                        "is_simulated": adapter.is_simulated,
                        "link_label": adapter.link_label,
                        "link_state": str(new_state),
                        **last.as_stale().to_dict(),
                    },
                )

        return transition

    # ------------------------------------------------------------------
    def status(self, drone_id: int) -> dict[str, Any] | None:
        linked = self._links.get(drone_id)
        if linked is None:
            return None
        adapter = linked.adapter
        latest = adapter.latest_telemetry()
        return {
            "drone_id": drone_id,
            "link_state": str(linked.link_state),
            "is_simulated": adapter.is_simulated,
            "link_label": adapter.link_label,
            "seconds_since_heartbeat": adapter.seconds_since_heartbeat(),
            "offline_since": linked.offline_since.isoformat() if linked.offline_since else None,
            "distance_m": round(linked.distance_m, 1),
            "max_altitude_m": round(linked.max_altitude_m, 1),
            "telemetry": latest.to_dict() if latest else None,
        }


#: The single process-wide manager.
manager = DroneLinkManager()
