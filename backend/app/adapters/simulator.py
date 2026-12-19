"""The built-in fake drone.

It implements the same ``DroneAdapter`` contract as the MAVLink adapter, so the
application cannot tell it apart from a real aircraft - but it always reports
``is_simulated = True`` and labels itself "Simulation", and that cannot be
overridden.

What it does:
* emits a heartbeat and a telemetry reading about once per second;
* flies the uploaded route at a realistic speed, climbing to waypoint altitude;
* drains the battery over time, faster while climbing;
* accepts commands and acknowledges them after a short, realistic delay;
* injects faults on demand so the Offline warning, the low-battery path, the
  GPS-loss path and the failed-acknowledgement path can be demonstrated at will
  instead of waited for.

The flight model is deliberately simple - constant ground speed along great
circles, linear battery drain. It reproduces the *timing and sequencing* the
application must handle, which is what the software needs to be tested against.
It does not model wind, motor efficiency, or real battery chemistry, and nothing
in it should be read as a prediction of how a real aircraft will behave.
"""
from __future__ import annotations

import asyncio
import contextlib
import math
import random
from collections.abc import AsyncIterator
from datetime import datetime
from typing import Any

from app.adapters.base import (
    CommandResult,
    DroneAdapter,
    Telemetry,
    Waypoint,
)
from app.core.geo import haversine_metres, bearing_degrees, move_towards
from app.db.base import utcnow
from app.models.enums import CommandKind, FaultKind, GpsFixType

#: One telemetry reading and one heartbeat per second, matching a typical
#: MAVLink SRx_POSITION stream rate. This is *simulated* time per tick; see
#: ``time_scale`` for how fast those ticks arrive in wall-clock time.
TICK_SECONDS = 1.0

#: Battery drain per second of flight, as a percentage. 0.055 %/s empties a full
#: pack in roughly 30 minutes, which is a realistic small-copter endurance.
DRAIN_PER_SECOND_CRUISE = 0.055
DRAIN_PER_SECOND_CLIMB = 0.095
DRAIN_PER_SECOND_IDLE = 0.004

CLIMB_RATE_MPS = 2.5
DESCENT_RATE_MPS = 1.5
TAKEOFF_ALTITUDE_M = 30.0

#: How long the fake autopilot takes to answer a command.
ACK_DELAY_SECONDS = 0.15


class SimulatedFaults:
    """Faults currently injected into one fake drone."""

    __slots__ = (
        "heartbeat_stopped",
        "signal_override",
        "battery_override",
        "gps_lost",
        "ack_delay_seconds",
        "refuse_ack",
    )

    def __init__(self) -> None:
        self.heartbeat_stopped: bool = False
        self.signal_override: float | None = None
        self.battery_override: float | None = None
        self.gps_lost: bool = False
        self.ack_delay_seconds: float = 0.0
        self.refuse_ack: bool = False

    def clear(self) -> None:
        self.__init__()  # type: ignore[misc]

    def as_dict(self) -> dict[str, Any]:
        return {
            "heartbeat_stopped": self.heartbeat_stopped,
            "signal_override": self.signal_override,
            "battery_override": self.battery_override,
            "gps_lost": self.gps_lost,
            "ack_delay_seconds": self.ack_delay_seconds,
            "refuse_ack": self.refuse_ack,
        }

    @property
    def any_active(self) -> bool:
        return (
            self.heartbeat_stopped
            or self.signal_override is not None
            or self.battery_override is not None
            or self.gps_lost
            or self.ack_delay_seconds > 0
            or self.refuse_ack
        )


class SimulatorAdapter(DroneAdapter):
    """A fake drone that behaves like a real one, and says so."""

    is_simulated = True
    link_label = "Simulation"

    def __init__(
        self,
        *,
        drone_id: int,
        name: str,
        connection_uri: str = "simulator",
        home_latitude: float = -1.9441,
        home_longitude: float = 30.0619,
        battery_percent: float = 100.0,
        cruise_speed_mps: float = 8.0,
        tick_seconds: float = TICK_SECONDS,
        time_scale: float = 1.0,
        seed: int | None = None,
    ) -> None:
        super().__init__(drone_id=drone_id, name=name, connection_uri=connection_uri)
        self.home_latitude = home_latitude
        self.home_longitude = home_longitude
        self.cruise_speed_mps = cruise_speed_mps
        #: Simulated seconds advanced per tick. Kept at 1.0 so telemetry arrives
        #: at the same rate a real autopilot streams it.
        self.tick_seconds = tick_seconds
        #: How many simulated seconds pass per real second. 1.0 is real time;
        #: 20.0 flies a twenty-minute mission in one minute.
        #:
        #: This is separate from ``tick_seconds`` on purpose. Collapsing the two
        #: - shortening the tick to speed things up - would also shorten the
        #: simulated time step, so the drone would still fly at real-world speed
        #: while merely reporting more often. Tests and the demo need the clock
        #: compressed, not the reporting rate inflated.
        self.time_scale = max(0.01, time_scale)
        self.faults = SimulatedFaults()
        self._random = random.Random(seed if seed is not None else drone_id)

        # --- Flight state ---
        self._latitude = home_latitude
        self._longitude = home_longitude
        self._altitude_m = 0.0
        self._target_altitude_m = 0.0
        self._heading_deg = 0.0
        self._ground_speed_mps = 0.0
        self._battery_percent = battery_percent
        self._armed = False
        self._flight_mode = "STANDBY"
        self._waypoint_index = 0
        self._hold_remaining = 0.0
        self._returning = False
        self._mission_running = False

        self._last_heartbeat_at: datetime | None = None
        self._latest: Telemetry | None = None
        self._task: asyncio.Task | None = None
        self._subscribers: list[asyncio.Queue[Telemetry]] = []
        self._connected = False

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    async def connect(self) -> None:
        if self._connected:
            return
        self._connected = True
        self._emit()  # first heartbeat arrives immediately, as a real link would
        self._task = asyncio.create_task(self._run(), name=f"sim-drone-{self.drone_id}")

    async def disconnect(self) -> None:
        self._connected = False
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None
        for queue in self._subscribers:
            with contextlib.suppress(asyncio.QueueFull):
                queue.put_nowait(self._stale_reading())
        self._subscribers.clear()

    @property
    def last_heartbeat_at(self) -> datetime | None:
        return self._last_heartbeat_at

    @property
    def is_connected(self) -> bool:
        return self._connected

    # ------------------------------------------------------------------
    # Telemetry
    # ------------------------------------------------------------------
    def latest_telemetry(self) -> Telemetry | None:
        return self._latest

    async def telemetry_stream(self) -> AsyncIterator[Telemetry]:
        queue: asyncio.Queue[Telemetry] = asyncio.Queue(maxsize=120)
        self._subscribers.append(queue)
        try:
            if self._latest is not None:
                yield self._latest
            while True:
                yield await queue.get()
        finally:
            if queue in self._subscribers:
                self._subscribers.remove(queue)

    # ------------------------------------------------------------------
    # Commands
    # ------------------------------------------------------------------
    def _ack_sleep(self, seconds: float) -> float:
        """Acknowledgement delays are wall-clock, not simulated, so that an
        injected 8-second ack delay really does outlast a 5-second timeout."""
        return seconds

    async def upload_route(self, route: list[Waypoint]) -> CommandResult:
        await asyncio.sleep(self._ack_sleep(ACK_DELAY_SECONDS))
        if self.faults.refuse_ack:
            return CommandResult.rejected(
                CommandKind.START_MISSION,
                "Simulated fault: the autopilot refused the route upload.",
            )
        self._route = sorted(route, key=lambda w: w.seq)
        self._waypoint_index = 0
        return CommandResult.acknowledged(
            CommandKind.START_MISSION,
            int(ACK_DELAY_SECONDS * 1000),
            f"Route of {len(self._route)} waypoint(s) accepted by the drone [Simulation].",
        )

    async def send_command(
        self, kind: CommandKind, *, parameters: dict[str, Any] | None = None
    ) -> CommandResult:
        """Apply a command, honouring any injected acknowledgement fault.

        The injected faults are checked *before* the state change, so a refused
        command genuinely does not take effect - the app must not show it as
        having worked.
        """
        delay = ACK_DELAY_SECONDS + self.faults.ack_delay_seconds
        await asyncio.sleep(self._ack_sleep(delay))

        if self.faults.refuse_ack:
            return CommandResult.rejected(
                kind, f"Simulated fault: the drone refused the {kind} command."
            )
        if not self._connected or self.faults.heartbeat_stopped:
            return CommandResult.failed(
                kind,
                f"The {kind} command could not be delivered: the link to "
                f"{self.name} is down [Simulation].",
            )

        detail = self._apply_command(kind, parameters or {})
        if detail is not None:
            return CommandResult.rejected(kind, detail)

        self._emit()
        return CommandResult.acknowledged(
            kind, int(delay * 1000), f"{kind} acknowledged by {self.name} [Simulation]."
        )

    def _apply_command(self, kind: CommandKind, parameters: dict[str, Any]) -> str | None:
        """Mutate flight state. Returns a refusal reason, or None on success."""
        if kind is CommandKind.ARM:
            if self._battery_percent < 5:
                return "Refused: battery is too low to arm [Simulation]."
            self._armed = True
            self._flight_mode = "GUIDED"
            return None

        if kind is CommandKind.DISARM:
            if self._altitude_m > 1.0:
                return "Refused: the drone is still airborne [Simulation]."
            self._armed = False
            self._mission_running = False
            self._flight_mode = "STANDBY"
            return None

        if kind is CommandKind.TAKEOFF:
            if not self._armed:
                return "Refused: the drone must be armed before taking off [Simulation]."
            self._target_altitude_m = float(
                parameters.get("altitude_m", TAKEOFF_ALTITUDE_M)
            )
            self._flight_mode = "TAKEOFF"
            return None

        if kind is CommandKind.START_MISSION:
            if not self._route:
                return "Refused: no route has been uploaded [Simulation]."
            self._armed = True
            self._mission_running = True
            self._returning = False
            self._flight_mode = "AUTO"
            if self._target_altitude_m <= 0:
                self._target_altitude_m = self._route[0].altitude_m
            return None

        if kind is CommandKind.PAUSE_MISSION:
            if not self._mission_running:
                return "Refused: no mission is running [Simulation]."
            self._mission_running = False
            self._flight_mode = "LOITER"
            return None

        if kind is CommandKind.RESUME_MISSION:
            if not self._route:
                return "Refused: no route has been uploaded [Simulation]."
            self._mission_running = True
            self._flight_mode = "AUTO"
            return None

        if kind is CommandKind.RETURN_TO_LAUNCH:
            self._returning = True
            self._mission_running = False
            self._flight_mode = "RTL"
            return None

        return f"Refused: {kind} is not supported by this drone [Simulation]."

    # ------------------------------------------------------------------
    # Fault injection
    # ------------------------------------------------------------------
    def inject_fault(self, fault: FaultKind, *, value: float | None = None) -> str:
        """Apply a fault and return a plain-language description of what changed."""
        if fault is FaultKind.STOP_HEARTBEAT:
            self.faults.heartbeat_stopped = True
            return f"{self.name} has stopped sending heartbeats [Simulation]."
        if fault is FaultKind.RESUME_HEARTBEAT:
            self.faults.heartbeat_stopped = False
            return f"{self.name} has started sending heartbeats again [Simulation]."
        if fault is FaultKind.DROP_SIGNAL:
            self.faults.signal_override = 20.0 if value is None else max(0.0, min(100.0, value))
            return (
                f"{self.name} signal quality forced to "
                f"{self.faults.signal_override:g}% [Simulation]."
            )
        if fault is FaultKind.SET_BATTERY:
            level = 15.0 if value is None else max(0.0, min(100.0, value))
            self._battery_percent = level
            self.faults.battery_override = level
            return f"{self.name} battery set to {level:g}% [Simulation]."
        if fault is FaultKind.LOSE_GPS:
            self.faults.gps_lost = True
            return f"{self.name} has lost its GPS fix [Simulation]."
        if fault is FaultKind.RESTORE_GPS:
            self.faults.gps_lost = False
            return f"{self.name} has regained its GPS fix [Simulation]."
        if fault is FaultKind.DELAY_ACK:
            self.faults.ack_delay_seconds = 8.0 if value is None else max(0.0, value)
            return (
                f"{self.name} will delay command acknowledgements by "
                f"{self.faults.ack_delay_seconds:g}s [Simulation]."
            )
        if fault is FaultKind.REFUSE_ACK:
            self.faults.refuse_ack = True
            return f"{self.name} will refuse the next commands [Simulation]."
        if fault is FaultKind.CLEAR_FAULTS:
            self.faults.clear()
            return f"All injected faults cleared on {self.name} [Simulation]."
        raise ValueError(f"unknown fault: {fault}")

    # ------------------------------------------------------------------
    # Flight model
    # ------------------------------------------------------------------
    @property
    def _sleep_seconds(self) -> float:
        """Wall-clock gap between ticks."""
        return self.tick_seconds / self.time_scale

    async def _run(self) -> None:
        try:
            while self._connected:
                await asyncio.sleep(self._sleep_seconds)
                self._advance(self.tick_seconds)
                self._emit()
        except asyncio.CancelledError:  # pragma: no cover - shutdown path
            raise

    def _advance(self, dt: float) -> None:
        climbing = abs(self._target_altitude_m - self._altitude_m) > 0.5

        # --- Vertical movement ---
        if climbing:
            if self._target_altitude_m > self._altitude_m:
                self._altitude_m = min(
                    self._target_altitude_m, self._altitude_m + CLIMB_RATE_MPS * dt
                )
            else:
                self._altitude_m = max(
                    self._target_altitude_m, self._altitude_m - DESCENT_RATE_MPS * dt
                )

        # --- Horizontal movement ---
        moved = 0.0
        if self._returning:
            moved = self._fly_towards(self.home_latitude, self.home_longitude, dt)
            if moved == 0.0 and self._at(self.home_latitude, self.home_longitude):
                self._target_altitude_m = 0.0
                if self._altitude_m <= 0.5:
                    self._armed = False
                    self._flight_mode = "STANDBY"
                    self._returning = False
        elif self._mission_running and self._route:
            if self._hold_remaining > 0:
                self._hold_remaining = max(0.0, self._hold_remaining - dt)
            elif self._waypoint_index < len(self._route):
                target = self._route[self._waypoint_index]
                self._target_altitude_m = target.altitude_m
                moved = self._fly_towards(target.latitude, target.longitude, dt)
                if self._at(target.latitude, target.longitude):
                    self._hold_remaining = target.hold_seconds
                    self._waypoint_index += 1
                    if self._waypoint_index >= len(self._route):
                        # Route finished: hold position and wait for an order.
                        self._mission_running = False
                        self._flight_mode = "LOITER"

        self._ground_speed_mps = moved / dt if dt > 0 else 0.0

        # --- Battery ---
        if self.faults.battery_override is None:
            if climbing:
                drain = DRAIN_PER_SECOND_CLIMB
            elif self._armed and self._altitude_m > 1.0:
                drain = DRAIN_PER_SECOND_CRUISE
            else:
                drain = DRAIN_PER_SECOND_IDLE
            self._battery_percent = max(0.0, self._battery_percent - drain * dt)

    def _fly_towards(self, lat: float, lon: float, dt: float) -> float:
        before = (self._latitude, self._longitude)
        step = self.cruise_speed_mps * dt
        self._heading_deg = bearing_degrees(self._latitude, self._longitude, lat, lon)
        self._latitude, self._longitude = move_towards(
            self._latitude, self._longitude, lat, lon, step
        )
        return haversine_metres(before[0], before[1], self._latitude, self._longitude)

    def _at(self, lat: float, lon: float, tolerance_m: float = 3.0) -> bool:
        return haversine_metres(self._latitude, self._longitude, lat, lon) <= tolerance_m

    # ------------------------------------------------------------------
    # Emitting readings
    # ------------------------------------------------------------------
    def _reading(self, *, stale: bool = False) -> Telemetry:
        if self.faults.gps_lost:
            fix, satellites = GpsFixType.NO_FIX, 0
        elif self._armed:
            fix, satellites = GpsFixType.FIX_3D, self._random.randint(9, 14)
        else:
            fix, satellites = GpsFixType.FIX_3D, self._random.randint(7, 12)

        signal = (
            self.faults.signal_override
            if self.faults.signal_override is not None
            else max(55.0, 98.0 - self._altitude_m * 0.02 - self._random.random() * 4)
        )
        # 4S pack: 16.8 V full, 13.2 V empty, with a little noise.
        voltage = 13.2 + (self._battery_percent / 100.0) * 3.6 + self._random.uniform(-0.05, 0.05)

        return Telemetry(
            latitude=self._latitude,
            longitude=self._longitude,
            altitude_m=self._altitude_m,
            relative_altitude_m=self._altitude_m,
            ground_speed_mps=self._ground_speed_mps,
            heading_deg=self._heading_deg,
            battery_percent=self._battery_percent,
            battery_voltage=voltage,
            signal_percent=signal,
            gps_fix_type=fix,
            satellites=satellites,
            flight_mode=self._flight_mode,
            armed=self._armed,
            is_simulated=True,
            recorded_at=utcnow(),
            is_stale=stale,
        )

    def _stale_reading(self) -> Telemetry:
        if self._latest is not None:
            return self._latest.as_stale()
        return self._reading(stale=True)

    def _emit(self) -> None:
        """Publish a reading, unless the heartbeat has been switched off.

        While the heartbeat is stopped nothing is published and
        ``last_heartbeat_at`` stops advancing, which is exactly what a real radio
        dropout looks like to the watchdog.
        """
        if self.faults.heartbeat_stopped:
            return
        reading = self._reading()
        self._latest = reading
        self._last_heartbeat_at = reading.recorded_at
        for queue in list(self._subscribers):
            try:
                queue.put_nowait(reading)
            except asyncio.QueueFull:  # pragma: no cover - slow consumer
                pass

    # ------------------------------------------------------------------
    def snapshot(self) -> dict[str, Any]:
        """Everything a test or the fault panel needs to see at a glance."""
        return {
            **self.describe(),
            "connected": self._connected,
            "time_scale": self.time_scale,
            "mission_running": self._mission_running,
            "returning_to_launch": self._returning,
            "waypoint_index": self._waypoint_index,
            "faults": self.faults.as_dict(),
            "telemetry": self._latest.to_dict() if self._latest else None,
        }
