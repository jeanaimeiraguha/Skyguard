"""MAVLink adapter: ArduPilot and PX4, real hardware or SITL.

This is the same code path for ArduPilot SITL and for a real airframe. That is
the whole value of running SITL: the protocol handling, mission upload,
command/acknowledgement matching and heartbeat timing exercised on a laptop are
byte-for-byte what will run on the aircraft.

Threading
---------
pymavlink is blocking, so the receive loop runs on its own thread and hands
messages to the event loop. Nothing in the asyncio world ever blocks on a
socket read. Command acknowledgements are matched to futures resolved from that
thread via ``call_soon_threadsafe``.

Safety
------
An adapter whose drone is not simulated refuses to connect unless
``ALLOW_REAL_AIRCRAFT`` is explicitly enabled. SITL and the built-in simulator
are never affected. See ``app.core.config`` for why.
"""
from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections.abc import AsyncIterator
from datetime import datetime, timezone
from typing import Any

from app.adapters.base import (
    CommandResult,
    DroneAdapter,
    DroneAdapterError,
    Telemetry,
    Waypoint,
)
from app.core.config import settings
from app.db.base import utcnow
from app.models.enums import AutopilotType, CommandKind, GpsFixType

log = logging.getLogger(__name__)

#: Rate we ask the autopilot to stream position and status at, in Hz.
STREAM_RATE_HZ = 2

#: ArduPilot copter flight-mode numbers we need by name.
ARDUPILOT_COPTER_MODES = {
    "STABILIZE": 0,
    "GUIDED": 4,
    "LOITER": 5,
    "RTL": 6,
    "AUTO": 3,
    "BRAKE": 17,
}

_GPS_FIX_BY_VALUE = {
    0: GpsFixType.NO_GPS,
    1: GpsFixType.NO_FIX,
    2: GpsFixType.FIX_2D,
    3: GpsFixType.FIX_3D,
    4: GpsFixType.DGPS,
    5: GpsFixType.RTK,
    6: GpsFixType.RTK,
}


class RealAircraftBlocked(DroneAdapterError):
    """Refused: this would command a real aircraft and that is not enabled."""


class MavlinkAdapter(DroneAdapter):
    """One MAVLink link, to SITL or to real hardware."""

    def __init__(
        self,
        *,
        drone_id: int,
        name: str,
        connection_uri: str,
        autopilot: AutopilotType = AutopilotType.ARDUPILOT,
        is_simulated: bool = True,
        source_system: int = 255,
        ack_timeout: float | None = None,
    ) -> None:
        super().__init__(drone_id=drone_id, name=name, connection_uri=connection_uri)
        self.autopilot = autopilot
        self.is_simulated = is_simulated
        self.link_label = "Simulation" if is_simulated else "REAL AIRCRAFT"
        self.source_system = source_system
        self.ack_timeout = (
            ack_timeout if ack_timeout is not None else settings.command_ack_timeout_seconds
        )

        self._connection: Any = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None

        self._last_heartbeat_at: datetime | None = None
        self._latest: Telemetry | None = None
        self._subscribers: list[asyncio.Queue[Telemetry]] = []

        # Partial telemetry, assembled from several MAVLink message types.
        self._state: dict[str, Any] = {
            "latitude": 0.0,
            "longitude": 0.0,
            "altitude_m": 0.0,
            "relative_altitude_m": 0.0,
            "ground_speed_mps": 0.0,
            "heading_deg": 0.0,
            "battery_percent": 0.0,
            "battery_voltage": None,
            "signal_percent": 100.0,
            "gps_fix_type": GpsFixType.NO_GPS,
            "satellites": 0,
            "flight_mode": "UNKNOWN",
            "armed": False,
        }

        self._pending_acks: dict[int, asyncio.Future[int]] = {}
        self._mission_ack: asyncio.Future[int] | None = None
        self._mission_requests: asyncio.Queue[int] | None = None
        self._boot_time_ms: int | None = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def _guard_real_aircraft(self) -> None:
        if self.is_simulated or settings.allow_real_aircraft:
            return
        raise RealAircraftBlocked(
            f"Refusing to open a link to {self.name}: it is registered as a REAL "
            f"aircraft and real-aircraft operation is not enabled on this "
            f"installation. Set ALLOW_REAL_AIRCRAFT=true only on a system that is "
            f"authorised to command a real airframe, with a trained pilot holding a "
            f"physical remote control that can take over at any moment."
        )

    async def connect(self) -> None:
        self._guard_real_aircraft()
        if self._connection is not None:
            return

        from pymavlink import mavutil

        self._loop = asyncio.get_running_loop()
        try:
            connection = await asyncio.to_thread(
                mavutil.mavlink_connection,
                self.connection_uri,
                source_system=self.source_system,
                autoreconnect=True,
            )
        except Exception as exc:  # pragma: no cover - needs a real endpoint
            raise DroneAdapterError(
                f"Could not open MAVLink link {self.connection_uri}: {exc}"
            ) from exc

        self._connection = connection
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._receive_loop, name=f"mavlink-{self.drone_id}", daemon=True
        )
        self._thread.start()

    async def wait_for_heartbeat(self, timeout: float = 30.0) -> bool:
        """Block until the autopilot introduces itself, or give up.

        SITL takes a few seconds to boot, so callers need a way to wait that does
        not involve guessing.
        """
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._last_heartbeat_at is not None:
                return True
            await asyncio.sleep(0.2)
        return False

    async def disconnect(self) -> None:
        self._stop.set()
        thread, self._thread = self._thread, None
        if thread is not None:
            await asyncio.to_thread(thread.join, 3.0)
        connection, self._connection = self._connection, None
        if connection is not None:
            try:
                connection.close()
            except Exception:  # pragma: no cover - driver teardown
                log.debug("Closing MAVLink link raised", exc_info=True)
        self._subscribers.clear()

    @property
    def last_heartbeat_at(self) -> datetime | None:
        return self._last_heartbeat_at

    # ------------------------------------------------------------------
    # Receive loop (background thread)
    # ------------------------------------------------------------------
    def _receive_loop(self) -> None:
        connection = self._connection
        assert connection is not None
        requested_streams = False

        while not self._stop.is_set():
            try:
                message = connection.recv_match(blocking=True, timeout=1.0)
            except Exception:  # pragma: no cover - socket teardown
                if self._stop.is_set():
                    return
                log.debug("MAVLink receive raised", exc_info=True)
                continue
            if message is None:
                continue

            kind = message.get_type()
            if kind == "BAD_DATA":
                continue

            if kind == "HEARTBEAT":
                self._on_heartbeat(message)
                if not requested_streams:
                    self._request_streams()
                    requested_streams = True
            elif kind == "GLOBAL_POSITION_INT":
                self._on_global_position(message)
            elif kind == "GPS_RAW_INT":
                self._on_gps_raw(message)
            elif kind == "SYS_STATUS":
                self._on_sys_status(message)
            elif kind == "BATTERY_STATUS":
                self._on_battery(message)
            elif kind == "VFR_HUD":
                self._on_vfr_hud(message)
            elif kind == "RADIO_STATUS":
                self._on_radio_status(message)
            elif kind == "COMMAND_ACK":
                self._resolve_ack(message)
            elif kind in ("MISSION_REQUEST", "MISSION_REQUEST_INT"):
                self._queue_mission_request(message.seq)
            elif kind == "MISSION_ACK":
                self._resolve_mission_ack(message.type)

    # -- message handlers --------------------------------------------------
    def _on_heartbeat(self, message: Any) -> None:
        from pymavlink import mavutil

        with self._lock:
            self._state["armed"] = bool(
                message.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED
            )
            self._state["flight_mode"] = self._mode_name(message.custom_mode)
        self._last_heartbeat_at = utcnow()
        self._publish()

    def _mode_name(self, custom_mode: int) -> str:
        if self.autopilot is AutopilotType.ARDUPILOT:
            for name, number in ARDUPILOT_COPTER_MODES.items():
                if number == custom_mode:
                    return name
        return f"MODE_{custom_mode}"

    def _on_global_position(self, message: Any) -> None:
        with self._lock:
            self._state["latitude"] = message.lat / 1e7
            self._state["longitude"] = message.lon / 1e7
            self._state["altitude_m"] = message.alt / 1000.0
            self._state["relative_altitude_m"] = message.relative_alt / 1000.0
            self._state["heading_deg"] = (message.hdg / 100.0) if message.hdg != 65535 else 0.0

    def _on_gps_raw(self, message: Any) -> None:
        with self._lock:
            self._state["gps_fix_type"] = _GPS_FIX_BY_VALUE.get(
                message.fix_type, GpsFixType.NO_GPS
            )
            self._state["satellites"] = (
                message.satellites_visible if message.satellites_visible != 255 else 0
            )

    def _on_sys_status(self, message: Any) -> None:
        with self._lock:
            if message.battery_remaining != -1:
                self._state["battery_percent"] = float(message.battery_remaining)
            if message.voltage_battery not in (0, 65535):
                self._state["battery_voltage"] = message.voltage_battery / 1000.0

    def _on_battery(self, message: Any) -> None:
        with self._lock:
            if message.battery_remaining != -1:
                self._state["battery_percent"] = float(message.battery_remaining)

    def _on_vfr_hud(self, message: Any) -> None:
        with self._lock:
            self._state["ground_speed_mps"] = float(message.groundspeed)

    def _on_radio_status(self, message: Any) -> None:
        # rssi is 0-254 on a SiK radio; map it to a percentage for the panel.
        with self._lock:
            self._state["signal_percent"] = round(min(100.0, message.rssi / 2.54), 1)

    # -- telemetry assembly ------------------------------------------------
    def _snapshot(self) -> Telemetry:
        with self._lock:
            state = dict(self._state)
        return Telemetry(
            latitude=state["latitude"],
            longitude=state["longitude"],
            altitude_m=state["altitude_m"],
            relative_altitude_m=state["relative_altitude_m"],
            ground_speed_mps=state["ground_speed_mps"],
            heading_deg=state["heading_deg"],
            battery_percent=state["battery_percent"],
            battery_voltage=state["battery_voltage"],
            signal_percent=state["signal_percent"],
            gps_fix_type=state["gps_fix_type"],
            satellites=state["satellites"],
            flight_mode=state["flight_mode"],
            armed=state["armed"],
            is_simulated=self.is_simulated,
            recorded_at=utcnow(),
        )

    def _publish(self) -> None:
        reading = self._snapshot()
        self._latest = reading
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        loop.call_soon_threadsafe(self._deliver, reading)

    def _deliver(self, reading: Telemetry) -> None:
        for queue in list(self._subscribers):
            try:
                queue.put_nowait(reading)
            except asyncio.QueueFull:  # pragma: no cover - slow consumer
                pass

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
    # Sending
    # ------------------------------------------------------------------
    def _request_streams(self) -> None:
        """Ask the autopilot to stream the messages the dashboard needs."""
        from pymavlink import mavutil

        connection = self._connection
        if connection is None:
            return
        try:
            connection.mav.request_data_stream_send(
                connection.target_system,
                connection.target_component,
                mavutil.mavlink.MAV_DATA_STREAM_ALL,
                STREAM_RATE_HZ,
                1,
            )
        except Exception:  # pragma: no cover - driver glue
            log.debug("Requesting data streams raised", exc_info=True)

    def _resolve_ack(self, message: Any) -> None:
        loop = self._loop
        if loop is None:
            return
        command_id = message.command
        result = message.result

        def _set() -> None:
            future = self._pending_acks.pop(command_id, None)
            if future is not None and not future.done():
                future.set_result(result)

        loop.call_soon_threadsafe(_set)

    def _queue_mission_request(self, seq: int) -> None:
        loop, queue = self._loop, self._mission_requests
        if loop is None or queue is None:
            return
        loop.call_soon_threadsafe(queue.put_nowait, seq)

    def _resolve_mission_ack(self, ack_type: int) -> None:
        loop = self._loop
        if loop is None:
            return

        def _set() -> None:
            future = self._mission_ack
            if future is not None and not future.done():
                future.set_result(ack_type)

        loop.call_soon_threadsafe(_set)

    async def _send_command_long(
        self, command_id: int, *params: float, kind: CommandKind
    ) -> CommandResult:
        """Send COMMAND_LONG and wait for the matching COMMAND_ACK."""
        from pymavlink import mavutil

        connection = self._connection
        if connection is None:
            return CommandResult.failed(kind, "The MAVLink link is not open.")

        loop = asyncio.get_running_loop()
        future: asyncio.Future[int] = loop.create_future()
        self._pending_acks[command_id] = future

        padded = list(params) + [0.0] * (7 - len(params))
        started = time.monotonic()
        try:
            connection.mav.command_long_send(
                connection.target_system,
                connection.target_component,
                command_id,
                0,
                *padded[:7],
            )
        except Exception as exc:
            self._pending_acks.pop(command_id, None)
            return CommandResult.failed(kind, f"Could not transmit the command: {exc}")

        try:
            result = await asyncio.wait_for(future, timeout=self.ack_timeout)
        except TimeoutError:
            self._pending_acks.pop(command_id, None)
            return CommandResult.timed_out(kind, self.ack_timeout)

        latency_ms = int((time.monotonic() - started) * 1000)
        if result == mavutil.mavlink.MAV_RESULT_ACCEPTED:
            return CommandResult.acknowledged(
                kind, latency_ms, f"{kind} acknowledged by {self.name}."
            )
        return CommandResult.rejected(
            kind,
            f"The drone refused {kind}: {_mav_result_name(result)}. "
            f"The command did NOT take effect.",
        )

    async def upload_route(self, route: list[Waypoint]) -> CommandResult:
        """Upload waypoints using the MAVLink mission protocol."""
        from pymavlink import mavutil

        connection = self._connection
        if connection is None:
            return CommandResult.failed(CommandKind.START_MISSION, "The MAVLink link is not open.")
        if not route:
            return CommandResult.rejected(
                CommandKind.START_MISSION, "Refused: the route has no waypoints."
            )

        ordered = sorted(route, key=lambda w: w.seq)
        loop = asyncio.get_running_loop()
        self._mission_requests = asyncio.Queue()
        self._mission_ack = loop.create_future()
        started = time.monotonic()

        # Item 0 is the home position by convention; the autopilot supplies it,
        # but it still has to be sent, so the first real waypoint is index 1.
        items = [ordered[0]] + ordered
        try:
            connection.mav.mission_count_send(
                connection.target_system, connection.target_component, len(items)
            )
        except Exception as exc:
            return CommandResult.failed(
                CommandKind.START_MISSION, f"Could not start the route upload: {exc}"
            )

        try:
            sent = 0
            while sent < len(items):
                seq = await asyncio.wait_for(self._mission_requests.get(), timeout=self.ack_timeout)
                waypoint = items[min(seq, len(items) - 1)]
                connection.mav.mission_item_int_send(
                    connection.target_system,
                    connection.target_component,
                    seq,
                    mavutil.mavlink.MAV_FRAME_GLOBAL_RELATIVE_ALT,
                    mavutil.mavlink.MAV_CMD_NAV_WAYPOINT,
                    0,  # current
                    1,  # autocontinue
                    float(waypoint.hold_seconds),
                    2.0,  # acceptance radius, metres
                    0.0,
                    float("nan"),  # yaw: keep current
                    int(waypoint.latitude * 1e7),
                    int(waypoint.longitude * 1e7),
                    float(waypoint.altitude_m),
                )
                sent += 1

            ack_type = await asyncio.wait_for(self._mission_ack, timeout=self.ack_timeout)
        except TimeoutError:
            return CommandResult.timed_out(CommandKind.START_MISSION, self.ack_timeout)
        finally:
            self._mission_requests = None
            self._mission_ack = None

        if ack_type != mavutil.mavlink.MAV_MISSION_ACCEPTED:
            return CommandResult.rejected(
                CommandKind.START_MISSION,
                f"The autopilot refused the route (code {ack_type}).",
            )

        self._route = ordered
        return CommandResult.acknowledged(
            CommandKind.START_MISSION,
            int((time.monotonic() - started) * 1000),
            f"Route of {len(ordered)} waypoint(s) accepted by {self.name}.",
        )

    async def send_command(
        self, kind: CommandKind, *, parameters: dict[str, Any] | None = None
    ) -> CommandResult:
        from pymavlink import mavutil

        params = parameters or {}
        mav = mavutil.mavlink

        if kind is CommandKind.ARM:
            return await self._send_command_long(
                mav.MAV_CMD_COMPONENT_ARM_DISARM, 1.0, kind=kind
            )
        if kind is CommandKind.DISARM:
            return await self._send_command_long(
                mav.MAV_CMD_COMPONENT_ARM_DISARM, 0.0, kind=kind
            )
        if kind is CommandKind.TAKEOFF:
            altitude = float(params.get("altitude_m", 30.0))
            return await self._send_command_long(
                mav.MAV_CMD_NAV_TAKEOFF, 0, 0, 0, 0, 0, 0, altitude, kind=kind
            )
        if kind is CommandKind.START_MISSION:
            mode = await self._set_mode("AUTO", kind=kind)
            if not mode.accepted:
                return mode
            return await self._send_command_long(
                mav.MAV_CMD_MISSION_START, 0, 0, kind=kind
            )
        if kind is CommandKind.PAUSE_MISSION:
            return await self._set_mode("LOITER", kind=kind)
        if kind is CommandKind.RESUME_MISSION:
            return await self._set_mode("AUTO", kind=kind)
        if kind is CommandKind.RETURN_TO_LAUNCH:
            return await self._send_command_long(
                mav.MAV_CMD_NAV_RETURN_TO_LAUNCH, kind=kind
            )

        return CommandResult.failed(kind, f"{kind} is not supported by this adapter.")

    async def _set_mode(self, mode_name: str, *, kind: CommandKind) -> CommandResult:
        from pymavlink import mavutil

        number = ARDUPILOT_COPTER_MODES.get(mode_name)
        if number is None:
            return CommandResult.failed(kind, f"Unknown flight mode {mode_name}.")
        return await self._send_command_long(
            mavutil.mavlink.MAV_CMD_DO_SET_MODE,
            float(mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED),
            float(number),
            kind=kind,
        )


def _mav_result_name(result: int) -> str:
    from pymavlink import mavutil

    names = {
        mavutil.mavlink.MAV_RESULT_ACCEPTED: "accepted",
        mavutil.mavlink.MAV_RESULT_TEMPORARILY_REJECTED: "temporarily rejected",
        mavutil.mavlink.MAV_RESULT_DENIED: "denied",
        mavutil.mavlink.MAV_RESULT_UNSUPPORTED: "unsupported",
        mavutil.mavlink.MAV_RESULT_FAILED: "failed",
    }
    return names.get(result, f"result code {result}")
