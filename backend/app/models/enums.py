"""Enumerations shared by the data model and the API schemas.

Stored as VARCHAR with a CHECK constraint (native_enum=False) so the same
definitions work identically on SQLite and PostgreSQL and so adding a member
is an ordinary migration rather than an ALTER TYPE.
"""
from __future__ import annotations

from enum import StrEnum


class Role(StrEnum):
    ADMIN = "ADMIN"
    COMMANDER = "COMMANDER"
    OPERATOR = "OPERATOR"
    VIEWER = "VIEWER"


class AutopilotType(StrEnum):
    ARDUPILOT = "ARDUPILOT"
    PX4 = "PX4"
    SIMULATOR = "SIMULATOR"


class GpsFixType(StrEnum):
    """Mirrors MAVLINK GPS_FIX_TYPE, narrowed to what an operator must act on."""

    NO_GPS = "NO_GPS"      # no receiver / no signal at all
    NO_FIX = "NO_FIX"      # receiver alive, cannot solve a position
    FIX_2D = "FIX_2D"      # horizontal only - not safe to launch
    FIX_3D = "FIX_3D"      # normal operating fix
    DGPS = "DGPS"
    RTK = "RTK"

    @property
    def is_usable_for_flight(self) -> bool:
        return self in (GpsFixType.FIX_3D, GpsFixType.DGPS, GpsFixType.RTK)


class ConnectionKind(StrEnum):
    SIMULATOR = "SIMULATOR"
    UDP = "UDP"
    TCP = "TCP"
    SERIAL = "SERIAL"


class LinkState(StrEnum):
    ONLINE = "ONLINE"
    OFFLINE = "OFFLINE"
    NEVER_CONNECTED = "NEVER_CONNECTED"


class MissionState(StrEnum):
    DRAFT = "DRAFT"
    READY = "READY"
    ACTIVE = "ACTIVE"
    PAUSED = "PAUSED"
    COMPLETED = "COMPLETED"
    ABORTED = "ABORTED"


class MissionKind(StrEnum):
    PATROL_ROUTE = "PATROL_ROUTE"
    SEARCH_GRID = "SEARCH_GRID"


class VideoSourceKind(StrEnum):
    FILE = "FILE"
    RTSP = "RTSP"
    WEBCAM = "WEBCAM"
    SAMPLE = "SAMPLE"


class DetectionClass(StrEnum):
    PERSON = "PERSON"
    VEHICLE = "VEHICLE"
    FIRE = "FIRE"
    SMOKE = "SMOKE"
    DAMAGED_STRUCTURE = "DAMAGED_STRUCTURE"
    OTHER = "OTHER"


class AlertSeverity(StrEnum):
    INFO = "INFO"
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class AlertState(StrEnum):
    OPEN = "OPEN"
    ACKNOWLEDGED = "ACKNOWLEDGED"
    ESCALATED = "ESCALATED"
    DISMISSED = "DISMISSED"


class AlertActionKind(StrEnum):
    ACKNOWLEDGE = "ACKNOWLEDGE"
    ESCALATE = "ESCALATE"
    DISMISS = "DISMISS"


class ZoneKind(StrEnum):
    RESTRICTED = "RESTRICTED"
    SEARCH_AREA = "SEARCH_AREA"
    SAFE = "SAFE"
    HAZARD = "HAZARD"


class CommandKind(StrEnum):
    ARM = "ARM"
    DISARM = "DISARM"
    TAKEOFF = "TAKEOFF"
    START_MISSION = "START_MISSION"
    PAUSE_MISSION = "PAUSE_MISSION"
    RESUME_MISSION = "RESUME_MISSION"
    RETURN_TO_LAUNCH = "RETURN_TO_LAUNCH"

    @property
    def is_flight_command(self) -> bool:
        """Every command here moves or arms an aircraft, so every one of them
        requires explicit operator confirmation and the drone:command permission."""
        return True


class PreflightCheck(StrEnum):
    """The checks run before a mission may start. All must pass."""

    DRONE_ONLINE = "DRONE_ONLINE"
    BATTERY_SUFFICIENT = "BATTERY_SUFFICIENT"
    GPS_FIX = "GPS_FIX"
    ROUTE_LOADED = "ROUTE_LOADED"
    DRONE_NOT_IN_MAINTENANCE = "DRONE_NOT_IN_MAINTENANCE"
    DRONE_NOT_ON_ANOTHER_MISSION = "DRONE_NOT_ON_ANOTHER_MISSION"
    PILOT_LICENCE_VALID = "PILOT_LICENCE_VALID"


class DroneAvailability(StrEnum):
    """Why a drone can or cannot be assigned to a new mission."""

    AVAILABLE = "AVAILABLE"
    OFFLINE = "OFFLINE"
    BATTERY_TOO_LOW = "BATTERY_TOO_LOW"
    IN_MAINTENANCE = "IN_MAINTENANCE"
    ON_ANOTHER_MISSION = "ON_ANOTHER_MISSION"
    NEVER_CONNECTED = "NEVER_CONNECTED"

    @property
    def can_be_assigned(self) -> bool:
        return self is DroneAvailability.AVAILABLE


class CommandState(StrEnum):
    PENDING = "PENDING"
    SENT = "SENT"
    ACKNOWLEDGED = "ACKNOWLEDGED"
    REJECTED = "REJECTED"
    TIMED_OUT = "TIMED_OUT"
    FAILED = "FAILED"


class FaultKind(StrEnum):
    """Faults the simulator can be told to inject, for testing without hardware.

    These exist so the Offline warning, the low-battery path and the failed
    acknowledgement path can be demonstrated on demand instead of waited for.
    """

    STOP_HEARTBEAT = "STOP_HEARTBEAT"
    RESUME_HEARTBEAT = "RESUME_HEARTBEAT"
    DROP_SIGNAL = "DROP_SIGNAL"
    SET_BATTERY = "SET_BATTERY"
    LOSE_GPS = "LOSE_GPS"
    RESTORE_GPS = "RESTORE_GPS"
    DELAY_ACK = "DELAY_ACK"
    REFUSE_ACK = "REFUSE_ACK"
    CLEAR_FAULTS = "CLEAR_FAULTS"


class AuditAction(StrEnum):
    LOGIN_SUCCESS = "LOGIN_SUCCESS"
    LOGIN_FAILURE = "LOGIN_FAILURE"
    LOGOUT = "LOGOUT"
    TOKEN_REFRESH = "TOKEN_REFRESH"
    TOKEN_REUSE_DETECTED = "TOKEN_REUSE_DETECTED"
    USER_CREATED = "USER_CREATED"
    USER_UPDATED = "USER_UPDATED"
    USER_DEACTIVATED = "USER_DEACTIVATED"
    PERMISSION_DENIED = "PERMISSION_DENIED"
    DRONE_REGISTERED = "DRONE_REGISTERED"
    DRONE_UPDATED = "DRONE_UPDATED"
    DRONE_LINK_LOST = "DRONE_LINK_LOST"
    DRONE_LINK_RECOVERED = "DRONE_LINK_RECOVERED"
    MISSION_CREATED = "MISSION_CREATED"
    MISSION_PREFLIGHT = "MISSION_PREFLIGHT"
    MISSION_STARTED = "MISSION_STARTED"
    MISSION_STOPPED = "MISSION_STOPPED"
    COMMAND_ISSUED = "COMMAND_ISSUED"
    COMMAND_RESULT = "COMMAND_RESULT"
    ALERT_RAISED = "ALERT_RAISED"
    ALERT_ACTION = "ALERT_ACTION"
    ZONE_CREATED = "ZONE_CREATED"
    ZONE_UPDATED = "ZONE_UPDATED"
    ZONE_DELETED = "ZONE_DELETED"
    VIDEO_UPLOADED = "VIDEO_UPLOADED"
    VIEWED_MISSION = "VIEWED_MISSION"
    REPORT_EXPORTED = "REPORT_EXPORTED"
    DEMO_SCENARIO_RUN = "DEMO_SCENARIO_RUN"
    SETTINGS_UPDATED = "SETTINGS_UPDATED"
    MISSION_COMPLETED = "MISSION_COMPLETED"
    DRONE_FAULT_INJECTED = "DRONE_FAULT_INJECTED"
    DRONE_CONNECTED = "DRONE_CONNECTED"
    DRONE_DISCONNECTED = "DRONE_DISCONNECTED"
    REAL_AIRCRAFT_ACKNOWLEDGED = "REAL_AIRCRAFT_ACKNOWLEDGED"
