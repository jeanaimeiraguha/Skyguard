"""Role-based access control: one explicit permission matrix.

Why a matrix rather than per-route role lists: with role lists the question
"can an Operator send a flight command?" is answered in a dozen places and one
missed route is a hole. Here every capability is named once, each role's set is
declared once, and the routes ask for a *permission*. A test asserts the
critical invariants (notably that only Admin and Commander may ever send a
flight command).
"""
from __future__ import annotations

from enum import StrEnum

from app.models.enums import Role


class Permission(StrEnum):
    # --- Users and system administration ---
    USER_MANAGE = "user:manage"
    SETTINGS_MANAGE = "settings:manage"
    AUDIT_READ = "audit:read"

    # --- Drones ---
    DRONE_REGISTER = "drone:register"
    DRONE_READ = "drone:read"
    DRONE_COMMAND = "drone:command"  # flight commands - never Operator/Viewer

    # --- Missions ---
    MISSION_READ = "mission:read"
    MISSION_CREATE = "mission:create"
    MISSION_CONTROL = "mission:control"  # start / pause / stop

    # --- Video and detection ---
    VIDEO_READ = "video:read"
    VIDEO_UPLOAD = "video:upload"
    DETECTION_READ = "detection:read"
    DETECTION_CONFIGURE = "detection:configure"

    # --- Alerts and zones ---
    ALERT_READ = "alert:read"
    ALERT_ACTION = "alert:action"  # acknowledge / escalate / dismiss
    ZONE_READ = "zone:read"
    ZONE_MANAGE = "zone:manage"

    # --- Replay and reporting ---
    REPLAY_READ = "replay:read"
    REPORT_EXPORT = "report:export"

    # --- Demo ---
    DEMO_RUN = "demo:run"


# Read-only capabilities every signed-in user has, including Viewer.
_VIEWER: frozenset[Permission] = frozenset(
    {
        Permission.DRONE_READ,
        Permission.MISSION_READ,
        Permission.VIDEO_READ,
        Permission.DETECTION_READ,
        Permission.ALERT_READ,
        Permission.ZONE_READ,
        Permission.REPLAY_READ,
    }
)

# Operator: handles alerts and feeds the detection pipeline. No flight control.
_OPERATOR: frozenset[Permission] = _VIEWER | frozenset(
    {
        Permission.ALERT_ACTION,
        Permission.VIDEO_UPLOAD,
        Permission.ZONE_MANAGE,
        Permission.REPORT_EXPORT,
    }
)

# Commander: runs missions and sends flight commands.
_COMMANDER: frozenset[Permission] = _OPERATOR | frozenset(
    {
        Permission.DRONE_COMMAND,
        Permission.MISSION_CREATE,
        Permission.MISSION_CONTROL,
        Permission.DETECTION_CONFIGURE,
        Permission.AUDIT_READ,
        Permission.DEMO_RUN,
    }
)

# Admin: everything, including user and drone administration.
_ADMIN: frozenset[Permission] = _COMMANDER | frozenset(
    {
        Permission.USER_MANAGE,
        Permission.SETTINGS_MANAGE,
        Permission.DRONE_REGISTER,
    }
)

ROLE_PERMISSIONS: dict[Role, frozenset[Permission]] = {
    Role.VIEWER: _VIEWER,
    Role.OPERATOR: _OPERATOR,
    Role.COMMANDER: _COMMANDER,
    Role.ADMIN: _ADMIN,
}

# Capabilities that must never be granted to these roles, asserted by tests and
# re-checked at import time so a careless edit to the sets above fails loudly.
FORBIDDEN: dict[Role, frozenset[Permission]] = {
    Role.VIEWER: frozenset(
        {
            Permission.DRONE_COMMAND,
            Permission.MISSION_CONTROL,
            Permission.MISSION_CREATE,
            Permission.ALERT_ACTION,
            Permission.ZONE_MANAGE,
            Permission.USER_MANAGE,
            Permission.VIDEO_UPLOAD,
        }
    ),
    Role.OPERATOR: frozenset(
        {
            Permission.DRONE_COMMAND,
            Permission.MISSION_CONTROL,
            Permission.MISSION_CREATE,
            Permission.USER_MANAGE,
            Permission.SETTINGS_MANAGE,
            Permission.DRONE_REGISTER,
        }
    ),
    Role.COMMANDER: frozenset(
        {
            Permission.USER_MANAGE,
            Permission.SETTINGS_MANAGE,
            Permission.DRONE_REGISTER,
        }
    ),
}


def has_permission(role: Role, permission: Permission) -> bool:
    return permission in ROLE_PERMISSIONS.get(role, frozenset())


def permissions_for(role: Role) -> list[str]:
    """Sorted permission strings, sent to the UI so it can hide what it must."""
    return sorted(str(p) for p in ROLE_PERMISSIONS.get(role, frozenset()))


def _self_check() -> None:
    for role, banned in FORBIDDEN.items():
        overlap = ROLE_PERMISSIONS[role] & banned
        if overlap:
            raise RuntimeError(
                f"RBAC misconfiguration: {role} must never hold "
                f"{sorted(str(p) for p in overlap)}"
            )


_self_check()
