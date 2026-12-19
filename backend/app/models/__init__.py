"""Model package.

Importing this module imports every mapped class, which is what Alembic's
``target_metadata`` and ``Base.metadata.create_all`` need in order to see the
full schema.
"""
from app.models.audit import AuditLog
from app.models.enums import (
    AlertActionKind,
    AlertSeverity,
    AlertState,
    AuditAction,
    AutopilotType,
    CommandKind,
    CommandState,
    ConnectionKind,
    DetectionClass,
    LinkState,
    MissionKind,
    MissionState,
    Role,
    VideoSourceKind,
    ZoneKind,
)
from app.models.identity import RefreshToken, User

__all__ = [
    "AlertActionKind",
    "AlertSeverity",
    "AlertState",
    "AuditAction",
    "AuditLog",
    "AutopilotType",
    "CommandKind",
    "CommandState",
    "ConnectionKind",
    "DetectionClass",
    "LinkState",
    "MissionKind",
    "MissionState",
    "RefreshToken",
    "Role",
    "User",
    "VideoSourceKind",
    "ZoneKind",
]
