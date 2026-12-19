"""Issuing flight commands, and reporting honestly what happened.

The rule this module exists to enforce: a command is reported as successful only
when the drone acknowledged it. A refusal, a timeout or a dead link is reported
as a FAILURE, in those words, and the audit log records which of the three it
was. Nothing here ever reports optimistically.

Every command also requires two things before anything is transmitted:
* the caller holds ``drone:command`` (checked by the route), and
* the request carries an explicit confirmation flag (checked here).

The confirmation is checked server-side, not just rendered as a dialog, so a
script or a stale browser tab cannot fly an aircraft without someone having
deliberately confirmed it.
"""
from __future__ import annotations

from typing import Any

from fastapi import Request
from sqlalchemy.orm import Session

from app.adapters.base import CommandResult
from app.core.config import settings
from app.db.base import utcnow
from app.models.enums import AuditAction, CommandKind, CommandState
from app.models.fleet import Drone, DroneCommand, Mission
from app.models.identity import User
from app.services import audit
from app.services.drone_link import DroneLinkManager


class CommandError(Exception):
    def __init__(self, message: str, *, status: int = 400, detail: Any = None) -> None:
        super().__init__(message)
        self.message = message
        self.status = status
        self.detail = detail


#: Shown in the confirmation dialog, and repeated in the audit entry so the log
#: records what the operator was told they were approving.
CONFIRMATION_PROMPTS: dict[CommandKind, str] = {
    CommandKind.ARM: "Arm the drone's motors?",
    CommandKind.DISARM: "Disarm the drone's motors?",
    CommandKind.TAKEOFF: "Take off?",
    CommandKind.START_MISSION: "Start the mission and begin flying the route?",
    CommandKind.PAUSE_MISSION: "Pause the mission and hold position?",
    CommandKind.RESUME_MISSION: "Resume the mission from the current waypoint?",
    CommandKind.RETURN_TO_LAUNCH: "Return to launch and land?",
}


def confirmation_prompt(kind: CommandKind, drone: Drone) -> str:
    base = CONFIRMATION_PROMPTS.get(kind, f"Send {kind}?")
    label = "[Simulation]" if drone.is_simulated else "[REAL AIRCRAFT]"
    return f"{label} {drone.name}: {base}"


def _check_real_aircraft_confirmation(drone: Drone, phrase: str | None) -> None:
    """A real airframe needs a second, typed confirmation.

    The ordinary confirmation flag is a click. For an aircraft that can actually
    hurt someone, the operator types a phrase as well, and the installation must
    have real-aircraft operation enabled at all.
    """
    if drone.is_simulated:
        return
    if not settings.allow_real_aircraft:
        raise CommandError(
            f"{drone.name} is registered as a REAL AIRCRAFT and real-aircraft "
            f"operation is not enabled on this installation. No command was sent.",
            status=403,
        )
    expected = settings.real_aircraft_confirmation_phrase
    if (phrase or "").strip() != expected:
        raise CommandError(
            f"{drone.name} is a REAL AIRCRAFT. To send a flight command you must also "
            f'type the confirmation phrase exactly: "{expected}". No command was sent.',
            status=400,
            detail={"required_phrase": expected},
        )


async def issue_command(
    db: Session,
    *,
    manager: DroneLinkManager,
    drone: Drone,
    kind: CommandKind,
    actor: User,
    confirmed: bool,
    mission: Mission | None = None,
    parameters: dict[str, Any] | None = None,
    real_aircraft_phrase: str | None = None,
    request: Request | None = None,
) -> tuple[DroneCommand, CommandResult]:
    """Confirm, send, wait for the acknowledgement, and record the outcome."""
    if not confirmed:
        # Nothing is transmitted. The audit log still notes the attempt, because
        # an unconfirmed command arriving at the server is worth seeing.
        audit.record(
            db,
            action=AuditAction.COMMAND_ISSUED,
            summary=(
                f"{actor.email} attempted {kind} on {drone.name} without confirming; "
                f"nothing was sent"
            ),
            actor=actor,
            subject_type="drone",
            subject_id=drone.id,
            success=False,
            request=request,
            detail={"kind": str(kind), "confirmed": False, "transmitted": False},
        )
        db.commit()
        raise CommandError(
            f"This command was not sent. {confirmation_prompt(kind, drone)} "
            f"Confirm the action to send it.",
            status=400,
            detail={"requires_confirmation": True, "prompt": confirmation_prompt(kind, drone)},
        )

    _check_real_aircraft_confirmation(drone, real_aircraft_phrase)

    command = DroneCommand(
        drone_id=drone.id,
        mission_id=mission.id if mission else None,
        issued_by_user_id=actor.id,
        kind=kind,
        state=CommandState.PENDING,
        operator_confirmed=True,
        is_simulated=drone.is_simulated,
    )
    db.add(command)
    db.flush()

    audit.record(
        db,
        action=AuditAction.COMMAND_ISSUED,
        summary=(
            f"{actor.email} ({actor.role}) confirmed and sent {kind} to {drone.name}"
            + (" [Simulation]" if drone.is_simulated else " [REAL AIRCRAFT]")
        ),
        actor=actor,
        subject_type="drone_command",
        subject_id=command.id,
        request=request,
        detail={
            "kind": str(kind),
            "drone_id": drone.id,
            "drone_name": drone.name,
            "mission_id": mission.id if mission else None,
            "confirmed": True,
            "prompt_shown": confirmation_prompt(kind, drone),
            "is_simulated": drone.is_simulated,
        },
    )
    command.state = CommandState.SENT
    command.sent_at = utcnow()
    db.commit()

    result = await manager.send_command(drone.id, kind, parameters=parameters)

    command.state = result.state
    command.resolved_at = utcnow()
    command.ack_latency_ms = result.latency_ms
    command.failure_reason = None if result.accepted else result.detail

    audit.record(
        db,
        action=AuditAction.COMMAND_RESULT,
        summary=(
            f"{kind} on {drone.name}: "
            + ("ACKNOWLEDGED" if result.accepted else f"FAILED ({result.state})")
            + (f" in {result.latency_ms} ms" if result.latency_ms is not None else "")
        ),
        actor=actor,
        subject_type="drone_command",
        subject_id=command.id,
        success=result.accepted,
        request=request,
        detail={
            "kind": str(kind),
            "state": str(result.state),
            "accepted": result.accepted,
            "detail": result.detail,
            "latency_ms": result.latency_ms,
            "drone_id": drone.id,
            "is_simulated": drone.is_simulated,
        },
    )
    db.commit()
    return command, result


def command_response(command: DroneCommand, result: CommandResult, drone: Drone) -> dict[str, Any]:
    """What the operator is shown. ``succeeded`` is never true without an ack."""
    return {
        "command_id": command.id,
        "kind": str(command.kind),
        "state": str(result.state),
        "succeeded": result.accepted,
        "message": (
            result.detail
            if result.accepted
            else f"The {command.kind} command FAILED. {result.detail}"
        ),
        "latency_ms": result.latency_ms,
        "drone_id": drone.id,
        "drone_name": drone.name,
        "is_simulated": drone.is_simulated,
        "link_label": "Simulation" if drone.is_simulated else "REAL AIRCRAFT",
        "issued_at": command.created_at.isoformat() if command.created_at else None,
        "resolved_at": command.resolved_at.isoformat() if command.resolved_at else None,
    }
