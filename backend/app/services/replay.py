"""Replaying a past mission.

A replay is assembled from what was actually recorded: the telemetry samples
written once per second while the mission was active, the detections the model
produced, the alerts those detections raised, the operator decisions taken on
them, and the commands sent. Nothing is reconstructed or interpolated - if the
link was down for twenty seconds there is a twenty-second gap, and the gap is
reported rather than smoothed over.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.geo import route_length_metres
from app.models.enums import MissionState
from app.models.fleet import Drone, DroneCommand, FlightLog, Mission, TelemetrySample
from app.models.identity import User
from app.models.surveillance import Alert, Detection
from app.services.missions import route_waypoints

#: A gap longer than this between consecutive samples is called out, because it
#: means the link was down or the recorder stopped - the map must not draw a
#: straight line across it as though the drone flew that path.
GAP_THRESHOLD_SECONDS = 5.0


@dataclass(frozen=True, slots=True)
class TimelineGap:
    after_seconds: float
    duration_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "after_seconds": round(self.after_seconds, 1),
            "duration_seconds": round(self.duration_seconds, 1),
            "note": (
                f"No telemetry for {self.duration_seconds:.0f} s - the link was "
                f"down. The track is not drawn across this gap."
            ),
        }


class ReplayError(Exception):
    def __init__(self, message: str, *, status: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status = status


def _offset(start: datetime, moment: datetime) -> float:
    return max(0.0, (moment - start).total_seconds())


def build_replay(db: Session, *, mission: Mission) -> dict[str, Any]:
    """Everything needed to play a mission back on the dashboard."""
    if mission.started_at is None:
        raise ReplayError(
            f"Mission \"{mission.name}\" was never started, so there is nothing to "
            f"replay.",
            status=409,
        )

    start = mission.started_at
    end = mission.ended_at

    samples = list(
        db.scalars(
            select(TelemetrySample)
            .where(TelemetrySample.mission_id == mission.id)
            .order_by(TelemetrySample.recorded_at)
        )
    )
    detections = list(
        db.scalars(
            select(Detection)
            .where(Detection.mission_id == mission.id)
            .order_by(Detection.detected_at)
        )
    )
    alerts = list(
        db.scalars(
            select(Alert).where(Alert.mission_id == mission.id).order_by(Alert.created_at)
        )
    )
    commands = list(
        db.scalars(
            select(DroneCommand)
            .where(DroneCommand.mission_id == mission.id)
            .order_by(DroneCommand.created_at)
        )
    )
    flight_log = db.scalar(select(FlightLog).where(FlightLog.mission_id == mission.id))
    drone = db.get(Drone, mission.drone_id) if mission.drone_id else None
    pilot = db.get(User, mission.started_by_user_id) if mission.started_by_user_id else None

    # --- Track, with gaps preserved ---
    track: list[dict[str, Any]] = []
    gaps: list[TimelineGap] = []
    previous: TelemetrySample | None = None
    for sample in samples:
        offset = _offset(start, sample.recorded_at)
        if previous is not None:
            delta = (sample.recorded_at - previous.recorded_at).total_seconds()
            if delta > GAP_THRESHOLD_SECONDS:
                gaps.append(
                    TimelineGap(
                        after_seconds=_offset(start, previous.recorded_at),
                        duration_seconds=delta,
                    )
                )
        track.append(
            {
                "t": round(offset, 1),
                "recorded_at": sample.recorded_at.isoformat(),
                "latitude": sample.latitude,
                "longitude": sample.longitude,
                "altitude_m": round(sample.relative_altitude_m, 1),
                "ground_speed_mps": round(sample.ground_speed_mps, 1),
                "heading_deg": round(sample.heading_deg, 1),
                "battery_percent": round(sample.battery_percent, 1),
                "signal_percent": round(sample.signal_percent, 1),
                "gps_fix_type": str(sample.gps_fix_type),
                "satellites": sample.satellites,
                "flight_mode": sample.flight_mode,
                "armed": sample.armed,
                "is_simulated": sample.is_simulated,
                # True whenever this leg follows a gap, so the renderer knows not
                # to connect it to the previous point.
                "starts_new_leg": bool(
                    previous is not None
                    and (sample.recorded_at - previous.recorded_at).total_seconds()
                    > GAP_THRESHOLD_SECONDS
                ),
            }
        )
        previous = sample

    duration = (
        (end - start).total_seconds()
        if end is not None
        else (samples[-1].recorded_at - start).total_seconds()
        if samples
        else 0.0
    )

    flown = route_length_metres([(s.latitude, s.longitude) for s in samples])

    return {
        "mission": {
            "id": mission.id,
            "name": mission.name,
            "kind": str(mission.kind),
            "state": str(mission.state),
            "started_at": start.isoformat(),
            "ended_at": end.isoformat() if end else None,
            "duration_seconds": round(duration, 1),
            "area_of_interest": mission.area_of_interest,
            "planned_route": [w.to_dict() for w in route_waypoints(mission)],
        },
        "drone": (
            {
                "id": drone.id,
                "name": drone.name,
                "autopilot_type": str(drone.autopilot_type),
                "is_simulated": drone.is_simulated,
                "link_label": "Simulation" if drone.is_simulated else "REAL AIRCRAFT",
            }
            if drone
            else None
        ),
        "pilot": ({"id": pilot.id, "name": pilot.full_name} if pilot else None),
        # Denormalised onto the replay so a recording can be shown as simulated
        # without having to trust that the drone record was not edited since.
        "is_simulated": (
            samples[0].is_simulated if samples else (drone.is_simulated if drone else True)
        ),
        "track": track,
        "gaps": [gap.to_dict() for gap in gaps],
        "detections": [
            {
                "t": round(_offset(start, d.detected_at), 1),
                "id": d.id,
                "detected_at": d.detected_at.isoformat(),
                "object_class": str(d.object_class),
                "model_label": d.model_label,
                "confidence": round(d.confidence, 3),
                "box": {
                    "x": d.box_x,
                    "y": d.box_y,
                    "width": d.box_width,
                    "height": d.box_height,
                },
                "latitude": d.latitude,
                "longitude": d.longitude,
                "has_position": d.has_position,
                "position_source": d.position_source,
                "video_timestamp_seconds": d.video_timestamp_seconds,
                "frame_number": d.frame_number,
                "is_simulated": d.is_simulated,
            }
            for d in detections
        ],
        "alerts": [
            {
                "t": round(_offset(start, a.created_at), 1) if a.created_at else 0.0,
                "id": a.id,
                "rule": a.rule,
                "title": a.title,
                "message": a.message,
                "severity": str(a.severity),
                "state": str(a.state),
                "latitude": a.latitude,
                "longitude": a.longitude,
                "detection_id": a.detection_id,
                "history": [action.to_dict() for action in a.actions],
            }
            for a in alerts
        ],
        "commands": [
            {
                "t": round(_offset(start, c.created_at), 1) if c.created_at else 0.0,
                "id": c.id,
                "kind": str(c.kind),
                "state": str(c.state),
                "succeeded": c.succeeded,
                "operator_confirmed": c.operator_confirmed,
                "failure_reason": c.failure_reason,
                "latency_ms": c.ack_latency_ms,
            }
            for c in commands
        ],
        "flight_log": (
            {
                "duration_seconds": flight_log.duration_seconds,
                "distance_meters": flight_log.distance_meters,
                "max_altitude_m": flight_log.max_altitude_m,
                "start_battery_percent": flight_log.start_battery_percent,
                "end_battery_percent": flight_log.end_battery_percent,
                "waypoints_reached": flight_log.waypoints_reached,
                "outcome": flight_log.outcome,
                "pilot_name": flight_log.pilot_name,
                "drone_name": flight_log.drone_name,
                "is_simulated": flight_log.is_simulated,
            }
            if flight_log
            else None
        ),
        "summary": {
            "samples": len(samples),
            "detections": len(detections),
            "alerts": len(alerts),
            "commands": len(commands),
            "failed_commands": sum(1 for c in commands if not c.succeeded),
            "gaps": len(gaps),
            "distance_flown_m": round(flown, 1),
            "max_altitude_m": round(
                max((s.relative_altitude_m for s in samples), default=0.0), 1
            ),
            "battery_used_percent": (
                round(samples[0].battery_percent - samples[-1].battery_percent, 1)
                if len(samples) >= 2
                else None
            ),
            "detections_by_class": _count_by_class(detections),
        },
    }


def _count_by_class(detections: list[Detection]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for detection in detections:
        key = str(detection.object_class)
        counts[key] = counts.get(key, 0) + 1
    return counts


def list_replayable(
    db: Session, *, limit: int = 50, offset: int = 0
) -> list[dict[str, Any]]:
    """Missions that have actually been flown, so there is something to play."""
    rows = list(
        db.scalars(
            select(Mission)
            .where(
                Mission.started_at.is_not(None),
                Mission.state.in_(
                    [MissionState.COMPLETED, MissionState.ABORTED, MissionState.ACTIVE,
                     MissionState.PAUSED]
                ),
            )
            .order_by(Mission.started_at.desc())
            .limit(limit)
            .offset(offset)
        )
    )
    result: list[dict[str, Any]] = []
    for mission in rows:
        drone = db.get(Drone, mission.drone_id) if mission.drone_id else None
        sample_count = (
            db.scalar(
                select(TelemetrySample.id)
                .where(TelemetrySample.mission_id == mission.id)
                .limit(1)
            )
            is not None
        )
        result.append(
            {
                "id": mission.id,
                "name": mission.name,
                "state": str(mission.state),
                "started_at": mission.started_at.isoformat() if mission.started_at else None,
                "ended_at": mission.ended_at.isoformat() if mission.ended_at else None,
                "drone_name": drone.name if drone else None,
                "is_simulated": drone.is_simulated if drone else True,
                "has_recording": sample_count,
            }
        )
    return result
