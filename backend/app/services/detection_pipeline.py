"""From a video frame to a stored detection, a map marker and an alert.

This is the join between the computer-vision side and the operational side. One
frame goes in; what comes out is a list of detections that were above the
confidence threshold, each one placed on the ground if - and only if - the
drone's position, altitude and GPS fix made that possible, plus any alerts the
zone rules raised.

Two decisions are deliberate and load-bearing:

* A detection with no usable ground position is still recorded and still shown
  in the video and the timeline. It just does not get a map marker, and it
  carries the reason why. Inventing a position would send a rescue team to a
  place where nobody is.
* The threshold is applied in the detector, before anything is stored. Nothing
  below it ever reaches the database, so the record cannot be reinterpreted
  later at a threshold the operator was never shown.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Sequence

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.cv.detector import MappedDetection, get_detector
from app.cv.projection import CameraModel, project_box_to_ground, why_no_position
from app.db.base import utcnow
from app.models.enums import GpsFixType
from app.models.fleet import Drone, Mission
from app.models.surveillance import Alert, Detection, VideoSource, Zone
from app.services import alerts as alert_service
from app.ws.hub import hub

log = logging.getLogger(__name__)

#: Plain-language versions of the reasons a detection has no map marker, so the
#: dashboard can say why instead of showing an empty field.
NO_POSITION_REASONS: dict[str, str] = {
    "no_drone_position": "The drone has not reported a position, so this cannot be placed on the map.",
    "no_gps_fix": "The drone has no usable GPS fix, so this cannot be placed on the map.",
    "no_altitude": "The drone has not reported an altitude, so this cannot be placed on the map.",
    "altitude_too_low": "The drone is too low for the camera footprint to be worked out.",
    "no_video_dimensions": "The frame size is unknown, so the camera footprint cannot be worked out.",
    "unknown": "This detection could not be placed on the map.",
}


@dataclass(frozen=True, slots=True)
class FrameContext:
    """Everything about the moment a frame was captured.

    Passed in rather than read from the drone row, because a frame belongs to
    the instant it was taken - by the time it has been analysed the drone has
    moved, and projecting a box using a newer position puts the marker in the
    wrong place.
    """

    frame_number: int = 0
    video_timestamp_seconds: float = 0.0
    frame_width: int = 0
    frame_height: int = 0
    captured_at: datetime | None = None
    latitude: float | None = None
    longitude: float | None = None
    altitude_m: float | None = None
    heading_deg: float = 0.0
    gps_fix_type: GpsFixType | None = None
    horizontal_fov_deg: float | None = None
    is_simulated: bool = True

    @property
    def gps_is_usable(self) -> bool:
        return bool(self.gps_fix_type and self.gps_fix_type.is_usable_for_flight)


def context_from_drone(
    drone: Drone | None,
    *,
    frame_number: int = 0,
    video_timestamp_seconds: float = 0.0,
    frame_width: int = 0,
    frame_height: int = 0,
    captured_at: datetime | None = None,
) -> FrameContext:
    """Build a frame context from a drone's last reported telemetry."""
    if drone is None:
        return FrameContext(
            frame_number=frame_number,
            video_timestamp_seconds=video_timestamp_seconds,
            frame_width=frame_width,
            frame_height=frame_height,
            captured_at=captured_at,
        )
    return FrameContext(
        frame_number=frame_number,
        video_timestamp_seconds=video_timestamp_seconds,
        frame_width=frame_width,
        frame_height=frame_height,
        captured_at=captured_at,
        latitude=drone.latitude,
        longitude=drone.longitude,
        # Height above launch is what the camera footprint depends on, not height
        # above sea level.
        altitude_m=drone.relative_altitude_m
        if getattr(drone, "relative_altitude_m", None) is not None
        else drone.altitude_m,
        heading_deg=drone.heading_deg or 0.0,
        gps_fix_type=drone.gps_fix_type,
        horizontal_fov_deg=drone.camera_fov_deg,
        is_simulated=drone.is_simulated,
    )


def _place_on_ground(
    detection: MappedDetection, context: FrameContext
) -> tuple[float | None, float | None, str, float | None]:
    """Return (latitude, longitude, position_source, accuracy_m)."""
    if context.frame_width <= 0 or context.frame_height <= 0:
        return None, None, "no_video_dimensions", None

    camera = CameraModel(
        frame_width=context.frame_width,
        frame_height=context.frame_height,
        **(
            {"horizontal_fov_deg": context.horizontal_fov_deg}
            if context.horizontal_fov_deg
            else {}
        ),
    )
    centre_x, centre_y = detection.centre
    placed = project_box_to_ground(
        box_centre_x=centre_x,
        box_centre_y=centre_y,
        camera=camera,
        drone_latitude=context.latitude,
        drone_longitude=context.longitude,
        altitude_m=context.altitude_m,
        heading_deg=context.heading_deg,
        gps_is_usable=context.gps_is_usable,
    )
    if placed is None:
        return (
            None,
            None,
            why_no_position(
                drone_latitude=context.latitude,
                altitude_m=context.altitude_m,
                gps_is_usable=context.gps_is_usable,
            ),
            None,
        )
    return placed.latitude, placed.longitude, placed.source, placed.accuracy_m


def detection_to_dict(
    detection: Detection,
    *,
    frame_width: int | None = None,
    frame_height: int | None = None,
    accuracy_m: float | None = None,
) -> dict[str, Any]:
    """The shape the dashboard and the websocket feed both use.

    The box is given in pixels *and* as a fraction of the frame, because the
    overlay is drawn over a video element whose on-screen size has nothing to do
    with the frame's pixel size.
    """
    payload: dict[str, Any] = {
        "id": detection.id,
        "mission_id": detection.mission_id,
        "drone_id": detection.drone_id,
        "video_source_id": detection.video_source_id,
        "detected_at": detection.detected_at.isoformat(),
        "video_timestamp_seconds": round(detection.video_timestamp_seconds, 2),
        "frame_number": detection.frame_number,
        "object_class": str(detection.object_class),
        "model_label": detection.model_label,
        "confidence": round(detection.confidence, 3),
        "box": {
            "x": round(detection.box_x, 1),
            "y": round(detection.box_y, 1),
            "width": round(detection.box_width, 1),
            "height": round(detection.box_height, 1),
        },
        "latitude": detection.latitude,
        "longitude": detection.longitude,
        "has_position": detection.has_position,
        "position_source": detection.position_source,
        "position_accuracy_m": accuracy_m,
        "position_note": (
            None
            if detection.has_position
            else NO_POSITION_REASONS.get(
                detection.position_source or "unknown", NO_POSITION_REASONS["unknown"]
            )
        ),
        "is_simulated": detection.is_simulated,
        "model_name": detection.model_name,
        "threshold_used": detection.threshold_used,
    }
    if frame_width and frame_height:
        payload["box_fraction"] = {
            "x": round(detection.box_x / frame_width, 5),
            "y": round(detection.box_y / frame_height, 5),
            "width": round(detection.box_width / frame_width, 5),
            "height": round(detection.box_height / frame_height, 5),
        }
        payload["frame_width"] = frame_width
        payload["frame_height"] = frame_height
    return payload


def record_detections(
    db: Session,
    *,
    found: Sequence[MappedDetection],
    context: FrameContext,
    video_source: VideoSource | None = None,
    mission: Mission | None = None,
    drone: Drone | None = None,
    model_name: str | None = None,
    threshold_used: float | None = None,
    zones: Sequence[Zone] | None = None,
    publish: bool = True,
    commit: bool = True,
) -> tuple[list[Detection], list[Alert]]:
    """Persist detections, place them on the ground, and run the alert rules."""
    if zones is None:
        zones = list(db.scalars(select(Zone).where(Zone.is_active.is_(True))))

    moment = context.captured_at or utcnow()
    stored: list[Detection] = []
    accuracies: dict[int, float | None] = {}

    for item in found:
        latitude, longitude, source, accuracy = _place_on_ground(item, context)
        detection = Detection(
            video_source_id=video_source.id if video_source else None,
            mission_id=mission.id if mission else None,
            drone_id=drone.id if drone else None,
            detected_at=moment,
            video_timestamp_seconds=context.video_timestamp_seconds,
            frame_number=context.frame_number,
            object_class=item.object_class,
            model_label=item.model_label,
            confidence=item.confidence,
            box_x=item.x,
            box_y=item.y,
            box_width=item.width,
            box_height=item.height,
            latitude=latitude,
            longitude=longitude,
            position_source=source,
            is_simulated=context.is_simulated,
            model_name=model_name,
            threshold_used=threshold_used,
        )
        db.add(detection)
        stored.append(detection)
        accuracies[id(detection)] = accuracy

    if not stored:
        return [], []

    db.flush()

    raised: list[Alert] = []
    for detection in stored:
        match = alert_service.evaluate(detection, zones)
        if match is not None:
            raised.append(
                alert_service.raise_alert(
                    db, detection=detection, match=match, commit=False
                )
            )

    if commit:
        db.commit()
        for detection in stored:
            db.refresh(detection)
        for alert in raised:
            db.refresh(alert)

    if publish:
        # publish_soon, not publish: this runs in synchronous request code, and
        # hub.publish is a coroutine. Fanning out to the live dashboard must
        # never be what makes a detection fail to be recorded.
        for detection in stored:
            hub.publish_soon(
                "detections",
                detection_to_dict(
                    detection,
                    frame_width=context.frame_width or None,
                    frame_height=context.frame_height or None,
                    accuracy_m=accuracies.get(id(detection)),
                ),
            )
        for alert in raised:
            hub.publish_soon("alerts", alert_service.alert_to_dict(alert))

    return stored, raised


def analyse_frame(
    db: Session,
    frame: Any,
    *,
    context: FrameContext,
    video_source: VideoSource | None = None,
    mission: Mission | None = None,
    drone: Drone | None = None,
    detector: Any = None,
    publish: bool = True,
    commit: bool = True,
) -> tuple[list[Detection], list[Alert]]:
    """Run the model on one frame and record whatever it found.

    ``detector`` is injectable so the wiring can be tested without loading
    weights; in production it is the shared cached detector.
    """
    engine = detector if detector is not None else get_detector()
    found = engine.detect(frame)
    return record_detections(
        db,
        found=found,
        context=context,
        video_source=video_source,
        mission=mission,
        drone=drone,
        model_name=getattr(engine, "model_name", None),
        threshold_used=getattr(engine, "confidence", None),
        publish=publish,
        commit=commit,
    )
