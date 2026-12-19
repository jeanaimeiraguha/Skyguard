"""Video sources, upload safety, and the detection pipeline wiring.

The model itself is not exercised here - that needs weights and is covered by
the labelled-sample evaluation. What is exercised is everything around it: that
a detection is placed on the ground only when the drone's position, altitude
and GPS fix actually allow it, that a detection which cannot be placed is still
recorded and says why, that zone rules fire from the pipeline, and that an
upload which is not really a video is refused and the refusal is logged.
"""
from __future__ import annotations

import io

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.cv.detector import MappedDetection
from app.models.audit import AuditLog
from app.models.enums import (
    AuditAction,
    DetectionClass,
    GpsFixType,
    Role,
    VideoSourceKind,
    ZoneKind,
)
from app.models.surveillance import Detection, Zone
from app.services import detection_pipeline as pipeline
from app.ws.hub import hub
from tests.conftest import API, make_drone, make_mission

#: The smallest byte sequence that passes the container signature check.
FAKE_MP4 = b"\x00\x00\x00\x20ftypisom" + b"\x00" * 256
FAKE_JPEG = b"\xff\xd8\xff\xe0" + b"\x00" * 128


class StubDetector:
    """Stands in for a loaded model so the wiring can be tested without weights."""

    model_name = "stub.onnx"
    confidence = 0.35

    def __init__(self, found: list[MappedDetection]) -> None:
        self.found = found
        self.calls = 0

    def detect(self, frame):  # noqa: ANN001 - mirrors Detector.detect
        self.calls += 1
        return list(self.found)


def person_at(x: float, y: float, *, confidence: float = 0.81) -> MappedDetection:
    return MappedDetection(
        object_class=DetectionClass.PERSON,
        model_label="person",
        confidence=confidence,
        x=x,
        y=y,
        width=40.0,
        height=90.0,
    )


FLYING = dict(
    frame_width=1280,
    frame_height=720,
    latitude=-1.9441,
    longitude=30.0619,
    altitude_m=40.0,
    heading_deg=0.0,
    gps_fix_type=GpsFixType.FIX_3D,
)


# --- placing a detection on the ground ----------------------------------


def test_a_detection_is_placed_on_the_ground_when_the_drone_knows_where_it_is(
    db: Session,
):
    context = pipeline.FrameContext(**FLYING)
    # Box centre lands at (420, 145): left of frame centre and above it.
    stored, _ = pipeline.record_detections(
        db, found=[person_at(400, 100)], context=context, zones=[]
    )
    assert len(stored) == 1
    detection = stored[0]
    assert detection.has_position
    assert detection.position_source == "nadir_estimate"
    # With the drone heading north, up in the frame is north and left is west.
    assert detection.latitude > FLYING["latitude"]
    assert detection.longitude < FLYING["longitude"]
    # And within the camera footprint, which at 40 m is tens of metres across.
    assert abs(detection.latitude - FLYING["latitude"]) < 0.001


@pytest.mark.parametrize(
    ("override", "expected_reason"),
    [
        ({"latitude": None, "longitude": None}, "no_drone_position"),
        ({"gps_fix_type": GpsFixType.NO_FIX}, "no_gps_fix"),
        ({"altitude_m": None}, "no_altitude"),
        ({"altitude_m": 0.5}, "altitude_too_low"),
        ({"frame_width": 0, "frame_height": 0}, "no_video_dimensions"),
    ],
)
def test_a_detection_that_cannot_be_placed_is_still_recorded_and_says_why(
    db: Session, override: dict, expected_reason: str
):
    context = pipeline.FrameContext(**{**FLYING, **override})
    stored, _ = pipeline.record_detections(
        db, found=[person_at(620, 320)], context=context, zones=[]
    )
    detection = stored[0]
    # Recorded, visible in the timeline and the video - but no map marker.
    assert detection.id is not None
    assert detection.has_position is False
    assert detection.latitude is None
    assert detection.position_source == expected_reason

    payload = pipeline.detection_to_dict(detection)
    assert payload["position_note"] in pipeline.NO_POSITION_REASONS.values()
    assert payload["position_note"] is not None


def test_a_detection_without_a_position_never_invents_one(db: Session):
    """The whole point: no coordinates at all, rather than plausible ones."""
    context = pipeline.FrameContext(frame_width=1280, frame_height=720)
    stored, _ = pipeline.record_detections(
        db, found=[person_at(100, 100)], context=context, zones=[]
    )
    assert (stored[0].latitude, stored[0].longitude) == (None, None)


# --- the pipeline drives the alert rules --------------------------------


def test_a_person_inside_a_restricted_zone_raises_an_alert_through_the_pipeline(
    db: Session, users
):
    zone = Zone(
        name="Restricted perimeter",
        kind=ZoneKind.RESTRICTED,
        polygon=[
            [-1.9460, 30.0600],
            [-1.9460, 30.0640],
            [-1.9420, 30.0640],
            [-1.9420, 30.0600],
        ],
        watch_classes=[str(DetectionClass.PERSON)],
        is_active=True,
        created_by_user_id=users[Role.COMMANDER].id,
    )
    db.add(zone)
    db.commit()

    context = pipeline.FrameContext(**FLYING)
    stored, raised = pipeline.record_detections(
        db, found=[person_at(640, 360)], context=context
    )
    assert len(stored) == 1
    assert len(raised) == 1, "a person inside a watched restricted zone must alert"
    assert raised[0].zone_id == zone.id
    assert raised[0].detection_id == stored[0].id


def test_one_person_in_one_zone_raises_exactly_one_alert(db: Session, users):
    """Alert fatigue is a safety problem, so duplicates are not acceptable."""
    for name in ("Search sector 4", "Restricted perimeter"):
        db.add(
            Zone(
                name=name,
                kind=ZoneKind.SEARCH_AREA if "Search" in name else ZoneKind.RESTRICTED,
                polygon=[
                    [-1.9460, 30.0600],
                    [-1.9460, 30.0640],
                    [-1.9420, 30.0640],
                    [-1.9420, 30.0600],
                ],
                watch_classes=[str(DetectionClass.PERSON)],
                is_active=True,
                created_by_user_id=users[Role.COMMANDER].id,
            )
        )
    db.commit()

    _, raised = pipeline.record_detections(
        db, found=[person_at(640, 360)], context=pipeline.FrameContext(**FLYING)
    )
    assert len(raised) == 1
    assert "Also inside" in raised[0].message


def test_nothing_is_stored_when_the_model_finds_nothing(db: Session):
    stored, raised = pipeline.record_detections(
        db, found=[], context=pipeline.FrameContext(**FLYING), zones=[]
    )
    assert (stored, raised) == ([], [])
    assert db.scalar(select(Detection)) is None


def test_the_threshold_and_model_name_are_stored_with_the_detection(db: Session):
    stub = StubDetector([person_at(620, 320)])
    stored, _ = pipeline.analyse_frame(
        db,
        frame=None,
        context=pipeline.FrameContext(**FLYING),
        detector=stub,
    )
    assert stub.calls == 1
    assert stored[0].model_name == "stub.onnx"
    # Recorded so a reviewer can see the threshold the operator was shown,
    # rather than reinterpreting the record at a different one later.
    assert stored[0].threshold_used == pytest.approx(0.35)


def test_detections_are_published_to_the_live_feed(db: Session):
    hub.reset()
    pipeline.record_detections(
        db, found=[person_at(620, 320)], context=pipeline.FrameContext(**FLYING), zones=[]
    )
    latest = hub.latest("detections")
    assert latest is not None
    assert latest["object_class"] == "PERSON"
    # The overlay is drawn over a video element of unrelated on-screen size, so
    # the box must also be expressed as a fraction of the frame.
    assert 0.0 < latest["box_fraction"]["x"] < 1.0
    assert 0.0 < latest["box_fraction"]["width"] < 1.0


def test_frame_context_uses_height_above_launch_not_above_sea_level(db: Session, users):
    drone = make_drone(db)
    drone.altitude_m = 1607.0  # Kigali is about 1567 m above sea level
    drone.relative_altitude_m = 40.0
    drone.heading_deg = 90.0
    drone.camera_fov_deg = 73.0
    db.commit()

    context = pipeline.context_from_drone(drone, frame_width=1280, frame_height=720)
    assert context.altitude_m == 40.0, (
        "using height above sea level would make the camera footprint 40x too big"
    )
    assert context.heading_deg == 90.0


# --- upload safety ------------------------------------------------------


def test_uploading_real_looking_footage_is_accepted_and_hashed(client, as_role, db):
    response = client.post(
        f"{API}/video/sources/upload",
        headers=as_role(Role.COMMANDER),
        files={"file": ("rooftop.mp4", io.BytesIO(FAKE_MP4), "video/mp4")},
        data={"name": "Rooftop pass"},
    )
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["name"] == "Rooftop pass"
    assert body["original_filename"] == "rooftop.mp4"
    assert len(body["sha256"]) == 64
    # The filesystem path must never be handed to the browser.
    assert body["uri"] == f"source:{body['id']}"


def test_a_renamed_executable_is_refused_and_the_refusal_is_logged(
    client, as_role, db
):
    response = client.post(
        f"{API}/video/sources/upload",
        headers=as_role(Role.COMMANDER),
        files={"file": ("payload.mp4", io.BytesIO(b"MZ\x90\x00" * 64), "video/mp4")},
    )
    assert response.status_code == 400
    assert "does not look like a video" in response.json()["detail"]

    entry = db.scalar(
        select(AuditLog)
        .where(AuditLog.action == AuditAction.VIDEO_UPLOADED)
        .order_by(AuditLog.id.desc())
    )
    assert entry is not None and entry.success is False
    assert "refused" in entry.summary


def test_a_disallowed_extension_is_refused_by_name(client, as_role):
    response = client.post(
        f"{API}/video/sources/upload",
        headers=as_role(Role.COMMANDER),
        files={"file": ("notes.exe", io.BytesIO(FAKE_MP4), "application/octet-stream")},
    )
    assert response.status_code == 400
    assert "not a video Skyguard can read" in response.json()["detail"]


def test_an_empty_file_is_refused(client, as_role):
    response = client.post(
        f"{API}/video/sources/upload",
        headers=as_role(Role.COMMANDER),
        files={"file": ("empty.mp4", io.BytesIO(b""), "video/mp4")},
    )
    assert response.status_code == 400


def test_a_viewer_cannot_upload_footage(client, as_role):
    response = client.post(
        f"{API}/video/sources/upload",
        headers=as_role(Role.VIEWER),
        files={"file": ("rooftop.mp4", io.BytesIO(FAKE_MP4), "video/mp4")},
    )
    assert response.status_code == 403


# --- registering live sources -------------------------------------------


def test_a_phone_camera_can_be_registered_as_a_source(client, as_role):
    response = client.post(
        f"{API}/video/sources",
        headers=as_role(Role.COMMANDER),
        json={"name": "Commander phone", "kind": "WEBCAM"},
    )
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["kind"] == "WEBCAM"


def test_an_rtsp_source_needs_a_real_looking_address(client, as_role):
    bad = client.post(
        f"{API}/video/sources",
        headers=as_role(Role.COMMANDER),
        json={"name": "Perimeter camera", "kind": "RTSP", "uri": "not-a-url"},
    )
    assert bad.status_code == 422

    missing = client.post(
        f"{API}/video/sources",
        headers=as_role(Role.COMMANDER),
        json={"name": "Perimeter camera", "kind": "RTSP"},
    )
    assert missing.status_code == 422

    good = client.post(
        f"{API}/video/sources",
        headers=as_role(Role.COMMANDER),
        json={
            "name": "Perimeter camera",
            "kind": "RTSP",
            "uri": "rtsp://192.168.1.50:554/stream",
        },
    )
    assert good.status_code == 201, good.text
    assert good.json()["uri"] == "rtsp://192.168.1.50:554/stream"


def test_a_file_cannot_be_registered_as_a_stream(client, as_role):
    response = client.post(
        f"{API}/video/sources",
        headers=as_role(Role.COMMANDER),
        json={"name": "Clip", "kind": "FILE", "uri": ""},
    )
    assert response.status_code == 422


def test_sources_are_listed_with_their_detection_counts(client, as_role, db, users):
    client.post(
        f"{API}/video/sources",
        headers=as_role(Role.COMMANDER),
        json={"name": "Commander phone", "kind": "WEBCAM"},
    )
    source = db.scalar(select(__import__("app.models.surveillance", fromlist=["VideoSource"]).VideoSource))
    pipeline.record_detections(
        db,
        found=[person_at(620, 320)],
        context=pipeline.FrameContext(**FLYING),
        video_source=source,
        zones=[],
    )
    response = client.get(f"{API}/video/sources", headers=as_role(Role.VIEWER))
    assert response.status_code == 200
    item = next(i for i in response.json()["items"] if i["id"] == source.id)
    assert item["detection_count"] == 1


# --- detector status and the detections list ----------------------------


def test_detector_status_says_plainly_when_no_model_is_installed(client, as_role):
    response = client.get(f"{API}/detection/status", headers=as_role(Role.VIEWER))
    assert response.status_code == 200, response.text
    body = response.json()
    assert "ready" in body
    if not body["ready"]:
        # Honest failure: a reason the operator can act on, not a silent zero.
        assert body["reason"]
        assert "model" in body["reason"].lower()


def test_detections_can_be_listed_and_filtered(client, as_role, db, users):
    mission = make_mission(db, drone_id=None, creator=users[Role.COMMANDER])
    pipeline.record_detections(
        db,
        found=[person_at(620, 320)],
        context=pipeline.FrameContext(**FLYING),
        mission=mission,
        zones=[],
    )
    pipeline.record_detections(
        db,
        found=[
            MappedDetection(
                object_class=DetectionClass.VEHICLE,
                model_label="truck",
                confidence=0.7,
                x=10.0,
                y=10.0,
                width=100.0,
                height=60.0,
            )
        ],
        context=pipeline.FrameContext(**FLYING),
        mission=mission,
        zones=[],
    )

    everything = client.get(
        f"{API}/detections?mission_id={mission.id}", headers=as_role(Role.VIEWER)
    ).json()
    assert everything["total"] == 2

    people = client.get(
        f"{API}/detections?mission_id={mission.id}&object_class=PERSON",
        headers=as_role(Role.VIEWER),
    ).json()
    assert people["total"] == 1
    assert people["items"][0]["object_class"] == "PERSON"


def test_detections_require_authentication(client):
    assert client.get(f"{API}/detections").status_code == 401
    assert client.get(f"{API}/detection/status").status_code == 401
