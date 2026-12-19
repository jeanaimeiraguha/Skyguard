"""The parts of the detection pipeline that do not need a loaded model.

Ground projection and class mapping are the two places where a mistake puts a
marker in the wrong place or reports the wrong kind of object, so both are
tested directly rather than only through the pipeline.
"""
from __future__ import annotations

import pytest

from app.core.geo import bearing_degrees, haversine_metres
from app.cv.detector import (
    CLASSES_REQUIRING_A_SPECIALIST_MODEL,
    Detector,
    DetectorUnavailable,
    map_label,
)
from app.cv.projection import (
    MIN_USEFUL_ALTITUDE_M,
    CameraModel,
    offset_position,
    project_box_to_ground,
    why_no_position,
)
from app.models.enums import DetectionClass

HOME = (-1.9441, 30.0619)
CAMERA = CameraModel(frame_width=1920, frame_height=1080)


# ==========================================================================
# Camera geometry
# ==========================================================================
def test_the_vertical_field_of_view_follows_from_the_aspect_ratio() -> None:
    assert CAMERA.aspect_ratio == pytest.approx(16 / 9, abs=0.01)
    # A 73 degree horizontal view on a 16:9 sensor is about 45 degrees vertically.
    assert CAMERA.vertical_fov_deg == pytest.approx(45.2, abs=0.5)


def test_the_ground_footprint_grows_in_proportion_to_altitude() -> None:
    width_50, height_50 = CAMERA.ground_footprint_m(50)
    width_100, height_100 = CAMERA.ground_footprint_m(100)
    assert width_100 == pytest.approx(width_50 * 2, rel=1e-6)
    assert height_100 == pytest.approx(height_50 * 2, rel=1e-6)
    # Sanity against reality: a small drone at 50 m sees a strip tens of metres wide.
    assert 60 < width_50 < 90


def test_metres_per_pixel_is_centimetre_scale_at_survey_altitude() -> None:
    assert CAMERA.metres_per_pixel(50) == pytest.approx(0.0385, abs=0.002)


# ==========================================================================
# Projection
# ==========================================================================
def test_a_box_in_the_centre_of_the_frame_is_directly_below_the_drone() -> None:
    projected = project_box_to_ground(
        box_centre_x=CAMERA.frame_width / 2,
        box_centre_y=CAMERA.frame_height / 2,
        camera=CAMERA,
        drone_latitude=HOME[0],
        drone_longitude=HOME[1],
        altitude_m=50,
        heading_deg=0,
    )
    assert projected is not None
    assert haversine_metres(*HOME, projected.latitude, projected.longitude) < 0.01


@pytest.mark.parametrize(
    ("heading", "expected_bearing"),
    [(0.0, 0.0), (90.0, 90.0), (180.0, 180.0), (270.0, 270.0)],
)
def test_the_top_of_the_frame_lies_along_the_drones_heading(
    heading: float, expected_bearing: float
) -> None:
    """With a nadir camera, 'up' in the image is the direction of travel."""
    projected = project_box_to_ground(
        box_centre_x=CAMERA.frame_width / 2,
        box_centre_y=0,
        camera=CAMERA,
        drone_latitude=HOME[0],
        drone_longitude=HOME[1],
        altitude_m=50,
        heading_deg=heading,
    )
    assert projected is not None
    actual = bearing_degrees(*HOME, projected.latitude, projected.longitude)
    assert actual == pytest.approx(expected_bearing, abs=1.0)


def test_the_offset_from_centre_is_half_the_footprint_at_the_frame_edge() -> None:
    _width, height = CAMERA.ground_footprint_m(50)
    projected = project_box_to_ground(
        box_centre_x=CAMERA.frame_width / 2,
        box_centre_y=0,
        camera=CAMERA,
        drone_latitude=HOME[0],
        drone_longitude=HOME[1],
        altitude_m=50,
        heading_deg=0,
    )
    distance = haversine_metres(*HOME, projected.latitude, projected.longitude)
    assert distance == pytest.approx(height / 2, rel=0.02)


def test_reported_accuracy_degrades_with_altitude() -> None:
    low = project_box_to_ground(
        box_centre_x=960, box_centre_y=540, camera=CAMERA,
        drone_latitude=HOME[0], drone_longitude=HOME[1], altitude_m=30,
    )
    high = project_box_to_ground(
        box_centre_x=960, box_centre_y=540, camera=CAMERA,
        drone_latitude=HOME[0], drone_longitude=HOME[1], altitude_m=200,
    )
    assert high.accuracy_m > low.accuracy_m
    assert low.accuracy_m >= 5.0, "GPS error alone is several metres"


@pytest.mark.parametrize(
    ("kwargs", "expected_reason"),
    [
        ({"drone_latitude": None, "drone_longitude": None, "altitude_m": 50.0},
         "no_drone_position"),
        ({"drone_latitude": HOME[0], "drone_longitude": HOME[1], "altitude_m": 50.0,
          "gps_is_usable": False}, "no_gps_fix"),
        ({"drone_latitude": HOME[0], "drone_longitude": HOME[1], "altitude_m": None},
         "no_altitude"),
        ({"drone_latitude": HOME[0], "drone_longitude": HOME[1], "altitude_m": 0.5},
         "altitude_too_low"),
    ],
)
def test_no_position_is_invented_when_the_inputs_cannot_support_one(
    kwargs: dict, expected_reason: str
) -> None:
    """A wrong marker sends a rescue team to the wrong place; no marker does not."""
    assert project_box_to_ground(
        box_centre_x=960, box_centre_y=540, camera=CAMERA, **kwargs
    ) is None
    assert why_no_position(
        drone_latitude=kwargs.get("drone_latitude"),
        altitude_m=kwargs.get("altitude_m"),
        gps_is_usable=kwargs.get("gps_is_usable", True),
    ) == expected_reason


def test_a_zero_sized_frame_is_refused_rather_than_dividing_by_zero() -> None:
    broken = CameraModel(frame_width=0, frame_height=0)
    assert project_box_to_ground(
        box_centre_x=0, box_centre_y=0, camera=broken,
        drone_latitude=HOME[0], drone_longitude=HOME[1], altitude_m=50,
    ) is None


def test_offsetting_a_position_moves_it_the_requested_distance() -> None:
    north = offset_position(*HOME, 100.0, 0.0)
    assert haversine_metres(*HOME, *north) == pytest.approx(100.0, rel=0.01)
    assert north[0] > HOME[0]

    east = offset_position(*HOME, 0.0, 100.0)
    assert haversine_metres(*HOME, *east) == pytest.approx(100.0, rel=0.01)
    assert east[1] > HOME[1]


def test_longitude_wraps_rather_than_running_past_180() -> None:
    _lat, lon = offset_position(0.0, 179.999, 0.0, 1000.0)
    assert -180.0 <= lon <= 180.0


def test_the_minimum_useful_altitude_is_documented_and_enforced() -> None:
    assert MIN_USEFUL_ALTITUDE_M > 0
    just_under = project_box_to_ground(
        box_centre_x=960, box_centre_y=540, camera=CAMERA,
        drone_latitude=HOME[0], drone_longitude=HOME[1],
        altitude_m=MIN_USEFUL_ALTITUDE_M - 0.01,
    )
    just_over = project_box_to_ground(
        box_centre_x=960, box_centre_y=540, camera=CAMERA,
        drone_latitude=HOME[0], drone_longitude=HOME[1],
        altitude_m=MIN_USEFUL_ALTITUDE_M + 0.01,
    )
    assert just_under is None
    assert just_over is not None


# ==========================================================================
# Class mapping
# ==========================================================================
@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("person", DetectionClass.PERSON),
        ("Person", DetectionClass.PERSON),
        ("  PERSON  ", DetectionClass.PERSON),
        ("car", DetectionClass.VEHICLE),
        ("truck", DetectionClass.VEHICLE),
        ("bus", DetectionClass.VEHICLE),
        ("boat", DetectionClass.VEHICLE),
        ("fire", DetectionClass.FIRE),
        ("wildfire", DetectionClass.FIRE),
        ("smoke", DetectionClass.SMOKE),
        ("damaged_building", DetectionClass.DAMAGED_STRUCTURE),
        ("damaged-building", DetectionClass.DAMAGED_STRUCTURE),
        ("rubble", DetectionClass.DAMAGED_STRUCTURE),
    ],
)
def test_known_labels_map_to_a_skyguard_class(label: str, expected: DetectionClass) -> None:
    assert map_label(label) is expected


@pytest.mark.parametrize("label", ["dog", "toaster", "sports ball", "potted plant", ""])
def test_irrelevant_labels_are_discarded(label: str) -> None:
    """A commander's feed must not fill with sofas and houseplants."""
    assert map_label(label) is None


def test_a_vehicle_keeps_the_models_own_more_specific_label() -> None:
    """VEHICLE is the operational class; 'truck' is still worth recording."""
    assert map_label("truck") is DetectionClass.VEHICLE
    # The specific label is preserved on MappedDetection.model_label, asserted
    # in the pipeline tests; here we only confirm the mapping is many-to-one.
    assert map_label("car") is map_label("truck") is DetectionClass.VEHICLE


# ==========================================================================
# Honesty about what the model can see
# ==========================================================================
def test_a_missing_model_file_explains_how_to_fix_it_instead_of_hanging() -> None:
    detector = Detector(model_path="ml/weights/definitely-not-here.pt")
    with pytest.raises(DetectorUnavailable) as caught:
        detector.load()
    message = str(caught.value)
    assert "was not found" in message
    assert "offline" in message.lower()
    assert "yolov8n.pt" in message


def test_an_unloaded_detector_admits_it_cannot_see_fire_or_smoke() -> None:
    """The stock COCO model has no fire or smoke class, and must say so."""
    detector = Detector(model_path="ml/weights/definitely-not-here.pt")
    described = detector.describe()
    assert described["exists"] is False
    assert described["loaded"] is False
    for missing in CLASSES_REQUIRING_A_SPECIALIST_MODEL:
        assert str(missing) in described["missing_classes"]
    assert described["note"] is not None
    assert "trained for them" in described["note"]


def test_the_configured_threshold_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    detector = Detector(model_path="x.pt", confidence=0.6, iou=0.5)
    described = detector.describe()
    assert described["confidence_threshold"] == 0.6
    assert described["iou_threshold"] == 0.5
