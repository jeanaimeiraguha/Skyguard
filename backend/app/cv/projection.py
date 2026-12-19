"""Turning a bounding box in a video frame into a position on the map.

The camera is assumed to be pointing straight down (nadir), which is how a
search or survey flight is normally flown. Under that assumption the ground
footprint of the frame is a rectangle centred on the drone, its size set by the
altitude and the lens field of view, and a pixel maps to a ground offset by
simple proportion.

What this is and is not
-----------------------
This is a *usable estimate*, good enough to put a marker within a few metres of
the right place so a rescue team knows which rooftop to look at. It is not
survey-grade georeferencing. It ignores:

* camera tilt and the aircraft's roll and pitch - a gimbal that is not level
  shifts the footprint, and this code does not know the gimbal angle;
* terrain - height is taken as the drone's height above its launch point, so a
  target on a hillside is displaced by the slope;
* lens distortion - a wide-angle lens stretches the edges of the frame.

Every projected position therefore carries ``position_source``, and a detection
made without a known altitude or position gets no coordinates at all rather than
a confident-looking wrong one.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from app.core.geo import EARTH_RADIUS_M

#: Horizontal field of view of a typical small-drone camera, in degrees.
#: DJI Mini/Air class lenses sit around 80-84 degrees diagonal; 73 horizontal is
#: a reasonable default. Override per video source when the real lens is known.
DEFAULT_HORIZONTAL_FOV_DEG = 73.0

#: Below this height the footprint is so small that any error dominates, and a
#: drone this low is usually on the ground anyway.
MIN_USEFUL_ALTITUDE_M = 2.0


@dataclass(frozen=True, slots=True)
class CameraModel:
    """What is needed to work out the ground footprint of a frame."""

    frame_width: int
    frame_height: int
    horizontal_fov_deg: float = DEFAULT_HORIZONTAL_FOV_DEG

    @property
    def aspect_ratio(self) -> float:
        return self.frame_width / self.frame_height if self.frame_height else 1.0

    @property
    def vertical_fov_deg(self) -> float:
        """Vertical field of view implied by the horizontal one and the aspect."""
        half_h = math.radians(self.horizontal_fov_deg) / 2.0
        half_v = math.atan(math.tan(half_h) / self.aspect_ratio)
        return math.degrees(half_v * 2.0)

    def ground_footprint_m(self, altitude_m: float) -> tuple[float, float]:
        """Width and height on the ground covered by the whole frame, in metres."""
        width = 2.0 * altitude_m * math.tan(math.radians(self.horizontal_fov_deg) / 2.0)
        height = 2.0 * altitude_m * math.tan(math.radians(self.vertical_fov_deg) / 2.0)
        return width, height

    def metres_per_pixel(self, altitude_m: float) -> float:
        width, _ = self.ground_footprint_m(altitude_m)
        return width / self.frame_width if self.frame_width else 0.0


@dataclass(frozen=True, slots=True)
class ProjectedPosition:
    latitude: float
    longitude: float
    #: How it was worked out, or why it could not be - stored on the detection.
    source: str
    #: Rough horizontal uncertainty, so the map can draw it honestly.
    accuracy_m: float


def offset_position(
    latitude: float, longitude: float, north_m: float, east_m: float
) -> tuple[float, float]:
    """Move a position by a number of metres north and east."""
    d_lat = math.degrees(north_m / EARTH_RADIUS_M)
    cos_lat = math.cos(math.radians(latitude))
    # Near the poles a metre east is a very large number of degrees; clamp so a
    # division by ~0 cannot produce a nonsense longitude.
    d_lon = math.degrees(east_m / (EARTH_RADIUS_M * max(cos_lat, 1e-6)))
    return latitude + d_lat, ((longitude + d_lon + 540.0) % 360.0) - 180.0


def project_box_to_ground(
    *,
    box_centre_x: float,
    box_centre_y: float,
    camera: CameraModel,
    drone_latitude: float | None,
    drone_longitude: float | None,
    altitude_m: float | None,
    heading_deg: float = 0.0,
    gps_is_usable: bool = True,
) -> ProjectedPosition | None:
    """Estimate where a detection is on the ground.

    Returns ``None`` when the inputs cannot support an estimate. That is the
    important case: a detection with no position is shown in the timeline and
    the video, but it does not get a map marker, because inventing one would put
    a rescue team somewhere a person is not.
    """
    if drone_latitude is None or drone_longitude is None:
        return None
    if not gps_is_usable:
        return None
    if altitude_m is None or altitude_m < MIN_USEFUL_ALTITUDE_M:
        return None
    if camera.frame_width <= 0 or camera.frame_height <= 0:
        return None

    footprint_w, footprint_h = camera.ground_footprint_m(altitude_m)

    # Offset of the box centre from the frame centre, in metres, in image axes.
    # Image y grows downward, so a box above centre is forward of the drone.
    dx_m = (box_centre_x / camera.frame_width - 0.5) * footprint_w
    dy_m = (0.5 - box_centre_y / camera.frame_height) * footprint_h

    # Rotate from image axes into compass axes. With a nadir camera the top of
    # the frame points along the drone's heading.
    theta = math.radians(heading_deg)
    north_m = dy_m * math.cos(theta) - dx_m * math.sin(theta)
    east_m = dy_m * math.sin(theta) + dx_m * math.cos(theta)

    latitude, longitude = offset_position(
        drone_latitude, drone_longitude, north_m, east_m
    )

    # Error grows with altitude: a degree of unmodelled gimbal tilt displaces the
    # footprint by altitude * tan(1 degree). Five degrees of combined tilt and
    # attitude error is a fair assumption for an uncompensated nadir mount, plus
    # a few metres of GPS error.
    accuracy_m = round(5.0 + altitude_m * math.tan(math.radians(5.0)), 1)

    return ProjectedPosition(
        latitude=latitude,
        longitude=longitude,
        source="nadir_estimate",
        accuracy_m=accuracy_m,
    )


def why_no_position(
    *,
    drone_latitude: float | None,
    altitude_m: float | None,
    gps_is_usable: bool,
) -> str:
    """A plain-language reason a detection has no map position."""
    if drone_latitude is None:
        return "no_drone_position"
    if not gps_is_usable:
        return "no_gps_fix"
    if altitude_m is None:
        return "no_altitude"
    if altitude_m < MIN_USEFUL_ALTITUDE_M:
        return "altitude_too_low"
    return "unknown"
