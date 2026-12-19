"""Geodesy helpers.

Distances are computed on a sphere (haversine). At the scale a small drone
operates - tens of kilometres at most - the error against the WGS-84 ellipsoid is
well under a metre, which is far smaller than consumer GPS error, so an
ellipsoidal library would add a dependency without adding accuracy.
"""
from __future__ import annotations

import math

EARTH_RADIUS_M = 6_371_008.8


def haversine_metres(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two points, in metres."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = phi2 - phi1
    d_lambda = math.radians(lon2 - lon1)
    a = (
        math.sin(d_phi / 2) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2) ** 2
    )
    return 2 * EARTH_RADIUS_M * math.asin(math.sqrt(min(1.0, a)))


def bearing_degrees(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Initial compass bearing from point 1 to point 2, 0-360 degrees."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_lambda = math.radians(lon2 - lon1)
    y = math.sin(d_lambda) * math.cos(phi2)
    x = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(d_lambda)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def move_towards(
    lat: float, lon: float, target_lat: float, target_lon: float, distance_m: float
) -> tuple[float, float]:
    """Step ``distance_m`` from a point towards a target, never overshooting it."""
    remaining = haversine_metres(lat, lon, target_lat, target_lon)
    if remaining <= 1e-9 or distance_m >= remaining:
        return target_lat, target_lon

    bearing = math.radians(bearing_degrees(lat, lon, target_lat, target_lon))
    angular = distance_m / EARTH_RADIUS_M
    phi1, lambda1 = math.radians(lat), math.radians(lon)

    phi2 = math.asin(
        math.sin(phi1) * math.cos(angular) + math.cos(phi1) * math.sin(angular) * math.cos(bearing)
    )
    lambda2 = lambda1 + math.atan2(
        math.sin(bearing) * math.sin(angular) * math.cos(phi1),
        math.cos(angular) - math.sin(phi1) * math.sin(phi2),
    )
    return math.degrees(phi2), (math.degrees(lambda2) + 540.0) % 360.0 - 180.0


def route_length_metres(points: list[tuple[float, float]]) -> float:
    return sum(
        haversine_metres(points[i][0], points[i][1], points[i + 1][0], points[i + 1][1])
        for i in range(len(points) - 1)
    )


def point_in_polygon(lat: float, lon: float, polygon: list[tuple[float, float]]) -> bool:
    """Ray-casting test, used for 'is this detection inside a restricted zone?'.

    The polygon is a list of (lat, lon) vertices; it is treated as closed whether
    or not the first vertex is repeated at the end.
    """
    if len(polygon) < 3:
        return False
    inside = False
    count = len(polygon)
    for i in range(count):
        lat_i, lon_i = polygon[i]
        lat_j, lon_j = polygon[(i - 1) % count]
        if (lon_i > lon) != (lon_j > lon):
            crossing_lat = lat_i + (lon - lon_i) * (lat_j - lat_i) / (lon_j - lon_i)
            if lat < crossing_lat:
                inside = not inside
    return inside
