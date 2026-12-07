"""UAV pixel-to-ground projection and nearest-neighbor robotic waypoint planning."""

from __future__ import annotations

import math

from app.schemas import DetectionItem, GroundOffset, TelemetryParams

EARTH_RADIUS_M = 6_378_137.0


def compute_gsd_m_per_px(width_px: int, altitude_m: float, hfov_deg: float) -> float:
    """Compute ground sample distance (meters per pixel) assuming nadir camera."""
    half_fov_rad = math.radians(hfov_deg / 2.0)
    ground_width_m = 2.0 * altitude_m * math.tan(half_fov_rad)
    return ground_width_m / max(width_px, 1)


def project_pixel_to_geo(
    cx_px: float,
    cy_px: float,
    width_px: int,
    height_px: int,
    telemetry: TelemetryParams,
    gsd_m: float,
) -> tuple[GroundOffset, float, float]:
    """Project image pixel coordinates into East/North meter offsets and WGS84 lat/lon."""
    # Image right is +x, image up is -y relative to center.
    img_dx_m = (cx_px - width_px / 2.0) * gsd_m
    img_dy_m = (height_px / 2.0 - cy_px) * gsd_m

    # Rotate image-frame axes by UAV compass heading (0 deg = North up).
    theta = math.radians(telemetry.heading_deg)
    dx_east = img_dx_m * math.cos(theta) + img_dy_m * math.sin(theta)
    dy_north = -img_dx_m * math.sin(theta) + img_dy_m * math.cos(theta)

    lat_rad = math.radians(telemetry.drone_lat)
    d_lat = (dy_north / EARTH_RADIUS_M) * (180.0 / math.pi)
    d_lon = (dx_east / (EARTH_RADIUS_M * max(math.cos(lat_rad), 1e-6))) * (180.0 / math.pi)

    offset = GroundOffset(
        dx_east_m=round(dx_east, 3),
        dy_north_m=round(dy_north, 3),
    )
    return offset, round(telemetry.drone_lat + d_lat, 7), round(telemetry.drone_lon + d_lon, 7)


def plan_weed_tour(detections: list[DetectionItem]) -> float:
    """Assign greedy nearest-neighbor visit_order to weed targets and return path length (m)."""
    weed_indices = [idx for idx, item in enumerate(detections) if item.label == "weed"]
    if not weed_indices:
        return 0.0

    remaining = set(weed_indices)
    cur_x, cur_y = 0.0, 0.0
    total_dist = 0.0
    step = 1

    while remaining:
        best_idx = min(
            remaining,
            key=lambda i: math.hypot(
                detections[i].offset_m.dx_east_m - cur_x,
                detections[i].offset_m.dy_north_m - cur_y,
            ),
        )
        target = detections[best_idx]
        total_dist += math.hypot(
            target.offset_m.dx_east_m - cur_x,
            target.offset_m.dy_north_m - cur_y,
        )
        target.visit_order = step
        cur_x, cur_y = target.offset_m.dx_east_m, target.offset_m.dy_north_m
        remaining.remove(best_idx)
        step += 1

    return round(total_dist, 3)
