"""Pydantic schemas for UAV weed detection and robotic targeting."""

from pydantic import BaseModel, Field


class TelemetryParams(BaseModel):
    """UAV camera and GNSS telemetry used for ground projection."""

    altitude_m: float = Field(default=12.0, gt=0.5, le=250.0)
    hfov_deg: float = Field(default=78.0, ge=20.0, le=140.0)
    drone_lat: float = Field(default=31.2554, ge=-90.0, le=90.0)
    drone_lon: float = Field(default=75.7049, ge=-180.0, le=180.0)
    heading_deg: float = Field(default=0.0, ge=0.0, lt=360.0)
    confidence_threshold: float = Field(default=0.35, ge=0.05, le=0.99)


class GroundOffset(BaseModel):
    """Metric offset relative to UAV nadir (meters)."""

    dx_east_m: float
    dy_north_m: float


class DetectionItem(BaseModel):
    """Single detected crop or weed instance with pixel and geospatial coordinates."""

    id: int
    label: str
    confidence: float
    box: list[float]
    centroid_px: list[float]
    area_px: int
    offset_m: GroundOffset
    target_lat: float
    target_lon: float
    visit_order: int | None = None


class MissionSummary(BaseModel):
    """Aggregated field coverage, herbicide savings, and rover tour metrics."""

    total_detections: int
    weed_count: int
    crop_count: int
    vegetation_coverage_pct: float
    weed_coverage_pct: float
    estimated_herbicide_saved_pct: float
    gsd_cm_per_px: float
    rover_path_length_m: float


class AnalyzeResponse(BaseModel):
    """Response payload returned by POST /analyze."""

    engine: str
    width: int
    height: int
    inference_time_ms: float
    summary: MissionSummary
    detections: list[DetectionItem]


class HealthResponse(BaseModel):
    """Health check payload returned by GET /health."""

    status: str
    engine: str
    yolo_weights_loaded: bool
