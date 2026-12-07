"""FastAPI service for UAV weed detection, geospatial localization, and rover pathing."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from app.detector import WeedDetector
from app.schemas import (
    AnalyzeResponse,
    DetectionItem,
    HealthResponse,
    MissionSummary,
    TelemetryParams,
)
from app.telemetry import compute_gsd_m_per_px, plan_weed_tour, project_pixel_to_geo

MAX_UPLOAD_BYTES = 8 * 1024 * 1024
STATIC_DIR = Path(__file__).resolve().parent / "static"
EXAMPLES_DIR = STATIC_DIR / "examples"


def get_allowed_origins() -> list[str]:
    """Return allowed CORS origins from ALLOWED_ORIGINS plus local dev origins."""
    origins = ["http://localhost:8000", "http://127.0.0.1:8000"]
    raw = os.getenv("ALLOWED_ORIGINS", "")
    for origin in raw.split(","):
        cleaned = origin.strip().rstrip("/")
        if cleaned and cleaned != "*" and cleaned not in origins:
            origins.append(cleaned)
    return origins


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Initialize the weed detection engine once on server startup."""
    application.state.detector = WeedDetector()
    yield


def create_app() -> FastAPI:
    """Build and configure the FastAPI application."""
    application = FastAPI(
        title="Autonomous Weed Collection UAV API",
        description="UAV weed detection, GPS target localization, and robotic pathing service.",
        version="1.0.0",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=get_allowed_origins(),
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Accept"],
    )

    if EXAMPLES_DIR.exists():
        application.mount("/examples", StaticFiles(directory=EXAMPLES_DIR), name="examples")

    @application.get("/", include_in_schema=False)
    def serve_ui() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @application.get("/health", response_model=HealthResponse)
    def health_check(request: Request) -> HealthResponse:
        detector: WeedDetector = request.app.state.detector
        return HealthResponse(
            status="ok",
            engine=detector.engine_name,
            yolo_weights_loaded=detector.yolo_weights_loaded,
        )

    @application.get("/api/examples")
    def list_examples() -> list[dict[str, str]]:
        """List built-in UAV field sample images."""
        if not EXAMPLES_DIR.exists():
            return []
        items = []
        for path in sorted(EXAMPLES_DIR.glob("*.jpg")):
            label = path.stem.replace("_", " ").title()
            items.append({"name": label, "filename": path.name, "url": f"/examples/{path.name}"})
        return items

    @application.post("/analyze", response_model=AnalyzeResponse)
    async def analyze_field_image(
        request: Request,
        file: UploadFile = File(...),
        altitude_m: float = Form(12.0),
        hfov_deg: float = Form(78.0),
        drone_lat: float = Form(31.2554),
        drone_lon: float = Form(75.7049),
        heading_deg: float = Form(0.0),
        confidence_threshold: float = Form(0.35),
    ) -> AnalyzeResponse:
        """Detect crops & weeds, project GPS coordinates, and plan rover visit order."""
        try:
            telemetry = TelemetryParams(
                altitude_m=altitude_m,
                hfov_deg=hfov_deg,
                drone_lat=drone_lat,
                drone_lon=drone_lon,
                heading_deg=heading_deg,
                confidence_threshold=confidence_threshold,
            )
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=exc.errors()) from exc

        image_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
        if not image_bytes:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        if len(image_bytes) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413, detail="File is too large. Maximum allowed size is 8 MB."
            )

        detector: WeedDetector = request.app.state.detector
        try:
            raw_res = detector.detect(image_bytes, telemetry.confidence_threshold)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        width = raw_res["width"]
        height = raw_res["height"]
        gsd_m = compute_gsd_m_per_px(width, telemetry.altitude_m, telemetry.hfov_deg)

        detections: list[DetectionItem] = []
        weed_area_px = 0
        for idx, raw in enumerate(raw_res["detections"], start=1):
            x1, y1, x2, y2 = raw["box"]
            cx = round((x1 + x2) / 2.0, 2)
            cy = round((y1 + y2) / 2.0, 2)
            offset_m, lat, lon = project_pixel_to_geo(
                cx, cy, width, height, telemetry, gsd_m
            )
            if raw["label"] == "weed":
                weed_area_px += raw["area_px"]

            detections.append(
                DetectionItem(
                    id=idx,
                    label=raw["label"],
                    confidence=raw["confidence"],
                    box=raw["box"],
                    centroid_px=[cx, cy],
                    area_px=raw["area_px"],
                    offset_m=offset_m,
                    target_lat=lat,
                    target_lon=lon,
                )
            )

        path_len_m = plan_weed_tour(detections)
        total_px = max(width * height, 1)
        weed_cov_pct = round(weed_area_px * 100.0 / total_px, 2)
        herbicide_saved_pct = round(max(0.0, 100.0 - weed_cov_pct), 2)

        weed_count = sum(1 for d in detections if d.label == "weed")
        crop_count = sum(1 for d in detections if d.label == "crop")

        summary = MissionSummary(
            total_detections=len(detections),
            weed_count=weed_count,
            crop_count=crop_count,
            vegetation_coverage_pct=raw_res["vegetation_coverage_pct"],
            weed_coverage_pct=weed_cov_pct,
            estimated_herbicide_saved_pct=herbicide_saved_pct,
            gsd_cm_per_px=round(gsd_m * 100.0, 3),
            rover_path_length_m=path_len_m,
        )

        return AnalyzeResponse(
            engine=raw_res["engine"],
            width=width,
            height=height,
            inference_time_ms=raw_res["inference_time_ms"],
            summary=summary,
            detections=detections,
        )

    return application


app = create_app()
