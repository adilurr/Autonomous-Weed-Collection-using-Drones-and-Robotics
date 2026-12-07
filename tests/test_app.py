"""Pytest suite for UAV weed detection, telemetry projection, and API validation."""

import io

import cv2
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from app.main import MAX_UPLOAD_BYTES, create_app


def _make_synthetic_field_bytes(fmt: str = "JPEG") -> bytes:
    """Create a synthetic aerial field image with 2 horizontal crop rows and 2 inter-row weeds."""
    img = np.full((360, 480, 3), (45, 72, 102), dtype=np.uint8)  # BGR soil brown
    # Two horizontal green crop rows
    cv2.rectangle(img, (20, 75), (460, 115), (42, 175, 48), -1)
    cv2.rectangle(img, (20, 235), (460, 275), (40, 170, 45), -1)
    # Two isolated inter-row weed patches
    cv2.circle(img, (150, 175), 18, (35, 190, 55), -1)
    cv2.circle(img, (340, 180), 20, (38, 185, 52), -1)

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format=fmt)
    return buf.getvalue()


def test_health_and_ui() -> None:
    """GET /health and GET / should return HTTP 200."""
    app = create_app()
    with TestClient(app) as client:
        health = client.get("/health")
        ui = client.get("/")

    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.json()["engine"] == "exg-cv"
    assert ui.status_code == 200
    assert "Autonomous Weed Collection" in ui.text


def test_examples_endpoint() -> None:
    """GET /api/examples should list generated sample field images."""
    app = create_app()
    with TestClient(app) as client:
        res = client.get("/api/examples")

    assert res.status_code == 200
    items = res.json()
    assert len(items) >= 1
    first = client.get(items[0]["url"])
    assert first.status_code == 200


def test_analyze_detects_crops_and_weeds_with_gps_tour() -> None:
    """POST /analyze should detect crops & weeds, compute GPS targets, and order rover tour."""
    app = create_app()
    field_bytes = _make_synthetic_field_bytes("JPEG")

    with TestClient(app) as client:
        res = client.post(
            "/analyze",
            files={"file": ("field.jpg", field_bytes, "image/jpeg")},
            data={
                "altitude_m": "12.0",
                "hfov_deg": "78.0",
                "drone_lat": "31.2554",
                "drone_lon": "75.7049",
                "heading_deg": "0.0",
                "confidence_threshold": "0.30",
            },
        )

    assert res.status_code == 200
    body = res.json()
    assert body["width"] == 480
    assert body["height"] == 360
    assert body["summary"]["crop_count"] >= 1
    assert body["summary"]["weed_count"] >= 1
    assert body["summary"]["gsd_cm_per_px"] > 0
    assert body["summary"]["rover_path_length_m"] > 0

    weed_orders = [
        d["visit_order"] for d in body["detections"] if d["label"] == "weed"
    ]
    assert sorted(weed_orders) == list(range(1, len(weed_orders) + 1))


def test_analyze_rejects_invalid_and_oversized_files() -> None:
    """POST /analyze should reject non-images (400), GIFs (400), and >8 MB uploads (413)."""
    app = create_app()
    gif_buf = io.BytesIO()
    Image.new("RGB", (32, 32), color="green").save(gif_buf, format="GIF")

    with TestClient(app) as client:
        bad_txt = client.post(
            "/analyze", files={"file": ("bad.txt", b"not an image", "text/plain")}
        )
        bad_gif = client.post(
            "/analyze", files={"file": ("bad.gif", gif_buf.getvalue(), "image/gif")}
        )
        too_big = client.post(
            "/analyze",
            files={"file": ("big.jpg", b"x" * (MAX_UPLOAD_BYTES + 1), "image/jpeg")},
        )

    assert bad_txt.status_code == 400
    assert bad_gif.status_code == 400
    assert too_big.status_code == 413
