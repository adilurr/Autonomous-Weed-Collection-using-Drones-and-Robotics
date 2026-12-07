"""Dual-engine vegetation & weed detector (YOLOv8 weights or CPU Excess-Green CV)."""

from __future__ import annotations

import io
import os
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP"}


class WeedDetector:
    """Detects crop rows and weed patches using YOLOv8 weights or OpenCV ExG heuristics."""

    def __init__(self) -> None:
        self.yolo_model: Any | None = None
        self.engine_name = "exg-cv"
        weights_path = os.getenv("YOLO_MODEL_PATH", "").strip()
        if weights_path and os.path.exists(weights_path):
            try:
                from ultralytics import YOLO  # type: ignore

                self.yolo_model = YOLO(weights_path)
                self.engine_name = "yolov8"
            except Exception:
                self.yolo_model = None
                self.engine_name = "exg-cv"

    @property
    def yolo_weights_loaded(self) -> bool:
        """Return True when custom YOLOv8 weights are actively loaded."""
        return self.yolo_model is not None

    def decode_image(self, image_bytes: bytes) -> tuple[np.ndarray, int, int]:
        """Validate image bytes and decode into a BGR uint8 OpenCV array."""
        try:
            with Image.open(io.BytesIO(image_bytes)) as img:
                if img.format not in ALLOWED_IMAGE_FORMATS:
                    raise ValueError(
                        "Unsupported image format. Only JPEG, PNG, and WebP are allowed."
                    )
                img.load()
                width, height = img.size
                rgb = np.array(img.convert("RGB"))
        except (UnidentifiedImageError, OSError) as exc:
            raise ValueError(
                "Uploaded file is not a valid image. Please upload JPEG, PNG, or WebP."
            ) from exc

        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        return bgr, width, height

    def detect(
        self, image_bytes: bytes, confidence_threshold: float = 0.35
    ) -> dict[str, Any]:
        """Run weed/crop detection on image bytes and return bounding boxes + coverage."""
        bgr, width, height = self.decode_image(image_bytes)

        start = time.perf_counter()
        if self.yolo_model is not None:
            raw_detections, veg_pct = self._detect_yolo(bgr, confidence_threshold)
        else:
            raw_detections, veg_pct = self._detect_exg_cv(bgr, confidence_threshold)
        inference_ms = round((time.perf_counter() - start) * 1000, 2)

        return {
            "engine": self.engine_name,
            "width": width,
            "height": height,
            "inference_time_ms": inference_ms,
            "vegetation_coverage_pct": veg_pct,
            "detections": raw_detections,
        }

    def _detect_yolo(
        self, bgr: np.ndarray, confidence_threshold: float
    ) -> tuple[list[dict[str, Any]], float]:
        """Run Ultralytics YOLOv8 inference when custom weights are configured."""
        results = self.yolo_model(bgr, conf=confidence_threshold, verbose=False)
        res = results[0]
        names = res.names or {}
        detections: list[dict[str, Any]] = []

        if res.boxes is not None:
            for box, conf, cls_id in zip(
                res.boxes.xyxy.tolist(),
                res.boxes.conf.tolist(),
                res.boxes.cls.tolist(),
            ):
                x1, y1, x2, y2 = [float(v) for v in box]
                label = str(names.get(int(cls_id), "weed")).lower()
                area = int(max(1.0, (x2 - x1) * (y2 - y1)))
                detections.append(
                    {
                        "label": "weed" if "weed" in label else "crop",
                        "confidence": round(float(conf), 4),
                        "box": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                        "area_px": area,
                    }
                )

        veg_mask = self._excess_green_mask(bgr)
        veg_pct = round(float(np.count_nonzero(veg_mask)) * 100.0 / max(veg_mask.size, 1), 2)
        return detections, veg_pct

    @staticmethod
    def _excess_green_mask(bgr: np.ndarray) -> np.ndarray:
        """Segment green vegetation using Excess Green Index (ExG) + HSV gating."""
        b, g, r = cv2.split(bgr.astype(np.float32))
        exg = 2.0 * g - r - b
        exg_norm = np.clip((exg + 255.0) / 765.0 * 255.0, 0, 255).astype(np.uint8)
        _, otsu_mask = cv2.threshold(exg_norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        hsv_green = cv2.inRange(hsv, np.array([25, 32, 28]), np.array([98, 255, 255]))
        exg_positive = (exg > 12.0).astype(np.uint8) * 255

        combined = cv2.bitwise_and(otsu_mask, hsv_green)
        combined = cv2.bitwise_and(combined, exg_positive)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        cleaned = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)
        return cleaned

    def _detect_exg_cv(
        self, bgr: np.ndarray, confidence_threshold: float
    ) -> tuple[list[dict[str, Any]], float]:
        """Segment green patches and classify row-aligned crops vs inter-row weeds."""
        h, w = bgr.shape[:2]
        veg_mask = self._excess_green_mask(bgr)
        veg_pct = round(float(np.count_nonzero(veg_mask)) * 100.0 / max(veg_mask.size, 1), 2)

        # Estimate dominant crop-row profile along whichever axis shows stronger row bands.
        row_profile = veg_mask.mean(axis=1) / 255.0
        col_profile = veg_mask.mean(axis=0) / 255.0
        use_horizontal_rows = float(np.std(row_profile)) >= float(np.std(col_profile))
        profile = row_profile if use_horizontal_rows else col_profile
        peak_thresh = max(float(np.mean(profile) + 0.55 * np.std(profile)), 0.16)

        contours, _ = cv2.findContours(veg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        min_area = max(90.0, 0.0008 * w * h)

        detections: list[dict[str, Any]] = []
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < min_area:
                continue

            x, y, bw, bh = cv2.boundingRect(cnt)
            cx = x + bw / 2.0
            cy = y + bh / 2.0

            # Measure alignment with dominant planted crop rows and contour regularity.
            axis_coord = int(min(max(round(cy if use_horizontal_rows else cx), 0), len(profile) - 1))
            band_density = float(profile[axis_coord])
            hull_area = max(float(cv2.contourArea(cv2.convexHull(cnt))), 1.0)
            solidity = area / hull_area
            aspect = max(bw, bh) / max(min(bw, bh), 1)

            # Long continuous bands or dense row centers indicate planted crop rows;
            # isolated inter-row patches are weed targets.
            on_crop_row = band_density >= peak_thresh and (
                (bw > w * 0.28 and use_horizontal_rows)
                or (bh > h * 0.28 and not use_horizontal_rows)
                or (area > 0.012 * w * h and solidity > 0.58)
            )

            if on_crop_row:
                label = "crop"
                conf = min(0.96, 0.58 + 0.35 * min(band_density / max(peak_thresh, 1e-3), 1.2))
            else:
                label = "weed"
                off_row_score = max(0.0, 1.0 - band_density / max(peak_thresh, 0.2))
                irregularity = max(0.0, 1.0 - solidity) * 0.5 + min(aspect / 6.0, 0.25)
                conf = min(0.95, 0.45 + 0.32 * off_row_score + 0.25 * irregularity)

            if conf < confidence_threshold:
                continue

            detections.append(
                {
                    "label": label,
                    "confidence": round(float(conf), 4),
                    "box": [float(x), float(y), float(x + bw), float(y + bh)],
                    "area_px": int(round(area)),
                }
            )

        detections.sort(key=lambda d: d["confidence"], reverse=True)
        return detections, veg_pct
