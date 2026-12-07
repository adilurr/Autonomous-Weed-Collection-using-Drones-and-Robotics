"""Optional YOLOv8 fine-tuning CLI extracted from weed_detection_yolo8.ipynb."""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    """Fine-tune YOLOv8 on a YOLO-formatted crop/weed dataset."""
    parser = argparse.ArgumentParser(
        description="Fine-tune YOLOv8 for drone weed detection (requires ultralytics + dataset)."
    )
    parser.add_argument("--data", type=Path, required=True, help="Path to data.yaml")
    parser.add_argument("--weights", type=str, default="yolov8m.pt", help="Base YOLO weights")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr0", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=6)
    parser.add_argument("--project", type=str, default="ft_models")
    parser.add_argument("--name", type=str, default="yolo_v8")
    args = parser.parse_args()

    if not args.data.exists():
        raise FileNotFoundError(
            f"Dataset config not found at {args.data}. Download WeedCrop and pass --data path/to/data.yaml."
        )

    try:
        from ultralytics import YOLO  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "ultralytics is not installed. Run `pip install .[yolo]` before training."
        ) from exc

    model = YOLO(args.weights)
    model.train(
        data=str(args.data),
        seed=args.seed,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        lr0=args.lr0,
        optimizer="Adam",
        project=args.project,
        name=args.name,
        verbose=True,
    )


if __name__ == "__main__":
    main()
