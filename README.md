# Autonomous Weed Collection using Drones & Robotics

A deployable UAV computer vision service and Ground Control UI that separates crop rows from inter-row weeds, projects GPS coordinates, and plans nearest-neighbor robotic actuation paths.

[![CI & Release](https://github.com/adilurr/Autonomous-Weed-Collection-using-Drones-and-Robotics/actions/workflows/ci.yml/badge.svg)](https://github.com/adilurr/Autonomous-Weed-Collection-using-Drones-and-Robotics/actions/workflows/ci.yml)

- **Live Ground Control Web App (Netlify):** https://autonomous-weed-collection.netlify.app

---

## Architecture

```mermaid
flowchart LR
    UAV["UAV / Field Image + Telemetry"] --> UI["Ground Control UI (FastAPI / or Netlify Static)"]
    UI -->|"FastAPI online: POST /analyze"| CV["app/detector.py (ExG-CV or custom YOLOv8 .pt)"]
    UI -->|"Static host fallback"| BROWSER["In-Browser ExG-CV Engine"]
    CV --> GEO["app/telemetry.py (GSD -> GPS + Nearest-Neighbor Tour)"]
    BROWSER --> GEO
    GEO -->|"Annotated canvas + JSON waypoints"| UI
```

---

## Data & Notebook Reproducibility

- **Notebook Dataset (`weed_detection_yolo8.ipynb`):** Downloads Kaggle dataset `vinayakshanawad/weedcrop-image-dataset` via `kagglehub.dataset_download('vinayakshanawad/weedcrop-image-dataset')` and reads `/kaggle/input/weedcrop-image-dataset/WeedCrop.v1i.yolov5pytorch/data.yaml` (`2,469` training images, `235` validation images, `nc=2` classes) plus `/kaggle/input/weedcrop-image-dataset/WeedCrop.v1i.yolov5pytorch/test/images/`.
- **Notebook Requirements:** Notebook imports (`ultralytics`, `supervision`, `kagglehub`, `numpy`, `pandas`, `matplotlib`, `pillow`, `opencv-python-headless`, `ipython`) are recorded in [`requirements-notebook.txt`](requirements-notebook.txt); FastAPI service dependencies are in [`requirements.txt`](requirements.txt).
- **Files to Export from Kaggle Run to Reproduce Metrics ([BENCHMARKS.md](BENCHMARKS.md)):**
  - `ft_models/yolo_v8/weights/best.pt` (and `last.pt`)
  - `ft_models/yolo_v8/results.csv` and `ft_models/yolo_v8/args.yaml`
  - Ultralytics evaluation plots: `confusion_matrix.png`, `confusion_matrix_normalized.png`, `PR_curve.png`, `P_curve.png`, `R_curve.png`, `F1_curve.png`, `labels.jpg`, `val_batch*_labels.jpg`, `val_batch*_pred.jpg`
  - Dataset config and split (`WeedCrop.v1i.yolov5pytorch/data.yaml`, `valid/`, `test/images/`, `test/labels/`) to re-run validation locally.

---

## Run Locally (Verified Commands)

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```
- **Ground Control UI:** `http://127.0.0.1:8000/`
- **Health Check:** `http://127.0.0.1:8000/health` (`{"status":"ok","engine":"exg-cv","yolo_weights_loaded":false}`)
- **Swagger API Docs:** `http://127.0.0.1:8000/docs`

### Custom YOLOv8 Mode & Docker (Not Executed Locally)
- Custom weights mode (`pip install ".[yolo]"` + `YOLO_MODEL_PATH=/path/to/best.pt`) and `docker compose up --build` were **not executed locally** (neither `best.pt`, `ultralytics`, nor Docker is installed on this host).

---

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
- **Verified result:** `4 passed, 2 warnings` (coverage is not configured).

---

## Screenshot

![Autonomous Weed Collection live Ground Control UI](docs/screenshot.png)

---

## Limitations

- **Classical detector in live demo:** Without mounted custom weights, the live demo and default server run the classical CPU Excess Green (`ExG = 2G - R - B`) + HSV + crop-row alignment detector (`exg-cv`) rather than YOLOv8; dense overlapping canopies or non-row fields can misclassify crops and weeds.
- **YOLOv8 weights not included:** YOLOv8 inference requires trained `.pt` weights (`best.pt`), which are not included in the repository.
- **No held-out metrics reported:** As recorded in [BENCHMARKS.md](BENCHMARKS.md), the `WeedCrop` Kaggle dataset and trained `best.pt` weights are absent from the repo, so no held-out mAP, precision, or recall numbers are reported.
- **Ultralytics licensing:** Optional YOLOv8 support (`ultralytics`) is licensed under **AGPL-3.0** (not MIT).
- **Nadir flat-ground assumption:** GPS waypoint projection assumes a nadir-pointing camera over flat terrain without lens distortion or gimbal pitch/roll compensation.
