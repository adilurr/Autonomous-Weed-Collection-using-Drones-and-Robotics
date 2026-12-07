# Autonomous Weed Collection using Drones & Robotics

A deployable precision-agriculture computer vision web service and Ground Control UI that detects crop rows and weed patches in UAV imagery, projects pixel targets to GPS coordinates, and plans nearest-neighbor robotic actuation paths.

## Live Demo

- **UAV Ground Control Web App (Netlify):** https://autonomous-weed-collection.netlify.app

## Project Structure

```text
Autonomous-Weed-Collection-using-Drones-and-Robotics/
├── app/
│   ├── main.py              # FastAPI service (/, /health, /api/examples, /analyze, /docs)
│   ├── detector.py          # Dual-engine detector (custom YOLOv8 .pt or CPU ExG-CV)
│   ├── telemetry.py         # Pixel-to-GPS ground projection and nearest-neighbor tour planner
│   ├── schemas.py           # Pydantic validation models
│   └── static/
│       ├── index.html       # UAV Ground Control & waypoint planner UI
│       └── examples/        # Built-in aerial field sample scenes
├── tests/
│   └── test_app.py          # Pytest API, validation, and projection tests
├── .github/workflows/ci.yml # CI test, Python package build, GHCR image & release
├── Dockerfile               # Production container (respects $PORT, defaults to 8000)
├── docker-compose.yml       # Local container run
├── pyproject.toml           # Python packaging metadata
├── requirements.txt         # Runtime and test dependencies
├── train.py                 # Optional YOLOv8 training CLI for GPU + WeedCrop dataset
├── Research_Paper.pdf       # Accompanying research paper
└── weed_detection_yolo8.ipynb
```

## Detection Modes

- **Default (`exg-cv`):** CPU-friendly Excess Green Index (`ExG = 2G - R - B`) + HSV vegetation segmentation + crop-row alignment classifier. Runs out of the box with zero GPU or external weights required.
- **Custom YOLOv8 (`yolov8`):** Install optional extras (`pip install ".[yolo]"`) and set `YOLO_MODEL_PATH=/path/to/best.pt` to run fine-tuned YOLOv8 weights from `train.py` or `weed_detection_yolo8.ipynb`.

## Quick Start (Local)

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

- **Ground Control UI:** `http://localhost:8000/`
- **Swagger API Docs:** `http://localhost:8000/docs`
- **Health Check:** `http://localhost:8000/health`

## Run Tests

```bash
python -m pytest -v
```

## Docker Deployment

```bash
docker compose up --build
```

Or pull from GitHub Packages (`ghcr.io`):

```bash
docker pull ghcr.io/adilurr/autonomous-weed-collection-using-drones-and-robotics:latest
docker run -p 8000:8000 -e PORT=8000 ghcr.io/adilurr/autonomous-weed-collection-using-Drones-and-Robotics:latest
```
