# Benchmarks — `adilurr/Autonomous-Weed-Collection-using-Drones-and-Robotics`

- **Date:** 2026-12-07 (`2026-12-07T17:55:17+05:30`)
- **Commit:** `62f2dcced54f668c1a092814ed47cc9595321da8`
- **Raw Logs:** [`benchmarks/logs/`](benchmarks/logs/)

## Machine & Runtime Environment

| Component | Value |
| --- | --- |
| CPU | `11th Gen Intel(R) Core(TM) i3-1115G4 @ 3.00GHz` (2 cores, 4 logical processors, 2995 MHz) |
| RAM | `7.79 GB` (`8,362,713,088` bytes) |
| OS | `Microsoft Windows 11 Home Single Language 10.0.26300` (Build `26300`, 64-bit) |
| Python | `3.11.9` |
| Docker | Not installed (`docker` command not recognized) |

---

## Summary of Findings

| Category | Metric | Status / Result | Log |
| --- | --- | --- | --- |
| Existing tests | Pass count / coverage | **Not applicable** — repository contains no test suite (`README.md`, `Research_Paper.pdf`, `weed_detection_yolo8.ipynb` only) | [`repro_check.log`](benchmarks/logs/repro_check.log) |
| Model training & evaluation (`yolov8m.pt`) | mAP / precision / recall / loss | **Not reproducible** — dataset (`vinayakshanawad/weedcrop-image-dataset` via `kagglehub` / `/kaggle/input/weedcrop-image-dataset/WeedCrop.v1i.yolov5pytorch/data.yaml`), fine-tuned weights (`/kaggle/working/ft_models/yolo_v8/weights/best.pt`), and training logs (`/kaggle/working/ft_models/yolo_v8/results.csv`) do not exist in the repository; additionally, `ultralytics`, `supervision`, `kagglehub`, `cv2`, and `torch` are not installed in global Python (and the notebook's own saved Cell 12 training output stopped at epoch `1/30` batch `1/155`) | [`repro_check.log`](benchmarks/logs/repro_check.log) |
| Inference latency & peak memory | Per-image latency / peak RSS | **Not reproducible** — missing test images and missing fine-tuned `best.pt` weights | [`repro_check.log`](benchmarks/logs/repro_check.log) |
| API / Docker image size | Endpoint latency / image size | **Not applicable** — notebook-only repository with no API server or `Dockerfile` | — |

---

## Verification Command & Raw Output

### Repository Paths & Dependencies Check
**Command:**
```powershell
cd "m:\Autonomous-Weed-Collection-using-Drones-and-Robotics"
@'
import os, json
nb = json.load(open("weed_detection_yolo8.ipynb", encoding="utf-8"))
paths_referenced = [
    "/kaggle/input/weedcrop-image-dataset/WeedCrop.v1i.yolov5pytorch/data.yaml",
    "/kaggle/input/weedcrop-image-dataset/WeedCrop.v1i.yolov5pytorch/test/images",
    "/kaggle/working/ft_models/yolo_v8/weights/best.pt",
    "/kaggle/working/ft_models/yolo_v8/results.csv",
]
print("Files in repo:", sorted(os.listdir(".")))
for p in paths_referenced:
    print(f"Exists {p}: {os.path.exists(p)}")
for pkg in ["ultralytics", "supervision", "kagglehub", "cv2", "torch"]:
    try:
        __import__(pkg)
        print(f"Package {pkg}: installed")
    except ImportError as e:
        print(f"Package {pkg}: NOT installed ({e})")
'@ | python - 2>&1 | Tee-Object -FilePath "m:\Autonomous-Weed-Collection-using-Drones-and-Robotics\benchmarks\logs\repro_check.log"
```
**Raw Output ([`benchmarks/logs/repro_check.log`](benchmarks/logs/repro_check.log)):**
```text
Files in repo: ['.git', 'README.md', 'Research_Paper.pdf', 'benchmarks', 'weed_detection_yolo8.ipynb']
Exists /kaggle/input/weedcrop-image-dataset/WeedCrop.v1i.yolov5pytorch/data.yaml: False
Exists /kaggle/input/weedcrop-image-dataset/WeedCrop.v1i.yolov5pytorch/test/images: False
Exists /kaggle/working/ft_models/yolo_v8/weights/best.pt: False
Exists /kaggle/working/ft_models/yolo_v8/results.csv: False
Package ultralytics: NOT installed (No module named 'ultralytics')
Package supervision: NOT installed (No module named 'supervision')
Package kagglehub: NOT installed (No module named 'kagglehub')
Package cv2: NOT installed (No module named 'cv2')
Package torch: NOT installed (No module named 'torch')
```
