# Mixed-Traffic Analytics: Vehicle Detection, Counting and Speed Estimation

An end-to-end computer vision and traffic analytics pipeline engineered for dense, heterogeneous, and occluded traffic conditions (Dhaka mixed traffic, UA-DETRAC, and VS13 benchmarks).

---

## 🚀 Features & Architecture

| Module | Requirement | Description |
|---|---|---|
| **Classical Baseline** | **F1** | Background subtraction (MOG2) + morphological noise filtering + contour blob tracking & line counter on UA-DETRAC. |
| **Vehicle Detector** | **F2** | YOLO (YOLOv8/v11) detector fine-tuned on the 21 Dhaka-AI vehicle classes with COCO weight fallback and confidence/IoU thresholding. |
| **Multi-Object Tracker** | **F3** | ByteTrack implementation featuring 2-stage association, Kalman filter motion prediction, arbitrary ignore-region polygon masking, and sliding-window majority-vote class stabilization. |
| **Virtual Line Counter** | **F4** | Configurable virtual lines and crossing detection using 2D segment intersection, directional cross-product verification, and strict zero-double-counting logic per track ID. |
| **Calibration & Speed** | **F5** | 4-point perspective homography transformation mapping image coordinates to real-world road meters, with 2D kinematic Kalman filter velocity smoothing in km/h. |
| **Visualization & Reporting** | **F6** | Real-time HUD overlay on video, per-track CSV summary (`track_id`, `class`, `direction`, `crossing_time`, `mean_speed`), and per-minute count charts. |
| **Web Dashboard (Localhost)** | **UI** | Real-time Flask web application with live MJPEG video stream, KPI metrics, dynamic vehicle class distribution, and crossings table. |
| **Benchmark Suite (A1-A5)** | **A1–A5** | Single-command evaluation script computing mAP@0.5, MOTA, IDF1, ID switches, counting accuracy, and speed MAE. |
| **Live Viva Defense Tool** | **Viva** | Interactive 60-second GUI and CLI runner (`viva_runner.py`) handling live unseen videos and new counting lines within the 15-minute viva constraint. |

---

## 📁 Repository Structure

```text
Computer_vision_Project/
├── configs/
│   ├── default_pipeline.yaml      # Default pipeline configuration
│   ├── dhaka_ai.yaml              # YOLO training dataset configuration
│   ├── ua_detrac_eval.yaml        # UA-DETRAC benchmark configuration
│   └── vs13_calibration.yaml      # VS13 metric speed calibration
├── src/
│   ├── analytics/                 # Line crossing counter & speed estimator
│   │   ├── homography.py
│   │   ├── line_counter.py
│   │   └── speed_estimator.py
│   ├── baseline/                  # Classical MOG2 baseline (F1)
│   │   ├── background_subtractor.py
│   │   ├── blob_detector.py
│   │   ├── blob_tracker.py
│   │   └── baseline_pipeline.py
│   ├── config.py                  # Pydantic v2 schemas & YAML loader/saver
│   ├── data/                      # Dataset parsers & splitters
│   │   ├── dhaka_ai.py            # 21-class multi-label stratified 80/10/10
│   │   ├── ua_detrac.py           # XML sequence parser & ignored regions
│   │   └── vs13.py                # VS13 metadata & homography loader
│   ├── detection/                 # YOLO detector wrapper & class mapping
│   │   └── detector.py
│   ├── metrics/                   # Benchmark evaluators (A1 - A5)
│   │   ├── counting.py            # Counting Accuracy (1 - |pred-gt|/gt)
│   │   ├── detection.py           # mAP@0.5 and mAP@[0.5:0.95]
│   │   ├── speed.py               # MAE, RMSE, and radar tolerance margins
│   │   └── tracking.py            # CLEAR MOT (MOTA, MOTP, IDSW) and IDF1
│   ├── tracking/                  # ByteTrack, Kalman filter, ignore mask, voting
│   │   ├── byte_tracker.py
│   │   ├── class_stabilizer.py
│   │   ├── ignore_region.py
│   │   ├── kalman_filter.py
│   │   ├── matching.py
│   │   └── track.py
│   └── visualizer.py              # Real-time HUD, bounding boxes, trajectories
├── tools/
│   └── calibrate_roi.py           # Interactive ROI & calibration GUI (<60s setup)
├── tests/                         # Complete 49-test verification suite
├── outputs/                       # Generated demo videos, CSV summaries, charts
├── web_app.py                     # Web Dashboard (http://localhost:5000)
├── run_pipeline.py                # Main CLI pipeline entrypoint
├── evaluate_benchmarks.py         # Acceptance Criteria (A1 - A5) benchmark evaluator
├── train_detector.py              # YOLO training pipeline with 2-hour budget safeguards
├── viva_runner.py                 # 15-minute Live Viva defense runner
├── requirements.txt
└── README.md
```

---

## 🛠️ Installation

```powershell
pip install -r requirements.txt
```

---

## 🚦 Execution Commands

### 1. Web Dashboard (Interactive Localhost)
```powershell
python web_app.py
```
Open **[http://localhost:5000](http://localhost:5000)** in your web browser.

### 2. Run Pipeline (CLI Mode)
```powershell
# Synthetic simulation / mock mode (works immediately without downloading weights or video)
python run_pipeline.py --mock --max-frames 180

# Real video execution with YOLO weights
python run_pipeline.py --video path\to\traffic.mp4 --config configs\default_pipeline.yaml --weights path\to\yolov8s.pt
```

### 3. Run Benchmark Suite (A1 – A5 Acceptance Criteria)
```powershell
python evaluate_benchmarks.py
```
Outputs a complete benchmark evaluation report checking:
- **A1**: Dhaka-AI test split mAP@0.5 $\ge 0.45$ over classes with $\ge 50$ training instances.
- **A2**: UA-DETRAC MOTA $\ge 0.50$, IDF1 $\ge 0.55$, ID switches.
- **A3**: Counting accuracy $\ge 90\%$.
- **A4**: VS13 speed MAE $\le 8.0$ km/h.
- **A5**: Throughput $\ge 15.0$ FPS.

### 4. Live Viva Defense Runner (< 15 Minutes Response)
When the instructor picks an unseen video and draws a new counting line:
```powershell
# Interactive GUI (click 2 points on the video to set the new line):
python viva_runner.py --video path\to\unseen.mp4

# Or direct CLI line coordinates:
python viva_runner.py --video path\to\unseen.mp4 --line 300,400,950,400
```

### 5. Fine-Tune YOLO on Dhaka-AI (< 2 GPU-Hours Budget)
```powershell
python train_detector.py --dry-run
# To train on GPU:
python train_detector.py --images-dir data/dhaka_ai/images --labels-dir data/dhaka_ai/labels --device 0
```

### 6. Run Unit & Integration Tests
```powershell
python -m unittest discover -s tests -p "test_*.py" -v
```
All 49 tests pass in ~4 seconds.
