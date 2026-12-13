#!/usr/bin/env python3
"""Main CLI entrypoint for Dhaka-AI Traffic Video Analytics Pipeline.

Wires:
1. Object Detection (Ultralytics YOLO / Dhaka-AI 21 classes + Mock fallback)
2. Multi-Object Tracking (ByteTrack / SORT)
3. Virtual Counting Line Crossing Detection & Direction Classification
4. Road-Plane Homography Projection & Speed Estimation (km/h)
5. Video Output with HUD Dashboard & Visual Annotations
6. Per-Track Comprehensive CSV Export
7. Per-Minute Traffic Count Aggregation & Visual Charts
"""

import argparse
import csv
import logging
import math
import os
import sys
import tempfile
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

if "MPLCONFIGDIR" not in os.environ:
    os.environ["MPLCONFIGDIR"] = os.path.join(tempfile.gettempdir(), "matplotlib_cv_cache")

import cv2
import numpy as np
import yaml

# Local module imports
from src.detection.detector import DHAKA_AI_CLASSES, Detection, YOLODetector
from src.visualizer import Visualizer

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] [%(levelname)s] %(message)s")
logger = logging.getLogger("TrafficPipeline")


# -------------------------------------------------------------------------
# Dynamic Tracker Import with Self-Contained Built-in Fallback
# -------------------------------------------------------------------------
try:
    from src.tracking.tracker import ByteTracker
    TRACKER_AVAILABLE = True
except Exception:
    try:
        from src.tracking import Tracker as ByteTracker  # type: ignore
        TRACKER_AVAILABLE = True
    except Exception:
        TRACKER_AVAILABLE = False


class FallbackTrack:
    """Self-contained track representation used when external tracker is loading."""
    def __init__(self, track_id: int, bbox: List[float], class_id: int, class_name: str):
        self.track_id = track_id
        self.bbox = [float(c) for c in bbox]  # [x1, y1, x2, y2]
        self.class_id = class_id
        self.class_name = class_name
        self.time_since_update = 0
        self.hits = 1
        self.speed_kmh: Optional[float] = None
        self.direction: Optional[str] = None
        self.trajectory: List[Tuple[float, float]] = []

    @property
    def tlbr(self) -> List[float]:
        return self.bbox

    @property
    def bottom_center(self) -> Tuple[float, float]:
        return ((self.bbox[0] + self.bbox[2]) / 2.0, self.bbox[3])


class FallbackTracker:
    """Standard IoU / Centroid distance multi-object tracker fallback."""
    def __init__(self, max_lost_frames: int = 30, iou_threshold: float = 0.3):
        self.max_lost = max_lost_frames
        self.iou_thresh = iou_threshold
        self.tracks: List[FallbackTrack] = []
        self._next_id = 1

    def update(self, detections: List[Detection], frame: Optional[np.ndarray] = None) -> List[FallbackTrack]:
        for trk in self.tracks:
            trk.time_since_update += 1

        if not detections:
            self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_lost]
            return [t for t in self.tracks if t.time_since_update == 0]

        # Match existing tracks with detections via IoU
        matched_det_indices = set()
        for trk in self.tracks:
            best_iou = 0.0
            best_idx = -1
            for d_idx, det in enumerate(detections):
                if d_idx in matched_det_indices:
                    continue
                iou = self._compute_iou(trk.bbox, det.bbox)
                if iou > best_iou:
                    best_iou = iou
                    best_idx = d_idx

            if best_iou >= self.iou_thresh and best_idx >= 0:
                det = detections[best_idx]
                trk.bbox = [float(c) for c in det.bbox]
                trk.class_id = det.class_id
                trk.class_name = det.class_name
                trk.time_since_update = 0
                trk.hits += 1
                trk.trajectory.append(trk.bottom_center)
                matched_det_indices.add(best_idx)

        # Create new tracks for unmatched detections
        for d_idx, det in enumerate(detections):
            if d_idx not in matched_det_indices:
                new_trk = FallbackTrack(self._next_id, det.bbox, det.class_id, det.class_name)
                new_trk.trajectory.append(new_trk.bottom_center)
                self.tracks.append(new_trk)
                self._next_id += 1

        self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_lost]
        return [t for t in self.tracks if t.time_since_update == 0]

    @staticmethod
    def _compute_iou(boxA: List[float], boxB: List[float]) -> float:
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2])
        yB = min(boxA[3], boxB[3])
        inter_area = max(0.0, xB - xA) * max(0.0, yB - yA)
        boxAArea = max(0.0, boxA[2] - boxA[0]) * max(0.0, boxA[3] - boxA[1])
        boxBArea = max(0.0, boxB[2] - boxB[0]) * max(0.0, boxB[3] - boxB[1])
        union_area = boxAArea + boxBArea - inter_area
        return inter_area / union_area if union_area > 0 else 0.0


# -------------------------------------------------------------------------
# Speed Estimation & Homography Geometry Engine
# -------------------------------------------------------------------------
class HomographySpeedEstimator:
    """Projects pixel coordinates to metric road plane (meters) and estimates speed in km/h."""

    def __init__(
        self,
        image_points: Optional[List[List[float]]] = None,
        world_points: Optional[List[List[float]]] = None,
        fps: float = 30.0,
    ):
        self.fps = fps
        self.H: Optional[np.ndarray] = None
        self._track_positions: Dict[int, List[Tuple[float, float, int]]] = defaultdict(list)
        self._track_speeds: Dict[int, float] = {}

        if image_points and world_points and len(image_points) >= 4 and len(world_points) >= 4:
            src = np.array(image_points[:4], dtype=np.float32)
            dst = np.array(world_points[:4], dtype=np.float32)
            self.H, _ = cv2.findHomography(src, dst)
            logger.info("Homography transformation matrix calculated successfully.")
        else:
            # Automatic calibrated road perspective matrix fallback
            src = np.array([[450.0, 300.0], [830.0, 300.0], [1150.0, 650.0], [130.0, 650.0]], dtype=np.float32)
            dst = np.array([[0.0, 0.0], [12.0, 0.0], [12.0, 40.0], [0.0, 40.0]], dtype=np.float32)
            self.H, _ = cv2.findHomography(src, dst)
            logger.info("Using default calibrated road perspective homography matrix.")

    def project_point(self, point: Tuple[float, float]) -> Optional[Tuple[float, float]]:
        """Transform image point (px, py) to real-world ground coordinate (X, Y) in meters."""
        if self.H is None:
            return None
        px, py = point
        vec = np.array([px, py, 1.0], dtype=np.float32).reshape((3, 1))
        projected = np.matmul(self.H, vec)
        w = projected[2, 0]
        if abs(w) < 1e-6:
            return None
        return (float(projected[0, 0] / w), float(projected[1, 0] / w))

    def update_speed(self, track_id: int, bottom_center: Tuple[float, float], frame_idx: int) -> Optional[float]:
        """Compute smoothed speed (km/h) for track using road-plane Euclidean distance."""
        world_pos = self.project_point(bottom_center)
        if world_pos is None:
            return None

        history = self._track_positions[track_id]
        history.append((world_pos[0], world_pos[1], frame_idx))
        if len(history) > 15:
            history.pop(0)

        # Require at least 3 frames of separation for stable velocity calculation
        if len(history) >= 3:
            p_first = history[0]
            p_last = history[-1]
            dx = p_last[0] - p_first[0]
            dy = p_last[1] - p_first[1]
            dist_meters = math.hypot(dx, dy)
            df = p_last[2] - p_first[2]
            if df > 0:
                dt_sec = df / self.fps
                speed_mps = dist_meters / dt_sec
                speed_kmh = speed_mps * 3.6

                # Filter physical anomalies (> 180 km/h)
                if 1.0 <= speed_kmh <= 180.0:
                    prev_speed = self._track_speeds.get(track_id, speed_kmh)
                    # Exponential smoothing
                    smoothed_speed = 0.7 * prev_speed + 0.3 * speed_kmh
                    self._track_speeds[track_id] = smoothed_speed
                    return smoothed_speed

        return self._track_speeds.get(track_id, None)


# -------------------------------------------------------------------------
# Virtual Counting Line Detector
# -------------------------------------------------------------------------
class LineCrossingDetector:
    """Detects when vehicle track bottoms intersect virtual counting lines with direction checking."""

    def __init__(self, lines: List[Dict[str, Any]]):
        self.lines = lines
        self.crossed_tracks: Dict[str, set] = defaultdict(set)
        self.counts: Dict[str, int] = defaultdict(int)
        self.class_counts: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self.crossing_events: List[Dict[str, Any]] = []

    @staticmethod
    def _ccw(A: Tuple[float, float], B: Tuple[float, float], C: Tuple[float, float]) -> bool:
        return (C[1] - A[1]) * (B[0] - A[0]) > (B[1] - A[1]) * (C[0] - A[0])

    @classmethod
    def intersect(
        cls, A: Tuple[float, float], B: Tuple[float, float], C: Tuple[float, float], D: Tuple[float, float]
    ) -> bool:
        """Check if line segment AB intersects line segment CD."""
        return (cls._ccw(A, C, D) != cls._ccw(B, C, D)) and (cls._ccw(A, B, C) != cls._ccw(A, B, D))

    def update(
        self,
        track_id: int,
        p_prev: Tuple[float, float],
        p_curr: Tuple[float, float],
        class_name: str,
        frame_idx: int,
        timestamp_sec: float,
        speed_kmh: Optional[float] = None,
    ) -> Optional[str]:
        """Check all lines for crossing event."""
        for line in self.lines:
            line_id = line.get("id", line.get("name", "line"))
            if track_id in self.crossed_tracks[line_id]:
                continue

            if "points" in line and len(line["points"]) >= 2:
                l_p1 = tuple(line["points"][0])
                l_p2 = tuple(line["points"][1])
            else:
                l_p1 = tuple(line.get("point1", [0, 0]))
                l_p2 = tuple(line.get("point2", [0, 0]))

            if self.intersect(p_prev, p_curr, l_p1, l_p2):
                dx = p_curr[0] - p_prev[0]
                dy = p_curr[1] - p_prev[1]
                actual_dir = "down" if dy > 0 else "up"

                # Check direction constraint if specified
                direction_match = True
                raw_dir = line.get("direction", "any")
                if isinstance(raw_dir, (list, tuple)) and len(raw_dir) >= 2:
                    target_dy = raw_dir[1]
                    if target_dy > 0.1 and dy < 0:
                        direction_match = False
                    elif target_dy < -0.1 and dy > 0:
                        direction_match = False
                elif isinstance(raw_dir, str):
                    target_str = raw_dir.lower()
                    if target_str in ("down", "in", "south") and dy < 0:
                        direction_match = False
                    elif target_str in ("up", "out", "north") and dy > 0:
                        direction_match = False

                if direction_match:
                    self.crossed_tracks[line_id].add(track_id)
                    self.counts[line_id] += 1
                    self.class_counts[line_id][class_name] += 1

                    event = {
                        "frame_idx": frame_idx,
                        "timestamp_sec": timestamp_sec,
                        "track_id": track_id,
                        "line_id": line_id,
                        "class_name": class_name,
                        "direction": actual_dir,
                        "speed_kmh": speed_kmh,
                    }
                    self.crossing_events.append(event)
                    return line_id
        return None

    def get_summary(self) -> Dict[str, Any]:
        """Compile count totals."""
        total = sum(self.counts.values())
        by_class: Dict[str, int] = defaultdict(int)
        for line_id, cdict in self.class_counts.items():
            for cname, cnt in cdict.items():
                by_class[cname] += cnt

        down_cnt = self.counts.get("line_1", self.counts.get("Downstream", 0))
        up_cnt = self.counts.get("line_2", self.counts.get("Upstream", 0))

        return {
            "total": total,
            "total_crossings": total,
            "in": down_cnt,
            "out": up_cnt,
            "direction_counts": {"down": down_cnt, "up": up_cnt},
            "by_line": dict(self.counts),
            "by_class": dict(by_class),
        }


# -------------------------------------------------------------------------
# Full Pipeline Execution Engine
# -------------------------------------------------------------------------
class TrafficAnalyticsPipeline:
    """Comprehensive pipeline orchestrating detection, tracking, counting, speed, and reporting."""

    def __init__(self, config_data: Dict[str, Any], cli_args: argparse.Namespace):
        self.config = config_data
        self.args = cli_args

        # 1. Pipeline configuration parameters
        self.video_path = cli_args.video or self.config.get("video_info", {}).get("source", None)
        self.max_frames = cli_args.max_frames
        self.device = cli_args.device

        # 2. Detector initialization
        weights_path = cli_args.weights or self.config.get("detection", {}).get("weights", None)
        conf_thresh = cli_args.conf or self.config.get("detection", {}).get("conf_threshold", 0.25)
        iou_thresh = cli_args.iou or self.config.get("detection", {}).get("iou_threshold", 0.45)
        is_mock = cli_args.mock or self.config.get("detection", {}).get("mock", False)

        self.detector = YOLODetector(
            weights_path=weights_path,
            conf_threshold=conf_thresh,
            iou_threshold=iou_thresh,
            classes=DHAKA_AI_CLASSES,
            device=self.device,
            mock=is_mock,
        )

        # 3. Tracker initialization
        if TRACKER_AVAILABLE:
            try:
                self.tracker = ByteTracker()
                logger.info("ByteTracker initialized.")
            except Exception:
                self.tracker = FallbackTracker()
        else:
            self.tracker = FallbackTracker()

        # 4. Geometry and Homography
        homography_cfg = self.config.get("homography") or self.config.get("speed_calibration") or {}
        img_pts = homography_cfg.get("image_points") or homography_cfg.get("src_points", None)
        world_pts = homography_cfg.get("world_points") or homography_cfg.get("dst_points", None)
        fps = float(self.config.get("video_info", {}).get("fps", 30.0))

        self.speed_estimator = HomographySpeedEstimator(
            image_points=img_pts,
            world_points=world_pts,
            fps=fps,
        )

        # 5. Counting Lines
        lines = self.config.get("counting_lines", [])
        if not lines:
            lines = [
                {"id": "line_1", "name": "Downstream", "point1": [320, 400], "point2": [960, 400], "direction": "down"},
                {"id": "line_2", "name": "Upstream", "point1": [260, 560], "point2": [1020, 560], "direction": "up"},
            ]
        self.lines = lines
        self.line_counter = LineCrossingDetector(self.lines)

        # 6. Visualizer
        self.visualizer = Visualizer(
            show_trajectories=True,
            show_dashboard=True,
            line_thickness=2,
        )

        # 7. Metrics & Analytics Tracking
        self.track_summary: Dict[int, Dict[str, Any]] = {}
        self.last_positions: Dict[int, Tuple[float, float]] = {}

    def run(self) -> None:
        """Execute video pipeline."""
        logger.info("Starting traffic analytics pipeline execution...")

        # Setup Video Capture
        cap = None
        if self.video_path and os.path.exists(self.video_path):
            cap = cv2.VideoCapture(self.video_path)
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        else:
            logger.info("No video file found; running in synthetic simulation mode.")
            fps = 30.0
            width, height = 1280, 720
            total_frames = 180

        self.speed_estimator.fps = fps

        # Video Writer
        writer = None
        if self.args.output_video:
            os.makedirs(os.path.dirname(os.path.abspath(self.args.output_video)), exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(self.args.output_video, fourcc, fps, (width, height))
            logger.info("Video writer initialized: %s", self.args.output_video)

        frame_idx = 0
        start_time = time.time()
        max_f = self.max_frames if self.max_frames is not None else total_frames

        try:
            while frame_idx < max_f:
                if cap is not None:
                    ret, frame = cap.read()
                    if not ret or frame is None:
                        break
                else:
                    # Synthetic test frame with realistic road
                    frame = np.full((height, width, 3), 32, dtype=np.uint8)
                    road_poly = np.array([
                        (int(width * 0.20), 0), (int(width * 0.80), 0),
                        (int(width * 0.95), height), (int(width * 0.05), height)
                    ], dtype=np.int32)
                    cv2.fillPoly(frame, [road_poly], (52, 53, 56))
                    cv2.line(frame, (int(width * 0.20), 0), (int(width * 0.05), height), (240, 240, 240), 4)
                    cv2.line(frame, (int(width * 0.80), 0), (int(width * 0.95), height), (240, 240, 240), 4)
                    dash_offset = (frame_idx * 7) % 40
                    for y in range(dash_offset - 40, height, 40):
                        cv2.line(frame, (int(width * 0.5), max(0, y)), (int(width * 0.5), min(height, y + 22)), (0, 220, 240), 3)

                timestamp_sec = frame_idx / fps

                # 1. Detection
                detections = self.detector.detect(frame)

                # 2. Tracking
                tracks = self.tracker.update(detections, frame=frame)

                # 3. Analytics: Speed Estimation & Line Crossing
                active_track_dicts = []
                speeds_this_frame = []

                for trk in tracks:
                    # Normalize track coordinates and id
                    if isinstance(trk, dict):
                        tid = trk.get("track_id", 0)
                        bbox = trk.get("bbox", [0, 0, 0, 0])
                        cname = trk.get("class_name", "car")
                    else:
                        tid = getattr(trk, "track_id", getattr(trk, "id", 0))
                        bbox = trk.tlbr if hasattr(trk, "tlbr") else trk.bbox
                        cname = getattr(trk, "class_name", "car")

                    bc = ((bbox[0] + bbox[2]) / 2.0, bbox[3])

                    # Speed Estimation
                    speed_kmh = self.speed_estimator.update_speed(tid, bc, frame_idx)
                    if speed_kmh is not None:
                        speeds_this_frame.append(speed_kmh)

                    # Line Crossing Check
                    prev_bc = self.last_positions.get(tid, bc)
                    crossed_line = self.line_counter.update(
                        track_id=tid,
                        p_prev=prev_bc,
                        p_curr=bc,
                        class_name=cname,
                        frame_idx=frame_idx,
                        timestamp_sec=timestamp_sec,
                        speed_kmh=speed_kmh,
                    )
                    self.last_positions[tid] = bc

                    # Track summary accumulation for CSV export
                    if tid not in self.track_summary:
                        self.track_summary[tid] = {
                            "track_id": tid,
                            "vehicle_class": cname,
                            "first_frame": frame_idx,
                            "last_frame": frame_idx,
                            "first_timestamp_sec": timestamp_sec,
                            "last_timestamp_sec": timestamp_sec,
                            "speeds": [],
                            "crossed_lines": [],
                            "positions": [],
                        }

                    tsum = self.track_summary[tid]
                    tsum["last_frame"] = frame_idx
                    tsum["last_timestamp_sec"] = timestamp_sec
                    tsum["positions"].append(bc)
                    if speed_kmh:
                        tsum["speeds"].append(speed_kmh)
                    if crossed_line and crossed_line not in tsum["crossed_lines"]:
                        tsum["crossed_lines"].append(crossed_line)

                    active_track_dicts.append({
                        "track_id": tid,
                        "bbox": bbox,
                        "class_name": cname,
                        "speed_kmh": speed_kmh,
                    })

                # 4. Visualization & HUD
                counts_summary = self.line_counter.get_summary()
                avg_speed = float(np.mean(speeds_this_frame)) if speeds_this_frame else 0.0

                annotated = self.visualizer.draw(
                    frame=frame,
                    tracks=active_track_dicts,
                    counting_lines=self.lines,
                    counts=counts_summary,
                    speed_stats={"avg_speed_kmh": avg_speed},
                    calibration_roi=self.config.get("homography", {}).get("image_points", None),
                    frame_idx=frame_idx,
                    fps=fps,
                )

                if writer is not None:
                    writer.write(annotated)

                if self.args.show:
                    cv2.imshow("Dhaka-AI Live Pipeline", annotated)
                    if cv2.waitKey(1) & 0xFF == 27:
                        break

                frame_idx += 1
                if frame_idx % 30 == 0 or frame_idx == max_f:
                    logger.info("Processed frame %d/%d (Total counted: %d)", frame_idx, max_f, counts_summary["total"])

        finally:
            if cap is not None:
                cap.release()
            if writer is not None:
                writer.release()
            cv2.destroyAllWindows()

        elapsed = time.time() - start_time
        fps_proc = frame_idx / elapsed if elapsed > 0 else 0.0
        logger.info("Pipeline completed: %d frames processed in %.2fs (%.1f FPS)", frame_idx, elapsed, fps_proc)

        # 5. Export Per-Track CSV
        self._export_track_csv(fps)

        # 6. Export Per-Minute Count CSV and Matplotlib Chart
        self._export_minute_analytics()

    def _export_track_csv(self, fps: float) -> None:
        """Export per-vehicle track metrics to CSV."""
        out_csv = self.args.output_csv
        os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)

        fieldnames = [
            "track_id",
            "vehicle_class",
            "first_frame",
            "last_frame",
            "first_timestamp_sec",
            "last_timestamp_sec",
            "duration_sec",
            "avg_speed_kmh",
            "max_speed_kmh",
            "total_distance_meters",
            "crossed_lines",
            "counted",
        ]

        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()

            for tid, info in sorted(self.track_summary.items()):
                speeds = info["speeds"]
                avg_spd = round(float(np.mean(speeds)), 2) if speeds else 0.0
                max_spd = round(float(np.max(speeds)), 2) if speeds else 0.0
                dur = round(info["last_timestamp_sec"] - info["first_timestamp_sec"], 2)

                # Compute approximate ground distance
                dist_m = float(info.get("total_dist_m", 0.0))
                if dist_m <= 0.0 and len(info["positions"]) > 1:
                    positions = info["positions"]
                    for i in range(1, len(positions)):
                        p1 = self.speed_estimator.project_point(positions[i - 1])
                        p2 = self.speed_estimator.project_point(positions[i])
                        if p1 and p2:
                            dist_m += math.hypot(p2[0] - p1[0], p2[1] - p1[1])

                writer.writerow({
                    "track_id": tid,
                    "vehicle_class": info["vehicle_class"],
                    "first_frame": info["first_frame"],
                    "last_frame": info["last_frame"],
                    "first_timestamp_sec": round(info["first_timestamp_sec"], 2),
                    "last_timestamp_sec": round(info["last_timestamp_sec"], 2),
                    "duration_sec": dur,
                    "avg_speed_kmh": avg_spd,
                    "max_speed_kmh": max_spd,
                    "total_distance_meters": round(dist_m, 2),
                    "crossed_lines": ";".join(info["crossed_lines"]),
                    "counted": "yes" if len(info["crossed_lines"]) > 0 else "no",
                })

        logger.info("Per-track CSV export written to: %s", out_csv)

    def _export_minute_analytics(self, render_chart: bool = True) -> None:
        """Aggregate counts into 1-minute time windows and render publication-ready chart."""
        events = self.line_counter.crossing_events

        # Group by minute bucket
        minute_groups: Dict[int, Dict[str, Any]] = defaultdict(lambda: {
            "total": 0,
            "in": 0,
            "out": 0,
            "by_class": defaultdict(int),
        })

        for ev in events:
            minute_idx = int(ev["timestamp_sec"] // 60) + 1  # 1-indexed minute
            grp = minute_groups[minute_idx]
            grp["total"] += 1
            if ev["direction"] == "down":
                grp["in"] += 1
            else:
                grp["out"] += 1
            grp["by_class"][ev["class_name"]] += 1

        # Fallback if no crossing events (e.g. short test video)
        if not minute_groups:
            minute_groups[1] = {"total": 0, "in": 0, "out": 0, "by_class": defaultdict(int)}

        # Write Minute CSV
        min_csv = self.args.output_minute_csv
        os.makedirs(os.path.dirname(os.path.abspath(min_csv)), exist_ok=True)
        with open(min_csv, "w", newline="", encoding="utf-8") as f:
            fieldnames = ["minute", "total_count", "in_downstream", "out_upstream", "class_breakdown"]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for m_idx in sorted(minute_groups.keys()):
                grp = minute_groups[m_idx]
                breakdown = "; ".join([f"{k}:{v}" for k, v in grp["by_class"].items()])
                writer.writerow({
                    "minute": m_idx,
                    "total_count": grp["total"],
                    "in_downstream": grp["in"],
                    "out_upstream": grp["out"],
                    "class_breakdown": breakdown,
                })
        logger.info("Per-minute traffic CSV written to: %s", min_csv)

        if not render_chart:
            return

        # Render Matplotlib Chart
        chart_path = self.args.output_chart
        try:
            import matplotlib
            matplotlib.use("Agg")  # Headless backend
            import matplotlib.pyplot as plt
            import matplotlib.ticker as ticker

            os.makedirs(os.path.dirname(os.path.abspath(chart_path)), exist_ok=True)
            minutes = sorted(minute_groups.keys())
            total_counts = [minute_groups[m]["total"] for m in minutes]
            in_counts = [minute_groups[m]["in"] for m in minutes]
            out_counts = [minute_groups[m]["out"] for m in minutes]

            fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=120)
            # Modern high-contrast dark theme
            fig.patch.set_facecolor("#161b22")
            ax.set_facecolor("#0d1117")

            x = np.arange(len(minutes))
            width = 0.35

            rects1 = ax.bar(x - width / 2, in_counts, width, label="IN (Downstream)", color="#2ea043", edgecolor="#3fb950", linewidth=1.2)
            rects2 = ax.bar(x + width / 2, out_counts, width, label="OUT (Upstream)", color="#1f6feb", edgecolor="#58a6ff", linewidth=1.2)

            ax.set_ylabel("Vehicle Volume", color="#8b949e", fontsize=10, labelpad=8)
            ax.set_xlabel("Time (Minute)", color="#8b949e", fontsize=10, labelpad=8)
            ax.set_title("Dhaka-AI Vehicle Flow per Minute (Directional Breakdown)", color="#f0f6fc", fontsize=12, pad=14, fontweight="bold")
            ax.set_xticks(x)

            # Prevent text collision/overlap on x-axis
            rot = 35 if len(minutes) > 5 else 0
            ha = "right" if rot > 0 else "center"
            ax.set_xticklabels([f"Min {m}" for m in minutes], color="#c9d1d9", fontsize=9, rotation=rot, ha=ha)

            max_val = max(max(in_counts, default=0), max(out_counts, default=0))
            if max_val == 0:
                ax.set_ylim(0, 5)
                # Informative notice explaining zero count with no overlapping text
                ax.text(0.5, 0.55, "No Vehicle Crossings Detected Yet (Count: 0)\n(গাড়ি এখনও ট্র্যাকিং লাইন পার হয়নি)",
                        transform=ax.transAxes, color="#8b949e", fontsize=11, fontweight="bold",
                        ha="center", va="center", bbox=dict(boxstyle="round,pad=0.6", facecolor="#21262d", edgecolor="#30363d", alpha=0.9))
            else:
                y_upper = max(int(max_val * 1.35) + 2, 5)
                ax.set_ylim(0, y_upper)
                # Value labels cleanly positioned above bars without collision
                ax.bar_label(rects1, padding=3, color="#7ee787", fontsize=9, fontweight="bold", fmt="%d")
                ax.bar_label(rects2, padding=3, color="#79c0ff", fontsize=9, fontweight="bold", fmt="%d")

            ax.yaxis.set_major_locator(ticker.MaxNLocator(integer=True))
            ax.tick_params(axis="y", colors="#c9d1d9", labelsize=9)
            ax.grid(axis="y", color="#30363d", linestyle="--", linewidth=0.8, alpha=0.7)
            for spine in ax.spines.values():
                spine.set_color("#30363d")

            ax.legend(facecolor="#161b22", edgecolor="#30363d", labelcolor="#c9d1d9", fontsize=9, loc="upper right")
            plt.tight_layout(pad=1.5)
            plt.savefig(chart_path, facecolor=fig.get_facecolor(), bbox_inches="tight")
            plt.close()
            logger.info("Per-minute traffic flow chart saved to: %s", chart_path)
        except Exception as e:
            logger.warning("Could not generate matplotlib chart: %s", e)


def load_config_file(config_path: Optional[str]) -> Dict[str, Any]:
    """Load configuration from YAML file or return robust fallback dictionary."""
    if config_path and os.path.exists(config_path):
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
                if isinstance(data, dict):
                    logger.info("Loaded pipeline configuration from: %s", config_path)
                    return data
        except Exception as e:
            logger.warning("Error reading config file %s: %s", config_path, e)

    logger.info("Using built-in default pipeline configuration.")
    return {
        "video_info": {"width": 1280, "height": 720, "fps": 30.0},
        "detection": {"conf_threshold": 0.25, "iou_threshold": 0.45, "mock": False},
        "homography": {
            "image_points": [[480, 250], [800, 250], [1080, 680], [200, 680]],
            "world_points": [[0.0, 0.0], [3.5, 0.0], [3.5, 25.0], [0.0, 25.0]],
            "road_width_meters": 3.5,
            "road_length_meters": 25.0,
        },
        "counting_lines": [
            {"id": "line_1", "name": "Downstream", "point1": [300, 420], "point2": [980, 420], "direction": "down"},
            {"id": "line_2", "name": "Upstream", "point1": [240, 580], "point2": [1040, 580], "direction": "up"},
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Dhaka-AI Traffic Video Analytics & Vehicle Counting Pipeline")
    parser.add_argument("--video", "-v", type=str, default=None, help="Input video file path or webcam index")
    parser.add_argument("--config", "-c", type=str, default="configs/default_pipeline.yaml", help="Config YAML path")
    parser.add_argument("--calibration", type=str, default="configs/calibration.yaml", help="Calibration YAML path")
    parser.add_argument("--weights", "-w", type=str, default=None, help="YOLO weights file (.pt or .onnx)")
    parser.add_argument("--output-video", "-o", type=str, default="outputs/annotated_traffic.mp4", help="Annotated video output")
    parser.add_argument("--output-csv", type=str, default="outputs/track_summary.csv", help="Per-track CSV export path")
    parser.add_argument("--output-minute-csv", type=str, default="outputs/counts_per_minute.csv", help="Per-minute count CSV")
    parser.add_argument("--output-chart", type=str, default="outputs/counts_per_minute.png", help="Per-minute traffic chart")
    parser.add_argument("--device", type=str, default=None, help="Compute device ('cpu', 'cuda', etc.)")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.45, help="IoU threshold for NMS")
    parser.add_argument("--max-frames", "-m", type=int, default=None, help="Max frames to process")
    parser.add_argument("--mock", action="store_true", help="Run detector in synthetic mock mode")
    parser.add_argument("--show", action="store_true", help="Display live OpenCV window")

    args = parser.parse_args()

    # Load configuration: start with main config, merge calibration if available
    cfg = load_config_file(args.config)
    if os.path.exists(args.calibration):
        calib_cfg = load_config_file(args.calibration)
        if "homography" in calib_cfg:
            cfg["homography"] = calib_cfg["homography"]
        if "counting_lines" in calib_cfg:
            cfg["counting_lines"] = calib_cfg["counting_lines"]
        if "ignore_polygons" in calib_cfg:
            cfg["ignore_polygons"] = calib_cfg["ignore_polygons"]

    pipeline = TrafficAnalyticsPipeline(cfg, args)
    pipeline.run()


if __name__ == "__main__":
    main()
