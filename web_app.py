#!/usr/bin/env python3
"""Web Dashboard for Dhaka Mixed-Traffic Video Analytics Pipeline.

Provides:
- Live MJPEG stream of traffic detection, tracking, counting & speed estimation.
- Real-time statistics API (active vehicles, directional counts, class breakdown, speed).
- Live track summary table & per-minute flow charts.
- Controls to start, pause, reset, or switch videos/mock mode.
"""

from collections import defaultdict
import csv
import json
import logging
import math
import os
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional

if "MPLCONFIGDIR" not in os.environ:
    os.environ["MPLCONFIGDIR"] = os.path.join(tempfile.gettempdir(), "matplotlib_cv_cache")

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
from flask import Flask, Response, jsonify, render_template_string, request, send_from_directory

from run_pipeline import TrafficAnalyticsPipeline, load_config_file
from src.detection.detector import DHAKA_AI_CLASSES

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] [%(levelname)s] %(message)s")
logger = logging.getLogger("WebDashboard")

app = Flask(__name__)

# Global state for pipeline stream
class PipelineStreamer:
    def __init__(self):
        self.lock = threading.Lock()
        self.running = False
        self.paused = False
        self.current_frame_bytes: Optional[bytes] = None
        self.thread: Optional[threading.Thread] = None
        self.pipeline: Optional[TrafficAnalyticsPipeline] = None
        self.video_source: Optional[str] = None
        self.mock: bool = False
        self.weights_path: Optional[str] = None

        # Persistent storage across loops, stream changes and server restarts
        self.saved_tracks: Dict[int, Dict[str, Any]] = {}
        self.track_id_offset: int = 0
        self.cumulative_in: int = 0
        self.cumulative_out: int = 0
        self.cumulative_total: int = 0
        self.crossing_events: List[Dict[str, Any]] = []
        self.global_frame_counter: int = 0

        # VS13 Benchmark 50-video playlist support (http://slobodan.ucg.ac.me/science/vs13/)
        self.vs13_playlist_mode: bool = False
        self.vs13_videos: List[Dict[str, Any]] = []
        self.current_vs13_idx: int = 0
        self.current_gt_speed: Optional[float] = None
        self._load_vs13_videos()

        self.stats: Dict[str, Any] = {
            "fps": 0.0,
            "frame_idx": 0,
            "total_counted": 0,
            "in_count": 0,
            "out_count": 0,
            "active_tracks": 0,
            "avg_speed_kmh": 0.0,
            "classes": {},
            "current_video": "dhaka_daylight_traffic.mp4",
            "vs13_gt_speed": None,
            "vs13_playlist_mode": False,
            "vs13_current_idx": 0,
            "vs13_total_videos": 0,
        }
        self._load_existing_csv_state()

    def _load_vs13_videos(self):
        """Index all 50 official VS13 benchmark videos sorted naturally by vehicle model and speed."""
        vs13_dir = "data/VS13"
        videos = []
        if os.path.exists(vs13_dir):
            files = [f for f in os.listdir(vs13_dir) if f.endswith(".MP4")]
            def _sort_key(fname):
                base = fname.rsplit(".", 1)[0]
                parts = base.split("_")
                model = parts[0]
                spd_num = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0
                return (model, spd_num)

            sorted_files = sorted(files, key=_sort_key)
            for idx, f in enumerate(sorted_files):
                txt_name = f.rsplit(".", 1)[0] + ".txt"
                txt_path = os.path.join(vs13_dir, txt_name)
                spd = None
                if os.path.exists(txt_path):
                    try:
                        with open(txt_path, "r", encoding="utf-8") as tf:
                            parts = tf.read().strip().split()
                            if parts:
                                spd = float(parts[0])
                    except Exception:
                        pass
                model_name = "Mazda 3" if "Mazda" in f else ("Peugeot 208" if "Peugeot" in f else "Car")
                spd_str = f"{spd:.1f}" if isinstance(spd, float) else str(spd or "-")
                label = f"[{idx+1:02d}/50] {model_name} (GT: {spd_str} km/h) - {f}"
                videos.append({
                    "index": idx + 1,
                    "filename": f,
                    "path": f"data/VS13/{f}",
                    "model": model_name,
                    "speed": spd,
                    "speed_str": spd_str,
                    "label": label,
                    "url": "http://slobodan.ucg.ac.me/science/vs13/",
                })
        self.vs13_videos = videos
        logger.info("Loaded and connected %d official VS13 benchmark videos from %s", len(self.vs13_videos), vs13_dir)

    def play_vs13_video(self, idx_or_path: Any) -> Optional[Dict[str, Any]]:
        """Immediately switch video stream to a specific VS13 video from the 50 dataset videos."""
        target_item = None
        if isinstance(idx_or_path, int) and 0 <= idx_or_path < len(self.vs13_videos):
            target_item = self.vs13_videos[idx_or_path]
            self.current_vs13_idx = idx_or_path
        elif isinstance(idx_or_path, str):
            for i, v in enumerate(self.vs13_videos):
                if v["path"] == idx_or_path or v["filename"] == idx_or_path or os.path.basename(idx_or_path) == v["filename"]:
                    target_item = v
                    self.current_vs13_idx = i
                    break

        if target_item:
            self.current_gt_speed = target_item.get("speed")
            logger.info("Switching to VS13 video [%d/50]: %s (GT Speed: %s km/h)",
                        self.current_vs13_idx + 1, target_item["filename"], target_item.get("speed_str"))
            self.start(video_path=target_item["path"], mock=False, weights=self.weights_path)
            return target_item
        return None

    def next_vs13_video(self) -> Optional[Dict[str, Any]]:
        """Advance to the next video in the VS13 50-video sequence."""
        if not self.vs13_videos:
            return None
        next_idx = (self.current_vs13_idx + 1) % len(self.vs13_videos)
        return self.play_vs13_video(next_idx)

    def prev_vs13_video(self) -> Optional[Dict[str, Any]]:
        """Return to the previous video in the VS13 50-video sequence."""
        if not self.vs13_videos:
            return None
        prev_idx = (self.current_vs13_idx - 1) % len(self.vs13_videos)
        return self.play_vs13_video(prev_idx)

    def set_vs13_playlist_mode(self, enabled: bool):
        """Toggle continuous sequential auto-play across all 50 VS13 videos."""
        self.vs13_playlist_mode = bool(enabled)
        with self.lock:
            self.stats["vs13_playlist_mode"] = self.vs13_playlist_mode
        logger.info("VS13 50-video continuous auto-play mode set to: %s", self.vs13_playlist_mode)

    def _load_existing_csv_state(self):
        """Load past records from project CSV files so counts and IDs never restart from 0."""
        os.makedirs("outputs", exist_ok=True)
        summary_path = "outputs/track_summary.csv"
        max_tid = 0
        if os.path.exists(summary_path):
            try:
                with open(summary_path, "r", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    for r in reader:
                        try:
                            tid = int(r.get("track_id", 0))
                            max_tid = max(max_tid, tid)
                            self.saved_tracks[tid] = r
                        except ValueError:
                            pass
            except Exception as e:
                logger.warning("Error loading track_summary.csv: %s", e)

        crossings_path = "outputs/crossings_log.csv"
        c_in = 0
        c_out = 0
        if os.path.exists(crossings_path):
            try:
                with open(crossings_path, "r", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    for r in reader:
                        self.crossing_events.append(r)
                        direction = str(r.get("direction", "")).upper()
                        if direction == "IN" or "down" in str(r.get("line_id", "")).lower() or "line_1" in str(r.get("line_id", "")).lower():
                            c_in += 1
                        else:
                            c_out += 1
            except Exception as e:
                logger.warning("Error loading crossings_log.csv: %s", e)
        else:
            with open(crossings_path, "w", newline="", encoding="utf-8") as f:
                f.write("timestamp,frame_idx,track_id,class_name,direction,speed_kmh,line_id\n")

        self.track_id_offset = max_tid
        self.cumulative_in = c_in
        self.cumulative_out = c_out
        self.cumulative_total = c_in + c_out

        with self.lock:
            self.stats["total_counted"] = self.cumulative_total
            self.stats["in_count"] = self.cumulative_in
            self.stats["out_count"] = self.cumulative_out
            self.stats["frame_idx"] = len(self.saved_tracks)
        logger.info("Loaded persistent CSV state: max_track_id=%d, total_crossings=%d (IN: %d, OUT: %d)",
                    max_tid, self.cumulative_total, c_in, c_out)

        # Pre-render chart immediately on startup from loaded crossing records so it is never blank
        minute_groups = defaultdict(lambda: {"total": 0, "in": 0, "out": 0, "by_class": defaultdict(int)})
        for ev in self.crossing_events:
            f_idx = int(ev.get("frame_idx", 0))
            m_idx = max(1, int(f_idx // (30 * 60)) + 1)
            grp = minute_groups[m_idx]
            grp["total"] += 1
            dir_str = str(ev.get("direction", "")).upper()
            if dir_str == "IN":
                grp["in"] += 1
            else:
                grp["out"] += 1
            cname = ev.get("class_name", "car")
            grp["by_class"][cname] += 1

        if not minute_groups and self.cumulative_total > 0:
            minute_groups[1] = {"total": self.cumulative_total, "in": self.cumulative_in, "out": self.cumulative_out, "by_class": defaultdict(int)}

        self._render_chart(minute_groups)

    def _render_chart(self, minute_groups: Dict[int, Dict[str, Any]]):
        """Render high-contrast directional volume chart to outputs/counts_per_minute.png with non-overlapping labels."""
        try:
            if not minute_groups:
                mins = [1]
                in_counts = [0]
                out_counts = [0]
            else:
                all_mins = sorted(minute_groups.keys())
                start_m = min(all_mins)
                end_m = max(all_mins)
                mins = list(range(start_m, end_m + 1))
                in_counts = [minute_groups[m].get("in", 0) if m in minute_groups else 0 for m in mins]
                out_counts = [minute_groups[m].get("out", 0) if m in minute_groups else 0 for m in mins]

            if len(mins) > 15:
                mins = mins[-15:]
                in_counts = in_counts[-15:]
                out_counts = out_counts[-15:]

            fig, ax = plt.subplots(figsize=(9.2, 4.2), dpi=100)
            fig.patch.set_facecolor("#161b22")
            ax.set_facecolor("#0d1117")

            x = np.arange(len(mins))
            width = 0.28 if len(mins) <= 4 else 0.35
            gap = 0.025

            rects1 = ax.bar(x - width / 2 - gap, in_counts, width, label="IN (Downstream)", color="#2ea043", edgecolor="#3fb950", linewidth=1.2)
            rects2 = ax.bar(x + width / 2 + gap, out_counts, width, label="OUT (Upstream)", color="#1f6feb", edgecolor="#58a6ff", linewidth=1.2)

            if len(mins) == 1:
                ax.set_xlim(-0.85, 0.85)
            elif len(mins) <= 3:
                ax.set_xlim(-0.65, len(mins) - 0.35)

            ax.set_title("Dhaka Traffic Flow per Minute (Directional Breakdown)", color="#c9d1d9", fontsize=12, pad=12, fontweight="bold")
            ax.set_xlabel("Time (Minute)", color="#8b949e", fontsize=10, labelpad=8)
            ax.set_ylabel("Vehicle Volume", color="#8b949e", fontsize=10, labelpad=8)
            ax.set_xticks(x)
            rot = 30 if len(mins) > 6 else 0
            ha = "right" if rot > 0 else "center"
            ax.set_xticklabels([f"Min {m}" for m in mins], color="#c9d1d9", fontsize=9, rotation=rot, ha=ha)

            max_val = max(max(in_counts, default=0), max(out_counts, default=0))
            if max_val == 0:
                ax.set_ylim(0, 5)
                ax.text(0.5, 0.55, "No Vehicle Crossings Detected Yet (Count: 0)\n(Waiting for vehicles to cross line)",
                        transform=ax.transAxes, color="#8b949e", fontsize=11, fontweight="bold",
                        ha="center", va="center", bbox=dict(boxstyle="round,pad=0.6", facecolor="#21262d", edgecolor="#30363d", alpha=0.9))
            else:
                y_upper = max(int(max_val * 1.35) + 3, 5)
                ax.set_ylim(0, y_upper)
                # Value labels on top of bars with clean padding so they never overlap
                ax.bar_label(rects1, padding=3, color="#7ee787", fontsize=8.5, fontweight="bold", fmt="%d")
                ax.bar_label(rects2, padding=3, color="#79c0ff", fontsize=8.5, fontweight="bold", fmt="%d")

            ax.yaxis.set_major_locator(ticker.MaxNLocator(integer=True))
            ax.tick_params(axis="y", colors="#c9d1d9", labelsize=9)
            ax.grid(axis="y", color="#30363d", linestyle="--", linewidth=0.8, alpha=0.7)
            for spine in ax.spines.values():
                spine.set_color("#30363d")

            ax.legend(facecolor="#161b22", edgecolor="#30363d", labelcolor="#c9d1d9", fontsize=9, loc="upper right")
            fig.tight_layout(pad=1.5)

            chart_path = "outputs/counts_per_minute.png"
            os.makedirs("outputs", exist_ok=True)
            fig.savefig(chart_path, facecolor=fig.get_facecolor(), bbox_inches="tight")
            plt.close(fig)
            logger.info("Successfully updated directional volume chart: %s", chart_path)
        except Exception as e:
            logger.warning("Error rendering volume chart: %s", e)

    def _append_crossing_to_csv(self, ev: Dict[str, Any]):
        """Instantly append each vehicle crossing event to outputs/crossings_log.csv."""
        crossings_path = "outputs/crossings_log.csv"
        file_exists = os.path.exists(crossings_path) and os.path.getsize(crossings_path) > 0
        try:
            with open(crossings_path, "a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=[
                    "timestamp", "frame_idx", "track_id", "class_name", "direction", "speed_kmh", "line_id"
                ])
                if not file_exists:
                    writer.writeheader()
                writer.writerow(ev)
                f.flush()
        except Exception as e:
            logger.warning("Error auto-saving crossing to CSV: %s", e)

    def _auto_save_all_csvs(self, render_chart: bool = False):
        """Auto-save all project CSV files (track summary, minute analytics) continuously."""
        try:
            # 1. Merge in-memory tracks with persistent tracks
            merged_tracks: Dict[int, Dict[str, Any]] = dict(self.saved_tracks)
            if self.pipeline and hasattr(self.pipeline, "track_summary"):
                for tid, info in self.pipeline.track_summary.items():
                    speeds = info.get("speeds", [])
                    avg_spd = round(float(np.mean(speeds)), 2) if speeds else 0.0
                    max_spd = round(float(np.max(speeds)), 2) if speeds else 0.0
                    dur = round(info.get("last_timestamp_sec", 0.0) - info.get("first_timestamp_sec", 0.0), 2)
                    dist_m = float(info.get("total_dist_m", 0.0))
                    cl = info.get("crossed_lines", [])
                    merged_tracks[tid] = {
                        "track_id": tid,
                        "vehicle_class": info.get("vehicle_class", "car"),
                        "first_frame": info.get("first_frame", 0),
                        "last_frame": info.get("last_frame", 0),
                        "first_timestamp_sec": round(info.get("first_timestamp_sec", 0.0), 2),
                        "last_timestamp_sec": round(info.get("last_timestamp_sec", 0.0), 2),
                        "duration_sec": dur,
                        "avg_speed_kmh": avg_spd,
                        "max_speed_kmh": max_spd,
                        "total_distance_meters": round(dist_m, 2),
                        "crossed_lines": ";".join(cl) if isinstance(cl, list) else str(cl),
                        "counted": "yes" if len(cl) > 0 else "no",
                    }

            summary_path = "outputs/track_summary.csv"
            fieldnames = [
                "track_id", "vehicle_class", "first_frame", "last_frame",
                "first_timestamp_sec", "last_timestamp_sec", "duration_sec",
                "avg_speed_kmh", "max_speed_kmh", "total_distance_meters",
                "crossed_lines", "counted"
            ]
            with open(summary_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                for tid in sorted(merged_tracks.keys()):
                    writer.writerow(merged_tracks[tid])

            self.saved_tracks = merged_tracks

            # 2. Group by minute bucket and export outputs/counts_per_minute.csv
            minute_groups = defaultdict(lambda: {"total": 0, "in": 0, "out": 0, "by_class": defaultdict(int)})
            for ev in self.crossing_events:
                f_idx = int(ev.get("frame_idx", 0))
                m_idx = max(1, int(f_idx // (30 * 60)) + 1)
                grp = minute_groups[m_idx]
                grp["total"] += 1
                dir_str = str(ev.get("direction", "")).upper()
                if dir_str == "IN":
                    grp["in"] += 1
                else:
                    grp["out"] += 1
                cname = ev.get("class_name", "car")
                grp["by_class"][cname] += 1

            if not minute_groups:
                minute_groups[1] = {"total": self.cumulative_total, "in": self.cumulative_in, "out": self.cumulative_out, "by_class": defaultdict(int)}

            min_csv = "outputs/counts_per_minute.csv"
            with open(min_csv, "w", newline="", encoding="utf-8") as f:
                m_fieldnames = ["minute", "total_count", "in_downstream", "out_upstream", "class_breakdown"]
                writer = csv.DictWriter(f, fieldnames=m_fieldnames)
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

            if render_chart:
                self._render_chart(minute_groups)
        except Exception as e:
            logger.warning("Error auto-saving CSVs: %s", e)

    def clear_history(self):
        """Explicitly clear accumulated history and CSV files if requested by user."""
        with self.lock:
            self.saved_tracks.clear()
            self.track_id_offset = 0
            self.cumulative_in = 0
            self.cumulative_out = 0
            self.cumulative_total = 0
            self.crossing_events.clear()
            self.global_frame_counter = 0
            self.stats["total_counted"] = 0
            self.stats["in_count"] = 0
            self.stats["out_count"] = 0
            if self.pipeline and hasattr(self.pipeline, "track_summary"):
                self.pipeline.track_summary.clear()
        os.makedirs("outputs", exist_ok=True)
        with open("outputs/crossings_log.csv", "w", newline="", encoding="utf-8") as f:
            f.write("timestamp,frame_idx,track_id,class_name,direction,speed_kmh,line_id\n")
        with open("outputs/track_summary.csv", "w", newline="", encoding="utf-8") as f:
            f.write("track_id,vehicle_class,first_frame,last_frame,first_timestamp_sec,last_timestamp_sec,duration_sec,avg_speed_kmh,max_speed_kmh,total_distance_meters,crossed_lines,counted\n")
        with open("outputs/counts_per_minute.csv", "w", newline="", encoding="utf-8") as f:
            f.write("minute,total_count,in_downstream,out_upstream,class_breakdown\n")
        self._render_chart({1: {"total": 0, "in": 0, "out": 0, "by_class": {}}})
        logger.info("Cleared all CSV records and reset counters.")

    def start(self, video_path: Optional[str] = None, mock: bool = False, weights: Optional[str] = None):
        with self.lock:
            self.running = False
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=1.0)

        # Before restarting pipeline, cache any active in-memory tracks
        if self.pipeline and hasattr(self.pipeline, "track_summary"):
            for tid, info in self.pipeline.track_summary.items():
                self.saved_tracks[tid] = info
            max_seen = max(self.saved_tracks.keys(), default=0)
            self.track_id_offset = max(self.track_id_offset, max_seen)

        self.video_source = video_path
        self.mock = mock
        self.weights_path = weights
        if video_path and self.vs13_videos:
            matched = False
            for idx, v in enumerate(self.vs13_videos):
                if v["path"] == video_path or v["filename"] == video_path or os.path.basename(video_path) == v["filename"]:
                    self.current_vs13_idx = idx
                    self.current_gt_speed = v.get("speed")
                    matched = True
                    break
            if not matched:
                self.current_gt_speed = None
        else:
            self.current_gt_speed = None

        self.running = True
        self.paused = False

        self.thread = threading.Thread(target=self._run_loop, daemon=True)
        self.thread.start()

    def pause(self):
        self.paused = not self.paused

    def stop(self):
        with self.lock:
            self.running = False

    def _create_synthetic_frame(self, frame_idx: int) -> np.ndarray:
        width, height = 1280, 720
        frame = np.full((height, width, 3), 32, dtype=np.uint8)
        left_top = (int(width * 0.20), 0)
        left_bot = (int(width * 0.05), height)
        right_top = (int(width * 0.80), 0)
        right_bot = (int(width * 0.95), height)
        road_poly = np.array([left_top, right_top, right_bot, left_bot], dtype=np.int32)
        cv2.fillPoly(frame, [road_poly], (52, 53, 56))
        num_curb_blocks = 24
        for i in range(num_curb_blocks):
            t1 = i / num_curb_blocks
            t2 = (i + 1) / num_curb_blocks
            curb_color = (40, 40, 220) if i % 2 == 0 else (230, 230, 230)
            lx1 = int(left_top[0] * (1 - t1) + left_bot[0] * t1)
            ly1 = int(left_top[1] * (1 - t1) + left_bot[1] * t1)
            lx2 = int(left_top[0] * (1 - t2) + left_bot[0] * t2)
            ly2 = int(left_top[1] * (1 - t2) + left_bot[1] * t2)
            cv2.line(frame, (lx1 - 3, ly1), (lx2 - 3, ly2), curb_color, 6)
            rx1 = int(right_top[0] * (1 - t1) + right_bot[0] * t1)
            ry1 = int(right_top[1] * (1 - t1) + right_bot[1] * t1)
            rx2 = int(right_top[0] * (1 - t2) + right_bot[0] * t2)
            ry2 = int(right_top[1] * (1 - t2) + right_bot[1] * t2)
            cv2.line(frame, (rx1 + 3, ry1), (rx2 + 3, ry2), curb_color, 6)
        cv2.line(frame, left_top, left_bot, (240, 240, 240), 4)
        cv2.line(frame, right_top, right_bot, (240, 240, 240), 4)
        dash_offset = (frame_idx * 7) % 40
        for y in range(dash_offset - 40, height, 40):
            cv2.line(frame, (int(width * 0.5), max(0, y)), (int(width * 0.5), min(height, y + 22)), (0, 220, 240), 3)
            cv2.line(frame, (int(width * 0.32), max(0, y)), (int(width * 0.32), min(height, y + 16)), (160, 160, 160), 2)
            cv2.line(frame, (int(width * 0.68), max(0, y)), (int(width * 0.68), min(height, y + 16)), (160, 160, 160), 2)
        return frame

    def _run_loop(self):
        class DummyArgs:
            def __init__(self, video, mock, weights):
                self.video = video
                self.config = "configs/default_pipeline.yaml"
                self.calibration = "configs/calibration.yaml"
                self.weights = weights
                self.output_video = "outputs/annotated_traffic.mp4"
                self.output_csv = "outputs/track_summary.csv"
                self.output_minute_csv = "outputs/counts_per_minute.csv"
                self.output_chart = "outputs/counts_per_minute.png"
                self.device = "cpu"
                self.conf = 0.25
                self.iou = 0.45
                self.max_frames = None
                self.mock = mock
                self.show = False

        args = DummyArgs(self.video_source, self.mock, self.weights_path)
        cfg = load_config_file(args.config)
        if hasattr(args, "calibration") and args.calibration and os.path.exists(args.calibration):
            calib_cfg = load_config_file(args.calibration)
            if isinstance(calib_cfg, dict):
                if "homography" in calib_cfg:
                    cfg["homography"] = calib_cfg["homography"]
                if "counting_lines" in calib_cfg:
                    cfg["counting_lines"] = calib_cfg["counting_lines"]
        self.pipeline = TrafficAnalyticsPipeline(cfg, args)

        # Video Capture
        if args.video and os.path.exists(args.video):
            cap = cv2.VideoCapture(args.video)
            logger.info("Opened video file successfully: %s", args.video)
        elif not self.mock and os.path.exists("data/dhaka_daylight_traffic.mp4"):
            cap = cv2.VideoCapture("data/dhaka_daylight_traffic.mp4")
            logger.info("Falling back to real Dhaka street video: data/dhaka_daylight_traffic.mp4")
        elif not self.mock and os.path.exists("data/real_traffic.mp4"):
            cap = cv2.VideoCapture("data/real_traffic.mp4")
            logger.info("Falling back to real highway video: data/real_traffic.mp4")
        else:
            cap = None
            logger.info("Mock mode enabled; using synthetic simulation frames.")

        frame_idx = self.global_frame_counter
        fps_timer = time.time()
        frames_since_timer = 0
        curr_fps = 0.0
        target_frame_time = 1.0 / 30.0
        max_local_tid_this_loop = 0

        while self.running:
            if self.paused:
                time.sleep(0.05)
                continue

            frame_t0 = time.time()
            frame = None
            if cap and cap.isOpened():
                ret, f = cap.read()
                if ret:
                    frame = f
                else:
                    if self.vs13_playlist_mode and self.vs13_videos:
                        # Seamlessly advance to the NEXT VS13 video across all 50 videos!
                        self.current_vs13_idx = (self.current_vs13_idx + 1) % len(self.vs13_videos)
                        nxt = self.vs13_videos[self.current_vs13_idx]
                        self.video_source = nxt["path"]
                        self.current_gt_speed = nxt.get("speed")
                        cap.release()
                        cap = cv2.VideoCapture(self.video_source)
                        logger.info("Playlist mode auto-advance [%d/50]: %s (GT Speed: %s km/h)",
                                    self.current_vs13_idx + 1, nxt["filename"], nxt.get("speed_str"))
                        ret, f = cap.read()
                        if ret:
                            frame = f
                    else:
                        # Seamless single video loop: advance offset so track IDs never collide or restart from 1
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        ret, f = cap.read()
                        if ret:
                            frame = f
                    if max_local_tid_this_loop > 0:
                        self.track_id_offset += max_local_tid_this_loop + 10
                        max_local_tid_this_loop = 0
                        logger.info("Video looped. Updated track_id_offset to %d", self.track_id_offset)

            if frame is None:
                if not self.mock and os.path.exists("data/dhaka_daylight_traffic.mp4"):
                    cap = cv2.VideoCapture("data/dhaka_daylight_traffic.mp4")
                    ret, f = cap.read()
                    if ret:
                        frame = f
                if frame is None:
                    frame = self._create_synthetic_frame(frame_idx)

            frame_idx += 1
            self.global_frame_counter = frame_idx
            frames_since_timer += 1
            now = time.time()
            if now - fps_timer >= 1.0:
                curr_fps = frames_since_timer / (now - fps_timer)
                frames_since_timer = 0
                fps_timer = now

            fps = getattr(self.pipeline.speed_estimator, "fps", 30.0) or 30.0
            timestamp_sec = frame_idx / fps

            # 1. Detect
            detections = self.pipeline.detector.detect(frame)

            # 2. Track
            tracks = self.pipeline.tracker.update(detections, frame=frame)

            # 3. Analyze
            active_track_dicts = []
            speeds_this_frame = []
            class_counts: Dict[str, int] = {}

            for trk in tracks:
                if isinstance(trk, dict):
                    raw_tid = trk.get("track_id", 0)
                    bbox = trk.get("bbox", [0, 0, 0, 0])
                    cname = trk.get("class_name", "car")
                else:
                    raw_tid = getattr(trk, "track_id", getattr(trk, "id", 0))
                    bbox = trk.tlbr if hasattr(trk, "tlbr") else trk.bbox
                    cname = getattr(trk, "class_name", "car")

                max_local_tid_this_loop = max(max_local_tid_this_loop, raw_tid)
                # Apply track_id_offset for global persistent uniqueness: NEVER starts from 1 again!
                tid = raw_tid + self.track_id_offset

                class_counts[cname] = class_counts.get(cname, 0) + 1
                bc = ((bbox[0] + bbox[2]) / 2.0, bbox[3])

                speed_kmh = self.pipeline.speed_estimator.update_speed(tid, bc, frame_idx)
                if speed_kmh is not None:
                    speeds_this_frame.append(speed_kmh)

                prev_bc = self.pipeline.last_positions.get(tid, bc)
                crossed_line = self.pipeline.line_counter.update(
                    track_id=tid,
                    p_prev=prev_bc,
                    p_curr=bc,
                    class_name=cname,
                    frame_idx=frame_idx,
                    timestamp_sec=timestamp_sec,
                    speed_kmh=speed_kmh,
                )
                self.pipeline.last_positions[tid] = bc

                # Record crossing event and immediately auto-save to CSV
                if crossed_line:
                    actual_dir = "IN" if ("down" in str(crossed_line).lower() or "line_1" in str(crossed_line).lower()) else "OUT"
                    if actual_dir == "IN":
                        self.cumulative_in += 1
                    else:
                        self.cumulative_out += 1
                    self.cumulative_total += 1

                    ev = {
                        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "frame_idx": frame_idx,
                        "track_id": tid,
                        "class_name": cname,
                        "direction": actual_dir,
                        "speed_kmh": round(speed_kmh, 1) if speed_kmh else 0.0,
                        "line_id": str(crossed_line),
                    }
                    self.crossing_events.append(ev)
                    self._append_crossing_to_csv(ev)

                # Record track summary
                if tid not in self.pipeline.track_summary:
                    self.pipeline.track_summary[tid] = {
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
                tsum = self.pipeline.track_summary[tid]
                tsum["last_frame"] = frame_idx
                tsum["last_timestamp_sec"] = timestamp_sec

                if len(tsum["positions"]) > 0:
                    p1 = self.pipeline.speed_estimator.project_point(tsum["positions"][-1])
                    p2 = self.pipeline.speed_estimator.project_point(bc)
                    if p1 and p2:
                        tsum["total_dist_m"] = tsum.get("total_dist_m", 0.0) + math.hypot(p2[0] - p1[0], p2[1] - p1[1])

                tsum["positions"].append(bc)
                if len(tsum["positions"]) > 30:
                    tsum["positions"].pop(0)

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

            # 4. Render Frame
            avg_speed = float(np.mean(speeds_this_frame)) if speeds_this_frame else 0.0

            # Pass cumulative counts to visualizer so on-screen HUD also preserves history
            visualizer_counts = {
                "total": self.cumulative_total,
                "in": self.cumulative_in,
                "out": self.cumulative_out,
                "direction_counts": {"down": self.cumulative_in, "up": self.cumulative_out},
            }

            annotated = self.pipeline.visualizer.draw(
                frame=frame,
                tracks=active_track_dicts,
                counting_lines=self.pipeline.lines,
                counts=visualizer_counts,
                speed_stats={"avg_speed_kmh": avg_speed, "gt_speed_kmh": self.current_gt_speed},
                calibration_roi=self.pipeline.config.get("homography", {}).get("image_points", None),
                frame_idx=frame_idx,
                fps=curr_fps,
            )

            # Update stats
            with self.lock:
                self.stats = {
                    "fps": round(curr_fps, 1),
                    "frame_idx": frame_idx,
                    "total_counted": self.cumulative_total,
                    "in_count": self.cumulative_in,
                    "out_count": self.cumulative_out,
                    "active_tracks": len(active_track_dicts),
                    "avg_speed_kmh": round(avg_speed, 1),
                    "classes": class_counts,
                    "current_video": os.path.basename(self.video_source) if self.video_source else "Real Dhaka Traffic",
                    "vs13_gt_speed": self.current_gt_speed,
                    "vs13_playlist_mode": self.vs13_playlist_mode,
                    "vs13_current_idx": self.current_vs13_idx,
                    "vs13_total_videos": len(self.vs13_videos),
                }
                _, jpeg = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 75])
                self.current_frame_bytes = jpeg.tobytes()

            # Continuous auto-save of CSV files and volume chart every 120 frames (~4 sec)
            if frame_idx % 120 == 0:
                threading.Thread(target=self._auto_save_all_csvs, args=(True,), daemon=True).start()

            # Maintain stable target 30 FPS
            compute_elapsed = time.time() - frame_t0
            sleep_needed = max(0.001, target_frame_time - compute_elapsed)
            time.sleep(sleep_needed)

        if cap:
            cap.release()

streamer = PipelineStreamer()


# -------------------------------------------------------------------------
# Web Routes
# -------------------------------------------------------------------------
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Dhaka Traffic Analytics & Vehicle Counting Live Dashboard</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css">
    <style>
        body { background-color: #0d1117; color: #c9d1d9; font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; }
        .card { background-color: #161b22; border: 1px solid #30363d; border-radius: 8px; }
        .stat-card { border-left: 4px solid #58a6ff; }
        .stat-card-green { border-left: 4px solid #2ea043; }
        .stat-card-purple { border-left: 4px solid #bc8cff; }
        .stat-card-orange { border-left: 4px solid #f0883e; }
        .video-container { border-radius: 8px; overflow: hidden; box-shadow: 0 4px 20px rgba(0,0,0,0.5); }
        .badge-cng { background-color: #238636; }
        .badge-rickshaw { background-color: #d29922; }
        .badge-car { background-color: #1f6feb; }
        .badge-bus { background-color: #da3633; }
        .table-dark-custom { background-color: #161b22; color: #c9d1d9; font-size: 0.9rem; }
        .table-dark-custom th { border-bottom: 2px solid #30363d; color: #8b949e; }
        .table-dark-custom td { border-bottom: 1px solid #21262d; }
    </style>
</head>
<body class="p-3">
<div class="container-fluid">
    <!-- Header -->
    <div class="d-flex justify-content-between align-items-center mb-3 pb-2 border-bottom border-secondary">
        <div>
            <h3 class="fw-bold text-white mb-0"><i class="fa-solid fa-traffic-light text-warning me-2"></i> Dhaka Mixed-Traffic Analytics Dashboard</h3>
            <small class="text-secondary">Vehicle Detection, Multi-Object Tracking, Counting & Speed Estimation (Project 2)</small>
        </div>
        <div class="d-flex gap-2">
            <a href="/gallery" class="btn btn-outline-info btn-sm fw-bold"><i class="fa-solid fa-photo-film me-1"></i> Watch All 50 Videos (Gallery)</a>
            <span class="badge bg-primary d-flex align-items-center px-3" title="All CSV files auto-saved directly to outputs/"><i class="fa-solid fa-floppy-disk me-1"></i> Auto-Save: Active (outputs/*.csv)</span>
            <button id="btn-pause" class="btn btn-outline-warning btn-sm" onclick="togglePause()"><i class="fa-solid fa-pause"></i> Pause</button>
            <button id="btn-restart" class="btn btn-outline-info btn-sm" onclick="restartStream()"><i class="fa-solid fa-rotate-right"></i> Reset</button>
            <span class="badge bg-success d-flex align-items-center px-3"><i class="fa-solid fa-circle-dot me-1"></i> LIVE</span>
        </div>
    </div>

    <!-- Stat KPI Cards -->
    <div class="row g-3 mb-3">
        <div class="col-md-2 col-6">
            <div class="card p-3 stat-card">
                <div class="text-secondary small fw-bold">TOTAL COUNTED</div>
                <div class="h2 fw-bold text-white mb-0" id="val-total-count">0</div>
                <small class="text-muted"><span id="val-in-count">0</span> IN / <span id="val-out-count">0</span> OUT</small>
            </div>
        </div>
        <div class="col-md-2 col-6">
            <div class="card p-3 stat-card-green">
                <div class="text-secondary small fw-bold">ACTIVE VEHICLES</div>
                <div class="h2 fw-bold text-success mb-0" id="val-active-tracks">0</div>
                <small class="text-muted">In current frame</small>
            </div>
        </div>
        <div class="col-md-2 col-6">
            <div class="card p-3 stat-card-purple">
                <div class="text-secondary small fw-bold">AVG ROAD SPEED</div>
                <div class="h2 fw-bold text-info mb-0" id="val-avg-speed">0.0 <span class="h6">km/h</span></div>
                <small class="text-muted">Kalman-smoothed</small>
            </div>
        </div>
        <div class="col-md-2 col-6">
            <div class="card p-3 stat-card-orange">
                <div class="text-secondary small fw-bold">PIPELINE SPEED</div>
                <div class="h2 fw-bold text-warning mb-0" id="val-fps">0.0 <span class="h6">FPS</span></div>
                <small class="text-muted">Target: &ge; 15 FPS</small>
            </div>
        </div>
        <div class="col-md-4 col-12">
            <div class="card p-3">
                <div class="text-secondary small fw-bold mb-1">REAL-TIME CLASS BREAKDOWN</div>
                <div id="class-badges" class="d-flex flex-wrap gap-1">
                    <span class="badge bg-secondary">Waiting for tracks...</span>
                </div>
            </div>
        </div>
    </div>

    <!-- Main Content Area -->
    <div class="row g-3">
        <!-- Live Video Feed -->
        <div class="col-lg-8">
            <div class="card p-2 video-container">
                <div class="d-flex justify-content-between px-2 py-1 align-items-center flex-wrap gap-1">
                    <span class="small fw-bold text-white"><i class="fa-solid fa-video me-1"></i> Live Annotated Pipeline Stream</span>
                    <span class="badge bg-primary" id="video-name-badge"><i class="fa-solid fa-film me-1"></i> Real Dhaka Traffic</span>
                    <span class="badge bg-dark border border-secondary" id="frame-counter">Frame #0</span>
                </div>
                <img src="/video_feed" class="img-fluid w-100 rounded" alt="Traffic Video Stream">
            </div>
            
            <!-- Per-minute Chart -->
            <div class="card p-3 mt-3">
                <div class="d-flex justify-content-between align-items-center mb-2">
                    <span class="fw-bold text-white"><i class="fa-solid fa-chart-column me-2"></i> Per-Minute Directional Volume Chart</span>
                    <div class="d-flex gap-2">
                        <button id="btn-refresh-chart" class="btn btn-sm btn-outline-info" onclick="forceRefreshChart()">
                            <i class="fa-solid fa-arrows-rotate me-1"></i> Refresh
                        </button>
                        <a href="/outputs/counts_per_minute.png" target="_blank" class="btn btn-sm btn-outline-secondary">Open Full Image</a>
                    </div>
                </div>
                <img id="minute-chart" src="/outputs/counts_per_minute.png" class="img-fluid rounded" alt="Counts per Minute" onerror="this.style.display='none';">
            </div>
        </div>

        <!-- Right Side: Track Table & Viva Controls -->
        <div class="col-lg-4">
            <!-- Configuration / Viva Controls -->
            <div class="card p-3 mb-3">
                <h6 class="fw-bold text-white mb-2"><i class="fa-solid fa-sliders me-2"></i> Stream Mode Selector</h6>
                
                <!-- Quick 1-Click Switch Tabs -->
                <div class="d-grid gap-1 mb-3">
                    <button type="button" class="btn btn-success btn-sm text-start fw-bold" id="btn-mode-dhaka" onclick="switchMode('dhaka')">
                        <i class="fa-solid fa-video me-2"></i> 1. Real Dhaka Street Traffic (Daylight Video)
                    </button>
                    <button type="button" class="btn btn-outline-info btn-sm text-start fw-bold" id="btn-mode-vs13" onclick="switchMode('vs13')">
                        <i class="fa-solid fa-gauge-high me-2"></i> 2. Official VS13 Benchmark (50 Videos)
                    </button>
                    <button type="button" class="btn btn-outline-primary btn-sm text-start fw-bold" id="btn-mode-highway" onclick="switchMode('highway')">
                        <i class="fa-solid fa-road me-2"></i> 3. Real Highway CCTV Video (data/real_traffic.mp4)
                    </button>
                    <button type="button" class="btn btn-outline-secondary btn-sm text-start fw-bold" id="btn-mode-daylight" onclick="switchMode('daylight')">
                        <i class="fa-solid fa-sun me-2"></i> 4. Daylight Multi-Vehicle (data/daylight_traffic.mp4)
                    </button>
                </div>

                <div class="border-top border-secondary pt-2">
                    <div class="mb-2">
                        <label class="form-label small text-secondary mb-1">Preset Selection</label>
                        <select id="select-preset" class="form-select form-select-sm bg-dark text-white border-secondary" onchange="onPresetChange()">
                            <option value="dhaka" selected>1. Real Dhaka Street Traffic (data/dhaka_daylight_traffic.mp4)</option>
                            <option value="vs13">2. Official VS13 Benchmark (50 Videos)</option>
                            <option value="highway">3. Real Highway CCTV Video (data/real_traffic.mp4)</option>
                            <option value="daylight">4. Daylight Multi-Vehicle (data/daylight_traffic.mp4)</option>
                            <option value="custom">5. Custom Video File (.mp4)</option>
                        </select>
                    </div>
                    <div id="vs13-select-container" class="mb-3 p-2 border border-info rounded bg-dark" style="display: none;">
                        <div class="d-flex justify-content-between align-items-center mb-1">
                            <label class="form-label small text-info fw-bold mb-0">
                                <i class="fa-solid fa-list-check me-1"></i> Official VS13 Dataset (50 Videos):
                            </label>
                            <a href="http://slobodan.ucg.ac.me/science/vs13/" target="_blank" class="small text-decoration-none text-info opacity-75" title="Dataset Paper & Official Source">
                                <i class="fa-solid fa-arrow-up-right-from-square"></i> Slobodan VS13
                            </a>
                        </div>
                        <select id="select-vs13" class="form-select form-select-sm bg-dark text-info border-info mb-2" onchange="onVS13Select()"></select>
                        
                        <div class="d-flex gap-1 mb-2">
                            <button type="button" class="btn btn-outline-info btn-sm flex-fill fw-bold" onclick="prevVS13()" title="Play Previous VS13 Video">
                                <i class="fa-solid fa-backward-step"></i> Prev
                            </button>
                            <button type="button" class="btn btn-outline-info btn-sm flex-fill fw-bold" onclick="nextVS13()" title="Play Next VS13 Video">
                                Next <i class="fa-solid fa-forward-step"></i>
                            </button>
                        </div>

                        <div class="form-check form-switch mb-2">
                            <input class="form-check-input" type="checkbox" id="switch-vs13-playlist" onchange="toggleVS13Playlist(this.checked)">
                            <label class="form-check-label small text-light fw-bold" for="switch-vs13-playlist">
                                <i class="fa-solid fa-repeat text-info me-1"></i> Auto-Play All 50 Videos (Continuous)
                            </label>
                        </div>

                        <button type="button" class="btn btn-outline-light btn-sm w-100" data-bs-toggle="collapse" data-bs-target="#collapse-vs13-list" aria-expanded="false">
                            <i class="fa-solid fa-table-list me-1"></i> Browse All 50 Videos & Ground Truths
                        </button>
                        
                        <div class="collapse mt-2" id="collapse-vs13-list">
                            <div class="table-responsive border border-secondary rounded" style="max-height: 280px; overflow-y: auto;">
                                <table class="table table-sm table-dark table-hover mb-0" style="font-size: 0.8rem;">
                                    <thead>
                                        <tr class="text-secondary">
                                            <th>#</th>
                                            <th>File</th>
                                            <th>Model</th>
                                            <th>Ground Truth</th>
                                            <th>Play</th>
                                        </tr>
                                    </thead>
                                    <tbody id="vs13-table-body">
                                        <tr><td colspan="5" class="text-center text-muted">Loading VS13 benchmark list...</td></tr>
                                    </tbody>
                                </table>
                            </div>
                        </div>
                    </div>
                    <div class="mb-2">
                        <label class="form-label small text-secondary mb-1">Detector Mode</label>
                        <select id="select-mode" class="form-select form-select-sm bg-dark text-white border-secondary">
                            <option value="real" selected>Real YOLO Detection (yolov8n.pt)</option>
                            <option value="mock">Synthetic Mixed Traffic (Mock Demo)</option>
                        </select>
                    </div>
                    <div class="mb-2">
                        <label class="form-label small text-secondary mb-1">Video Source</label>
                        <input type="text" id="input-video-path" class="form-control form-control-sm bg-dark text-white border-secondary" value="data/dhaka_daylight_traffic.mp4" placeholder="Path to .mp4">
                    </div>
                    <button id="btn-apply" class="btn btn-primary btn-sm w-100 mt-2" onclick="applySettings()"><i class="fa-solid fa-play me-1"></i> Apply & Restart Stream</button>
                    <button id="btn-clear" class="btn btn-outline-danger btn-sm w-100 mt-2" onclick="clearHistory()"><i class="fa-solid fa-trash me-1"></i> Clear History & Start from 0</button>
                </div>
            </div>

            <!-- Track Table Summary -->
            <div class="card p-3">
                <div class="d-flex justify-content-between align-items-center mb-2 flex-wrap gap-1">
                    <h6 class="fw-bold text-white mb-0"><i class="fa-solid fa-list-check me-2"></i> Crossings Log (Auto-Saved)</h6>
                    <div class="d-flex gap-1">
                        <a href="/outputs/crossings_log.csv" class="btn btn-outline-info btn-sm" download title="Download Real-Time Crossings Log"><i class="fa-solid fa-download"></i> Crossings</a>
                        <a href="/outputs/track_summary.csv" class="btn btn-outline-success btn-sm" download title="Download Full Vehicle Track Summary"><i class="fa-solid fa-download"></i> Tracks</a>
                        <a href="/outputs/counts_per_minute.csv" class="btn btn-outline-warning btn-sm" download title="Download Minute Analytics"><i class="fa-solid fa-download"></i> Minute</a>
                    </div>
                </div>
                <div class="table-responsive" style="max-height: 480px; overflow-y: auto;">
                    <table class="table table-dark-custom table-hover">
                        <thead>
                            <tr>
                                <th>Time</th>
                                <th>ID</th>
                                <th>Class</th>
                                <th>Direction</th>
                                <th>Speed</th>
                            </tr>
                        </thead>
                        <tbody id="track-table-body">
                            <tr><td colspan="5" class="text-center text-muted">Tracking vehicles...</td></tr>
                        </tbody>
                    </table>
                </div>
            </div>
        </div>
    </div>
</div>

<script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/js/bootstrap.bundle.min.js"></script>
<script>
    // Poll stats every 500ms
    setInterval(async () => {
        try {
            const res = await fetch('/api/stats');
            const data = await res.json();
            
            document.getElementById('val-total-count').textContent = data.total_counted;
            document.getElementById('val-in-count').textContent = data.in_count;
            document.getElementById('val-out-count').textContent = data.out_count;
            document.getElementById('val-active-tracks').textContent = data.active_tracks;
            document.getElementById('val-avg-speed').innerHTML = data.avg_speed_kmh + ' <span class="h6">km/h</span>';
            document.getElementById('val-fps').innerHTML = data.fps + ' <span class="h6">FPS</span>';
            document.getElementById('frame-counter').textContent = 'Frame #' + data.frame_idx;

            // Update Video Stream Title Badge
            const vBadge = document.getElementById('video-name-badge');
            if (vBadge) {
                if (data.vs13_gt_speed !== null && data.vs13_gt_speed !== undefined) {
                    vBadge.className = 'badge bg-info text-dark fw-bold';
                    const idxStr = (data.vs13_current_idx + 1) + '/' + (data.vs13_total_videos || 50);
                    vBadge.innerHTML = `<i class="fa-solid fa-gauge-high me-1"></i> VS13 [${idxStr}]: ${data.current_video} (GT: ${data.vs13_gt_speed} km/h)` + (data.vs13_playlist_mode ? ' <span class="badge bg-dark text-white ms-1">Auto-Play ON</span>' : '');
                } else {
                    vBadge.className = 'badge bg-primary';
                    vBadge.innerHTML = `<i class="fa-solid fa-film me-1"></i> ${data.current_video || 'Real Dhaka Traffic'}`;
                }
            }
            const switchEl = document.getElementById('switch-vs13-playlist');
            if (switchEl && switchEl.checked !== Boolean(data.vs13_playlist_mode)) {
                switchEl.checked = Boolean(data.vs13_playlist_mode);
            }

            // Render class badges
            const badgesDiv = document.getElementById('class-badges');
            if (Object.keys(data.classes).length > 0) {
                let html = '';
                for (const [cls, cnt] of Object.entries(data.classes)) {
                    html += `<span class="badge bg-secondary p-2">${cls}: <strong class="text-warning">${cnt}</strong></span> `;
                }
                badgesDiv.innerHTML = html;
            }
        } catch (e) {
            console.error('Error fetching stats:', e);
        }
    }, 500);

    // Reload per-minute directional chart every 10 seconds
    function refreshVolumeChart() {
        const img = document.getElementById('minute-chart');
        if (img) {
            img.style.display = 'block';
            img.src = '/outputs/counts_per_minute.png?t=' + Date.now();
        }
    }
    async function forceRefreshChart() {
        const btn = document.getElementById('btn-refresh-chart');
        if (btn) {
            btn.disabled = true;
            btn.innerHTML = '<i class="fa-solid fa-arrows-rotate fa-spin me-1"></i> Refreshing...';
        }
        try {
            await fetch('/api/refresh_chart', { method: 'POST' });
        } catch (e) {
            console.error('Error refreshing chart:', e);
        }
        refreshVolumeChart();
        if (btn) {
            btn.disabled = false;
            btn.innerHTML = '<i class="fa-solid fa-arrows-rotate me-1"></i> Refresh';
        }
    }
    refreshVolumeChart();
    setInterval(refreshVolumeChart, 10000);

    // Poll track table every 2 seconds
    setInterval(async () => {
        try {
            const res = await fetch('/api/tracks');
            const tracks = await res.json();
            const tbody = document.getElementById('track-table-body');
            if (tracks.length > 0) {
                let html = '';
                tracks.slice(-20).reverse().forEach(t => {
                    const dirBadge = String(t.direction).toUpperCase() === 'IN' 
                        ? '<span class="badge bg-success">IN</span>' 
                        : '<span class="badge bg-primary">OUT</span>';
                    const timeStr = t.timestamp && t.timestamp !== '-' ? (t.timestamp.split(' ')[1] || t.timestamp) : '-';
                    const spdStr = t.mean_speed && t.mean_speed !== '-' ? (t.mean_speed.includes('km/h') ? t.mean_speed : t.mean_speed + ' km/h') : '-';
                    html += `<tr>
                        <td><small class="text-secondary">${timeStr}</small></td>
                        <td>#${t.track_id}</td>
                        <td class="fw-bold">${t.class}</td>
                        <td>${dirBadge}</td>
                        <td>${spdStr}</td>
                    </tr>`;
                });
                tbody.innerHTML = html;
            }
        } catch (e) {
            console.error('Error fetching tracks:', e);
        }
    }, 2000);

    async function togglePause() {
        const res = await fetch('/api/pause', { method: 'POST' });
        const data = await res.json();
        document.getElementById('btn-pause').innerHTML = data.paused 
            ? '<i class="fa-solid fa-play"></i> Resume' 
            : '<i class="fa-solid fa-pause"></i> Pause';
    }

    async function restartStream() {
        await fetch('/api/restart', { method: 'POST' });
    }

    async function clearHistory() {
        if (confirm("Are you sure you want to clear all CSV records and reset counting back to 0?")) {
            await fetch('/api/clear_history', { method: 'POST' });
            alert("History cleared and CSV files reset.");
            location.reload();
        }
    }

    let vs13List = [];
    async function loadVS13List() {
        try {
            const res = await fetch('/api/vs13_videos');
            vs13List = await res.json();
            const sel = document.getElementById('select-vs13');
            sel.innerHTML = '';
            let tableHtml = '';
            vs13List.forEach(v => {
                const opt = document.createElement('option');
                opt.value = v.path;
                opt.textContent = v.label;
                sel.appendChild(opt);

                tableHtml += `<tr>
                    <td class="text-secondary small">#${v.index}</td>
                    <td class="fw-bold text-white">${v.filename}</td>
                    <td><span class="badge bg-secondary">${v.model}</span></td>
                    <td class="text-warning fw-bold">${v.speed_str} km/h</td>
                    <td><button type="button" class="btn btn-sm btn-outline-success py-0 px-2 fw-bold" onclick="playVS13ByPath('${v.path}')" title="Play Video"><i class="fa-solid fa-play"></i></button></td>
                </tr>`;
            });
            const tbody = document.getElementById('vs13-table-body');
            if (tbody) tbody.innerHTML = tableHtml;

            if (vs13List.length > 0 && document.getElementById('select-preset').value === 'vs13') {
                document.getElementById('input-video-path').value = vs13List[0].path;
            }
        } catch (e) {
            console.error('Error loading VS13 video list:', e);
        }
    }
    loadVS13List();

    function onVS13Select() {
        const sel = document.getElementById('select-vs13');
        document.getElementById('input-video-path').value = sel.value;
        playVS13ByPath(sel.value);
    }

    async function playVS13ByPath(path) {
        try {
            const res = await fetch('/api/vs13/play', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ video_path: path })
            });
            const data = await res.json();
            if (data.video) {
                document.getElementById('input-video-path').value = data.video.path;
                const sel = document.getElementById('select-vs13');
                if (sel) sel.value = data.video.path;
            }
        } catch(e) {
            console.error('Error playing VS13 video:', e);
        }
    }

    async function nextVS13() {
        try {
            const res = await fetch('/api/vs13/next', { method: 'POST' });
            const data = await res.json();
            if (data.video) {
                document.getElementById('input-video-path').value = data.video.path;
                const sel = document.getElementById('select-vs13');
                if (sel) sel.value = data.video.path;
            }
        } catch(e) {
            console.error('Error advancing VS13 video:', e);
        }
    }

    async function prevVS13() {
        try {
            const res = await fetch('/api/vs13/prev', { method: 'POST' });
            const data = await res.json();
            if (data.video) {
                document.getElementById('input-video-path').value = data.video.path;
                const sel = document.getElementById('select-vs13');
                if (sel) sel.value = data.video.path;
            }
        } catch(e) {
            console.error('Error previous VS13 video:', e);
        }
    }

    async function toggleVS13Playlist(checked) {
        try {
            await fetch('/api/vs13/playlist_toggle', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ enabled: checked })
            });
        } catch(e) {
            console.error('Error toggling playlist mode:', e);
        }
    }

    function switchMode(target) {
        const btnDhaka = document.getElementById('btn-mode-dhaka');
        const btnVs13 = document.getElementById('btn-mode-vs13');
        const btnHighway = document.getElementById('btn-mode-highway');
        const btnDaylight = document.getElementById('btn-mode-daylight');

        btnDhaka.className = 'btn btn-outline-success btn-sm text-start fw-bold';
        btnVs13.className = 'btn btn-outline-info btn-sm text-start fw-bold';
        btnHighway.className = 'btn btn-outline-primary btn-sm text-start fw-bold';
        btnDaylight.className = 'btn btn-outline-secondary btn-sm text-start fw-bold';

        const selectPreset = document.getElementById('select-preset');
        if (target === 'dhaka') {
            btnDhaka.className = 'btn btn-success btn-sm text-start fw-bold';
            selectPreset.value = 'dhaka';
        } else if (target === 'vs13') {
            btnVs13.className = 'btn btn-info btn-sm text-start fw-bold';
            selectPreset.value = 'vs13';
        } else if (target === 'highway') {
            btnHighway.className = 'btn btn-primary btn-sm text-start fw-bold';
            selectPreset.value = 'highway';
        } else if (target === 'daylight') {
            btnDaylight.className = 'btn btn-secondary btn-sm text-start fw-bold';
            selectPreset.value = 'daylight';
        }
        onPresetChange();
        applySettings();
    }

    function onPresetChange() {
        const val = document.getElementById('select-preset').value;
        const modeSelect = document.getElementById('select-mode');
        const videoInput = document.getElementById('input-video-path');
        const vs13Container = document.getElementById('vs13-select-container');

        if (val === 'dhaka') {
            vs13Container.style.display = 'none';
            modeSelect.value = 'real';
            videoInput.value = 'data/dhaka_daylight_traffic.mp4';
        } else if (val === 'vs13') {
            vs13Container.style.display = 'block';
            modeSelect.value = 'real';
            const sel = document.getElementById('select-vs13');
            videoInput.value = sel && sel.value ? sel.value : (vs13List.length > 0 ? vs13List[0].path : 'data/VS13/Mazda3_30.MP4');
        } else if (val === 'highway') {
            vs13Container.style.display = 'none';
            modeSelect.value = 'real';
            videoInput.value = 'data/real_traffic.mp4';
        } else if (val === 'daylight') {
            vs13Container.style.display = 'none';
            modeSelect.value = 'real';
            videoInput.value = 'data/daylight_traffic.mp4';
        } else {
            vs13Container.style.display = 'none';
        }
    }

    async function applySettings() {
        const btn = document.getElementById('btn-apply');
        const origText = btn.innerHTML;
        btn.innerHTML = '<i class="fa-solid fa-spinner fa-spin me-1"></i> Starting Stream...';
        btn.disabled = true;

        const mode = document.getElementById('select-mode').value;
        const video = document.getElementById('input-video-path').value.trim();
        try {
            await fetch('/api/reconfigure', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    mock: mode === 'mock',
                    video: video || null,
                    weights: mode === 'real' ? 'yolov8n.pt' : null
                })
            });
            setTimeout(() => {
                btn.innerHTML = '<i class="fa-solid fa-check text-success me-1"></i> Stream Active!';
                setTimeout(() => { btn.innerHTML = origText; btn.disabled = false; }, 1200);
            }, 600);
        } catch (e) {
            btn.innerHTML = '<i class="fa-solid fa-triangle-exclamation text-danger me-1"></i> Error';
            setTimeout(() => { btn.innerHTML = origText; btn.disabled = false; }, 1800);
        }
    }
</script>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE)


@app.route("/video_feed")
def video_feed():
    def generate():
        last_sent = None
        while True:
            frame_bytes = None
            with streamer.lock:
                frame_bytes = streamer.current_frame_bytes
            if frame_bytes and frame_bytes is not last_sent:
                last_sent = frame_bytes
                yield (b"--frame\r\n"
                       b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n")
            time.sleep(0.015)

    return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/stats")
def api_stats():
    with streamer.lock:
        return jsonify(streamer.stats)


@app.route("/api/tracks")
def api_tracks():
    tracks = []
    # 1. First take recent crossing events from persistent log
    if streamer.crossing_events:
        for ev in streamer.crossing_events[-30:]:
            sp = ev.get("speed_kmh", 0)
            spd_str = f"{float(sp):.1f}" if float(sp) > 0 else "-"
            tracks.append({
                "track_id": ev.get("track_id", ""),
                "class": ev.get("class_name", ev.get("vehicle_class", "car")),
                "direction": ev.get("direction", "IN"),
                "mean_speed": spd_str,
                "timestamp": ev.get("timestamp", "-"),
            })
        return jsonify(tracks)

    # 2. In-memory pipeline track summary
    if hasattr(streamer, "pipeline") and hasattr(streamer.pipeline, "track_summary") and streamer.pipeline.track_summary:
        items = list(streamer.pipeline.track_summary.values())[-25:]
        for info in items:
            spds = info.get("speeds", [])
            avg_spd = float(np.mean(spds)) if spds else 0.0
            spd_str = f"{avg_spd:.1f}" if avg_spd > 0 else "-"
            cl = ";".join(info.get("crossed_lines", [])).lower()
            is_in = "in" in cl or "down" in cl or "line_1" in cl
            tracks.append({
                "track_id": info.get("track_id", ""),
                "class": info.get("vehicle_class", ""),
                "direction": "IN" if is_in else "OUT",
                "mean_speed": spd_str,
                "timestamp": "-",
            })
        return jsonify(tracks)

    # 3. Fallback to saved tracks from disk
    if streamer.saved_tracks:
        for tid in sorted(streamer.saved_tracks.keys())[-25:]:
            row = streamer.saved_tracks[tid]
            spd_val = row.get("avg_speed_kmh", "-")
            cl = str(row.get("crossed_lines", "")).lower()
            is_in = "in" in cl or "down" in cl or "line_1" in cl
            tracks.append({
                "track_id": tid,
                "class": row.get("vehicle_class", "car"),
                "direction": "IN" if is_in else "OUT",
                "mean_speed": spd_val,
                "timestamp": "-",
            })
        return jsonify(tracks)

    return jsonify([])


@app.route("/api/refresh_chart", methods=["POST"])
def api_refresh_chart():
    streamer._auto_save_all_csvs(render_chart=True)
    return jsonify({"status": "refreshed"})


@app.route("/api/clear_history", methods=["POST"])
def api_clear_history():
    streamer.clear_history()
    return jsonify({"status": "cleared"})


@app.route("/api/vs13_videos")
def api_vs13_videos():
    streamer._load_vs13_videos()
    return jsonify(streamer.vs13_videos)


@app.route("/api/vs13/play", methods=["POST"])
def api_vs13_play():
    data = request.get_json() or {}
    idx_or_path = data.get("index", data.get("path", data.get("video_path")))
    res = streamer.play_vs13_video(idx_or_path)
    if res:
        return jsonify({"status": "playing", "video": res})
    return jsonify({"status": "error", "message": "Video not found"}), 404


@app.route("/api/vs13/next", methods=["POST"])
def api_vs13_next():
    res = streamer.next_vs13_video()
    return jsonify({"status": "next", "video": res})


@app.route("/api/vs13/prev", methods=["POST"])
def api_vs13_prev():
    res = streamer.prev_vs13_video()
    return jsonify({"status": "prev", "video": res})


@app.route("/api/vs13/playlist_toggle", methods=["POST"])
def api_vs13_playlist_toggle():
    data = request.get_json() or {}
    enabled = data.get("enabled", not streamer.vs13_playlist_mode)
    streamer.set_vs13_playlist_mode(enabled)
    return jsonify({"status": "ok", "playlist_mode": streamer.vs13_playlist_mode})


@app.route("/api/pause", methods=["POST"])
def api_pause():
    streamer.pause()
    return jsonify({"paused": streamer.paused})


@app.route("/api/restart", methods=["POST"])
def api_restart():
    streamer.start(streamer.video_source, streamer.mock, streamer.weights_path)
    return jsonify({"status": "restarted"})


@app.route("/api/reconfigure", methods=["POST"])
def api_reconfigure():
    data = request.get_json() or {}
    video = data.get("video")
    mock = data.get("mock", True)
    weights = data.get("weights")
    if not mock and not weights:
        weights = "yolov8n.pt"
    logger.info("Reconfigured stream: video=%s, mock=%s, weights=%s", video, mock, weights)
    streamer.start(video_path=video, mock=mock, weights=weights)
    return jsonify({"status": "reconfigured", "mock": mock, "video": video})


@app.route("/outputs/<path:filename>")
def serve_outputs(filename):
    return send_from_directory("outputs", filename)


@app.route("/data/<path:filename>")
def serve_data(filename):
    return send_from_directory("data", filename)


@app.route("/gallery")
def page_gallery():
    return render_template_string(GALLERY_TEMPLATE)


GALLERY_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>VS13 Benchmark Video Gallery & Explorer</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css">
    <style>
        body { background-color: #0d1117; color: #c9d1d9; font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; }
        .card { background-color: #161b22; border: 1px solid #30363d; border-radius: 8px; }
        .badge-mazda { background-color: #1f6feb; }
        .badge-peugeot { background-color: #2ea043; }
        .video-card { cursor: pointer; transition: transform 0.15s ease, border-color 0.15s ease; }
        .video-card:hover { transform: translateY(-3px); border-color: #58a6ff; }
        .video-card.active { border-color: #f0883e !important; box-shadow: 0 0 10px rgba(240, 136, 62, 0.4); }
    </style>
</head>
<body class="p-3">
<div class="container-fluid">
    <!-- Navbar -->
    <div class="d-flex justify-content-between align-items-center mb-3 pb-2 border-bottom border-secondary flex-wrap gap-2">
        <div class="d-flex align-items-center gap-3">
            <a href="/" class="btn btn-outline-light btn-sm fw-bold"><i class="fa-solid fa-arrow-left me-1"></i> Back to Live Dashboard</a>
            <div>
                <h4 class="fw-bold text-white mb-0"><i class="fa-solid fa-photo-film text-info me-2"></i> Official VS13 Dataset Video Gallery</h4>
                <small class="text-secondary">On-Road Audio-Video Recordings for Speed Estimation Benchmark (<a href="http://slobodan.ucg.ac.me/science/vs13/" target="_blank" class="text-info">http://slobodan.ucg.ac.me/science/vs13/</a>)</small>
            </div>
        </div>
        <div class="d-flex gap-2 align-items-center">
            <span class="badge bg-success px-3 py-2"><i class="fa-solid fa-check-circle me-1"></i> 50 Videos In Project</span>
            <span class="badge bg-secondary px-3 py-2">Total Dataset: 13 Vehicles (~400 Videos)</span>
        </div>
    </div>

    <!-- Active Video Player Section -->
    <div class="card p-3 mb-4 shadow">
        <div class="row g-3 align-items-center">
            <div class="col-lg-8">
                <div class="ratio ratio-16x9 rounded overflow-hidden bg-black border border-secondary shadow-sm">
                    <video id="main-video-player" controls autoplay loop playsinline>
                        <source id="video-source" src="/data/VS13/Mazda3_30.MP4" type="video/mp4">
                        Your browser does not support HTML5 video.
                    </video>
                </div>
            </div>
            <div class="col-lg-4">
                <div class="p-3 bg-dark rounded border border-secondary h-100 d-flex flex-column justify-content-between">
                    <div>
                        <span class="badge bg-info text-dark fw-bold mb-2" id="player-idx-badge">Video 1 of 50</span>
                        <h5 class="fw-bold text-white mb-2" id="player-title">Mazda3_30.MP4</h5>
                        
                        <div class="mb-3">
                            <span class="badge bg-primary me-1" id="player-model-badge">Mazda 3</span>
                            <span class="badge bg-warning text-dark fw-bold" id="player-speed-badge">Speed: 30.0 km/h</span>
                        </div>

                        <p class="small text-secondary mb-3">
                            Official Full HD 30 FPS clip from the VS13 dataset. The ground truth speed was maintained with vehicle cruise control and verified with onboard GPS/OBD telemetry.
                        </p>
                    </div>

                    <div class="d-grid gap-2">
                        <button class="btn btn-success fw-bold" onclick="streamCurrentVideoInPipeline()">
                            <i class="fa-solid fa-play me-2"></i> Launch in AI Pipeline (YOLO & Tracking)
                        </button>
                        <div class="d-flex gap-2">
                            <button class="btn btn-outline-info flex-fill" onclick="playPrevious()">
                                <i class="fa-solid fa-backward-step me-1"></i> Prev
                            </button>
                            <button class="btn btn-outline-info flex-fill" onclick="playNext()">
                                Next <i class="fa-solid fa-forward-step ms-1"></i>
                            </button>
                        </div>
                        <a id="download-link" href="/data/VS13/Mazda3_30.MP4" download class="btn btn-outline-secondary btn-sm">
                            <i class="fa-solid fa-download me-1"></i> Download MP4 File
                        </a>
                    </div>
                </div>
            </div>
        </div>
    </div>

    <!-- Filter & Search Controls -->
    <div class="card p-3 mb-3">
        <div class="row g-2 align-items-center">
            <div class="col-md-5">
                <div class="btn-group w-100" role="group">
                    <button type="button" class="btn btn-sm btn-outline-info active" id="btn-filter-all" onclick="filterModel('all')">All (50)</button>
                    <button type="button" class="btn btn-sm btn-outline-info" id="btn-filter-mazda" onclick="filterModel('Mazda 3')">Mazda 3 (21)</button>
                    <button type="button" class="btn btn-sm btn-outline-info" id="btn-filter-peugeot" onclick="filterModel('Peugeot 208')">Peugeot 208 (29)</button>
                </div>
            </div>
            <div class="col-md-4">
                <select class="form-select form-select-sm bg-dark text-white border-secondary" id="select-speed-range" onchange="applyFilters()">
                    <option value="all">All Speeds (30 to 105 km/h)</option>
                    <option value="low">Low Speed (30 - 50 km/h)</option>
                    <option value="medium">Medium Speed (51 - 75 km/h)</option>
                    <option value="high">High Speed (76 - 105 km/h)</option>
                </select>
            </div>
            <div class="col-md-3">
                <input type="text" class="form-control form-control-sm bg-dark text-white border-secondary" id="search-input" placeholder="Search by name or speed..." oninput="applyFilters()">
            </div>
        </div>
    </div>

    <!-- Video Grid -->
    <div class="row g-3 mb-4" id="video-grid">
        <!-- Rendered by JS -->
    </div>

    <!-- Dataset Reference & Full 13 Vehicles Catalog -->
    <div class="card p-3">
        <h5 class="fw-bold text-white mb-2"><i class="fa-solid fa-database text-warning me-2"></i> Complete VS13 Dataset Catalog (All 13 Vehicles, ~400 Videos)</h5>
        <p class="small text-secondary mb-3">
            Source: <em>"A dataset for audio-video based vehicle speed estimation"</em>, Slobodan Đukanović et al., University of Montenegro (<a href="http://slobodan.ucg.ac.me/science/vs13/" target="_blank" class="text-info">Official Website</a>).
        </p>

        <div class="table-responsive">
            <table class="table table-dark table-hover table-sm text-center mb-0" style="font-size: 0.85rem;">
                <thead class="text-secondary">
                    <tr>
                        <th>#</th>
                        <th>Vehicle Model</th>
                        <th>Archive Name</th>
                        <th>Archive Size</th>
                        <th>Project Status</th>
                        <th>Official Download Link</th>
                    </tr>
                </thead>
                <tbody>
                    <tr><td>1</td><td class="text-start">Citroen C4 Picasso</td><td>CitroenC4Picasso.zip</td><td>815 MB</td><td><span class="badge bg-secondary">Available</span></td><td><a href="http://slobodan.ucg.ac.me/science/vs13/video+annotations/CitroenC4Picasso.zip" target="_blank" class="btn btn-outline-info btn-sm py-0"><i class="fa-solid fa-download"></i> ZIP</a></td></tr>
                    <tr><td>2</td><td class="text-start">Kia Sportage</td><td>KiaSportage.zip</td><td>1,140 MB</td><td><span class="badge bg-secondary">Available</span></td><td><a href="http://slobodan.ucg.ac.me/science/vs13/video+annotations/KiaSportage.zip" target="_blank" class="btn btn-outline-info btn-sm py-0"><i class="fa-solid fa-download"></i> ZIP</a></td></tr>
                    <tr class="table-success text-dark"><td>3</td><td class="text-start fw-bold">Mazda 3 Skyactive</td><td>Mazda3.zip</td><td>1,118 MB</td><td><span class="badge bg-success">✅ Downloaded & Connected (21 Videos)</span></td><td><a href="http://slobodan.ucg.ac.me/science/vs13/video+annotations/Mazda3.zip" target="_blank" class="btn btn-dark btn-sm py-0"><i class="fa-solid fa-download"></i> ZIP</a></td></tr>
                    <tr><td>4</td><td class="text-start">Mercedes AMG 550</td><td>MercedesAMG550.zip</td><td>1,052 MB</td><td><span class="badge bg-secondary">Available</span></td><td><a href="http://slobodan.ucg.ac.me/science/vs13/video+annotations/MercedesAMG550.zip" target="_blank" class="btn btn-outline-info btn-sm py-0"><i class="fa-solid fa-download"></i> ZIP</a></td></tr>
                    <tr><td>5</td><td class="text-start">Mercedes GLA 200D</td><td>MercedesGLA.zip</td><td>1,176 MB</td><td><span class="badge bg-secondary">Available</span></td><td><a href="http://slobodan.ucg.ac.me/science/vs13/video+annotations/MercedesGLA.zip" target="_blank" class="btn btn-outline-info btn-sm py-0"><i class="fa-solid fa-download"></i> ZIP</a></td></tr>
                    <tr><td>6</td><td class="text-start">Nissan Qashqai</td><td>NissanQashqai.zip</td><td>1,028 MB</td><td><span class="badge bg-secondary">Available</span></td><td><a href="http://slobodan.ucg.ac.me/science/vs13/video+annotations/NissanQashqai.zip" target="_blank" class="btn btn-outline-info btn-sm py-0"><i class="fa-solid fa-download"></i> ZIP</a></td></tr>
                    <tr><td>7</td><td class="text-start">Opel Insignia</td><td>OpelInsignia.zip</td><td>959 MB</td><td><span class="badge bg-secondary">Available</span></td><td><a href="http://slobodan.ucg.ac.me/science/vs13/video+annotations/OpelInsignia.zip" target="_blank" class="btn btn-outline-info btn-sm py-0"><i class="fa-solid fa-download"></i> ZIP</a></td></tr>
                    <tr class="table-success text-dark"><td>8</td><td class="text-start fw-bold">Peugeot 208</td><td>Peugeot208.zip</td><td>985 MB</td><td><span class="badge bg-success">✅ Downloaded & Connected (29 Videos)</span></td><td><a href="http://slobodan.ucg.ac.me/science/vs13/video+annotations/Peugeot208.zip" target="_blank" class="btn btn-dark btn-sm py-0"><i class="fa-solid fa-download"></i> ZIP</a></td></tr>
                    <tr><td>9</td><td class="text-start">Peugeot 3008</td><td>Peugeot3008.zip</td><td>1,088 MB</td><td><span class="badge bg-secondary">Available</span></td><td><a href="http://slobodan.ucg.ac.me/science/vs13/video+annotations/Peugeot3008.zip" target="_blank" class="btn btn-outline-info btn-sm py-0"><i class="fa-solid fa-download"></i> ZIP</a></td></tr>
                    <tr><td>10</td><td class="text-start">Peugeot 307</td><td>Peugeot307.zip</td><td>1,028 MB</td><td><span class="badge bg-secondary">Available</span></td><td><a href="http://slobodan.ucg.ac.me/science/vs13/video+annotations/Peugeot307.zip" target="_blank" class="btn btn-outline-info btn-sm py-0"><i class="fa-solid fa-download"></i> ZIP</a></td></tr>
                    <tr><td>11</td><td class="text-start">Renault Captur</td><td>RenaultCaptur.zip</td><td>1,139 MB</td><td><span class="badge bg-secondary">Available</span></td><td><a href="http://slobodan.ucg.ac.me/science/vs13/video+annotations/RenaultCaptur.zip" target="_blank" class="btn btn-outline-info btn-sm py-0"><i class="fa-solid fa-download"></i> ZIP</a></td></tr>
                    <tr><td>12</td><td class="text-start">Renault Scenic</td><td>RenaultScenic.zip</td><td>1,231 MB</td><td><span class="badge bg-secondary">Available</span></td><td><a href="http://slobodan.ucg.ac.me/science/vs13/video+annotations/RenaultScenic.zip" target="_blank" class="btn btn-outline-info btn-sm py-0"><i class="fa-solid fa-download"></i> ZIP</a></td></tr>
                    <tr><td>13</td><td class="text-start">VW Passat B7</td><td>VWPassat.zip</td><td>1,199 MB</td><td><span class="badge bg-secondary">Available</span></td><td><a href="http://slobodan.ucg.ac.me/science/vs13/video+annotations/VWPassat.zip" target="_blank" class="btn btn-outline-info btn-sm py-0"><i class="fa-solid fa-download"></i> ZIP</a></td></tr>
                </tbody>
            </table>
        </div>
    </div>
</div>

<script>
let allVideos = [];
let currentIndex = 0;
let currentFilterModel = 'all';

async function loadGallery() {
    try {
        const res = await fetch('/api/vs13_videos');
        allVideos = await res.json();
        renderGrid(allVideos);
        if (allVideos.length > 0) {
            selectVideo(0, false);
        }
    } catch (e) {
        console.error('Error loading gallery videos:', e);
    }
}

function renderGrid(videos) {
    const grid = document.getElementById('video-grid');
    if (!videos.length) {
        grid.innerHTML = '<div class="col-12 text-center text-muted py-4">No matching videos found.</div>';
        return;
    }
    let html = '';
    videos.forEach(v => {
        const idx0 = v.index - 1;
        const isActive = idx0 === currentIndex ? 'active' : '';
        const badgeColor = v.model === 'Mazda 3' ? 'bg-primary' : 'bg-success';
        html += `
        <div class="col-xl-2 col-lg-3 col-md-4 col-sm-6">
            <div class="card p-2 video-card ${isActive}" id="card-${idx0}" onclick="selectVideo(${idx0}, true)">
                <div class="d-flex justify-content-between align-items-center mb-1">
                    <span class="badge ${badgeColor} small">${v.model}</span>
                    <span class="badge bg-warning text-dark fw-bold">${v.speed_str} km/h</span>
                </div>
                <div class="text-white small fw-bold text-truncate mb-2" title="${v.filename}">#${v.index} ${v.filename}</div>
                <div class="d-flex gap-1">
                    <button class="btn btn-sm btn-outline-info flex-fill py-0" onclick="event.stopPropagation(); selectVideo(${idx0}, true)">
                        <i class="fa-solid fa-play"></i> Watch
                    </button>
                    <button class="btn btn-sm btn-outline-success flex-fill py-0" onclick="event.stopPropagation(); streamSpecificVideo('${v.path}')">
                        <i class="fa-solid fa-bolt"></i> AI
                    </button>
                </div>
            </div>
        </div>`;
    });
    grid.innerHTML = html;
}

function selectVideo(idx, scrollToTop = false) {
    if (idx < 0 || idx >= allVideos.length) return;
    currentIndex = idx;
    const v = allVideos[idx];

    const player = document.getElementById('main-video-player');
    const source = document.getElementById('video-source');
    source.src = '/' + v.path;
    player.load();
    player.play().catch(e => console.log('Autoplay deferred:', e));

    document.getElementById('player-idx-badge').textContent = `Video ${v.index} of ${allVideos.length}`;
    document.getElementById('player-title').textContent = v.filename;
    document.getElementById('player-model-badge').textContent = v.model;
    document.getElementById('player-model-badge').className = v.model === 'Mazda 3' ? 'badge bg-primary me-1' : 'badge bg-success me-1';
    document.getElementById('player-speed-badge').textContent = `Speed: ${v.speed_str} km/h`;
    document.getElementById('download-link').href = '/' + v.path;

    document.querySelectorAll('.video-card').forEach(c => c.classList.remove('active'));
    const activeCard = document.getElementById(`card-${idx}`);
    if (activeCard) activeCard.classList.add('active');

    if (scrollToTop) {
        window.scrollTo({ top: 0, behavior: 'smooth' });
    }
}

function playNext() {
    selectVideo((currentIndex + 1) % allVideos.length, true);
}

function playPrevious() {
    selectVideo((currentIndex - 1 + allVideos.length) % allVideos.length, true);
}

async function streamCurrentVideoInPipeline() {
    if (allVideos[currentIndex]) {
        await streamSpecificVideo(allVideos[currentIndex].path);
    }
}

async function streamSpecificVideo(path) {
    try {
        await fetch('/api/vs13/play', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ video_path: path })
        });
        window.location.href = '/';
    } catch (e) {
        console.error('Error starting pipeline stream:', e);
    }
}

function filterModel(model) {
    currentFilterModel = model;
    document.getElementById('btn-filter-all').className = model === 'all' ? 'btn btn-sm btn-outline-info active' : 'btn btn-sm btn-outline-info';
    document.getElementById('btn-filter-mazda').className = model === 'Mazda 3' ? 'btn btn-sm btn-outline-info active' : 'btn btn-sm btn-outline-info';
    document.getElementById('btn-filter-peugeot').className = model === 'Peugeot 208' ? 'btn btn-sm btn-outline-info active' : 'btn btn-sm btn-outline-info';
    applyFilters();
}

function applyFilters() {
    const search = document.getElementById('search-input').value.toLowerCase().trim();
    const speedRange = document.getElementById('select-speed-range').value;

    const filtered = allVideos.filter(v => {
        if (currentFilterModel !== 'all' && v.model !== currentFilterModel) return false;
        const spd = typeof v.speed === 'number' ? v.speed : parseFloat(v.speed) || 0;
        if (speedRange === 'low' && (spd < 30 || spd > 50)) return false;
        if (speedRange === 'medium' && (spd <= 50 || spd > 75)) return false;
        if (speedRange === 'high' && spd <= 75) return false;
        if (search && !v.filename.toLowerCase().includes(search) && !String(v.speed).includes(search)) return false;
        return true;
    });

    renderGrid(filtered);
}

window.addEventListener('DOMContentLoaded', loadGallery);
</script>
</body>
</html>
"""


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Dhaka Traffic Analytics Web App")
    parser.add_argument("--port", "-p", type=int, default=5000, help="Web server port (default: 5000)")
    parser.add_argument("--mock", action="store_true", help="Start with mock synthetic simulation")
    cli_args = parser.parse_args()

    default_video = "data/dhaka_daylight_traffic.mp4" if os.path.exists("data/dhaka_daylight_traffic.mp4") and not cli_args.mock else "data/real_traffic.mp4"
    default_mock = False
    default_weights = "yolov8n.pt"

    streamer.start(video_path=default_video, mock=default_mock, weights=default_weights)
    port = cli_args.port or int(os.environ.get("PORT", 5000))
    logger.info("Serving Traffic Analytics Web App on http://localhost:%d", port)
    app.run(host="0.0.0.0", port=port, debug=False, threaded=True)
