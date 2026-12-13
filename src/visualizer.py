"""Visualization and HUD overlay module for Dhaka-AI traffic video analytics."""

import math
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

# Palette of 24 distinct, vibrant BGR colors for clear track identification
PALETTE = [
    (0, 165, 255),    # Orange
    (0, 255, 0),      # Bright Green
    (255, 191, 0),    # Deep Sky Blue
    (255, 0, 128),    # Violet / Purple
    (0, 255, 255),    # Yellow
    (255, 105, 180),  # Hot Pink
    (50, 205, 50),    # Lime Green
    (238, 130, 238),  # Lavender
    (0, 128, 255),    # Amber
    (147, 20, 255),   # Magenta
    (255, 215, 0),    # Gold
    (0, 215, 255),    # Neon Gold / Yellow
    (180, 105, 255),  # Light Coral
    (60, 179, 113),   # Medium Sea Green
    (220, 20, 60),    # Crimson
    (255, 140, 0),    # Dark Orange
    (30, 144, 255),   # Dodger Blue
    (0, 250, 154),    # Medium Spring Green
    (138, 43, 226),   # Blue Violet
    (75, 0, 130),     # Indigo
    (240, 128, 128),  # Light Coral
    (0, 255, 127),    # Spring Green
    (218, 112, 214),  # Orchid
    (0, 191, 255),    # Deep Sky
]


def get_track_color(track_id: int) -> Tuple[int, int, int]:
    """Return a consistent BGR color for a given track ID."""
    return PALETTE[abs(int(track_id)) % len(PALETTE)]


class Visualizer:
    """Renders vehicle bounding boxes, speeds, track trajectories, virtual counting lines,

    and a live summary dashboard on video frames.
    """

    def __init__(
        self,
        show_trajectories: bool = True,
        max_trajectory_length: int = 30,
        show_dashboard: bool = True,
        dashboard_position: str = "top-left",
        line_thickness: int = 2,
        font_scale: float = 0.5,
    ):
        self.show_trajectories = show_trajectories
        self.max_trajectory_length = max_trajectory_length
        self.show_dashboard = show_dashboard
        self.dashboard_position = dashboard_position
        self.line_thickness = line_thickness
        self.font_scale = font_scale

        # Internal history of track bottom-center positions for trajectory trails
        self._track_histories: Dict[int, List[Tuple[int, int]]] = {}

    def reset(self) -> None:
        """Clear internal track history cache."""
        self._track_histories.clear()

    def _extract_track_info(self, track: Any) -> Dict[str, Any]:
        """Normalize track information across various object models or dicts."""
        if isinstance(track, dict):
            bbox = track.get("bbox", [0, 0, 0, 0])
            track_id = track.get("track_id", track.get("id", 0))
            class_name = track.get("class_name", track.get("cls_name", "vehicle"))
            speed = track.get("speed_kmh", track.get("speed", None))
            direction = track.get("direction", None)
            trajectory = track.get("trajectory", None)
        else:
            # Handle class instance (e.g. STrack, Track, etc.)
            if hasattr(track, "tlbr"):
                bbox = list(track.tlbr)
            elif hasattr(track, "to_tlbr"):
                bbox = list(track.to_tlbr())
            elif hasattr(track, "bbox"):
                bbox = list(track.bbox)
            else:
                bbox = [0, 0, 0, 0]

            track_id = getattr(track, "track_id", getattr(track, "id", 0))
            class_name = getattr(track, "class_name", getattr(track, "cls_name", "vehicle"))
            speed = getattr(track, "speed_kmh", getattr(track, "speed", None))
            direction = getattr(track, "direction", None)
            trajectory = getattr(track, "trajectory", None)

        return {
            "bbox": [float(c) for c in bbox],
            "track_id": int(track_id),
            "class_name": str(class_name),
            "speed": float(speed) if speed is not None else None,
            "direction": str(direction) if direction is not None else None,
            "trajectory": trajectory,
        }

    def draw(
        self,
        frame: np.ndarray,
        tracks: Optional[List[Any]] = None,
        counting_lines: Optional[List[Dict[str, Any]]] = None,
        counts: Optional[Dict[str, Any]] = None,
        speed_stats: Optional[Dict[str, Any]] = None,
        ignore_polygons: Optional[List[List[Tuple[float, float]]]] = None,
        calibration_roi: Optional[List[Tuple[float, float]]] = None,
        frame_idx: Optional[int] = None,
        fps: Optional[float] = None,
    ) -> np.ndarray:
        """Annotate video frame with bounding boxes, HUD dashboard, and lines.

        Args:
            frame: BGR numpy image array.
            tracks: List of active track objects or dictionaries.
            counting_lines: List of line dicts [{'name': 'L1', 'point1': (x1, y1), 'point2': (x2, y2), ...}].
            counts: Dict containing counts e.g. {'total': 15, 'in': 10, 'out': 5, 'by_class': {...}}.
            speed_stats: Dict with speed summary e.g. {'avg_speed_kmh': 42.1}.
            ignore_polygons: List of polygon vertex lists for visual masking feedback.
            calibration_roi: 4-point list of road calibration ROI.
            frame_idx: Current frame index.
            fps: Current running FPS.

        Returns:
            Annotated BGR frame copy.
        """
        if frame is None or frame.size == 0:
            return frame

        annotated = frame.copy()
        h, w = annotated.shape[:2]

        # 1. Draw Ignore Regions (if any) as semi-transparent shaded areas
        if ignore_polygons:
            overlay = annotated.copy()
            for poly in ignore_polygons:
                pts = np.array(poly, dtype=np.int32).reshape((-1, 1, 2))
                cv2.fillPoly(overlay, [pts], (40, 40, 40))
                cv2.polylines(annotated, [pts], isClosed=True, color=(0, 0, 180), thickness=2)
            cv2.addWeighted(overlay, 0.4, annotated, 0.6, 0, annotated)

        # 2. Draw 4-point Homography Calibration ROI (if provided)
        if calibration_roi and len(calibration_roi) >= 4:
            pts = np.array(calibration_roi[:4], dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(annotated, [pts], isClosed=True, color=(255, 200, 0), thickness=2, lineType=cv2.LINE_AA)
            for idx, pt in enumerate(calibration_roi[:4]):
                cv2.circle(annotated, (int(pt[0]), int(pt[1])), 5, (0, 255, 255), -1)
                cv2.putText(
                    annotated,
                    f"P{idx+1}",
                    (int(pt[0]) + 6, int(pt[1]) - 6),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

        # 3. Draw Virtual Counting Lines
        if counting_lines:
            self._draw_counting_lines(annotated, counting_lines)

        # 4. Draw Tracks: Bounding Boxes, Labels, and Trajectory Trails
        active_ids = set()
        occupied_label_rects: List[Tuple[int, int, int, int]] = []

        if tracks:
            for item in tracks:
                info = self._extract_track_info(item)
                track_id = info["track_id"]
                active_ids.add(track_id)
                x1, y1, x2, y2 = [int(v) for v in info["bbox"]]
                color = get_track_color(track_id)

                # Record bottom center for trajectory trail
                bc_x = int((x1 + x2) / 2)
                bc_y = int(y2)

                if track_id not in self._track_histories:
                    self._track_histories[track_id] = []
                self._track_histories[track_id].append((bc_x, bc_y))
                if len(self._track_histories[track_id]) > self.max_trajectory_length:
                    self._track_histories[track_id].pop(0)

                # Draw trajectory trail
                if self.show_trajectories and len(self._track_histories[track_id]) > 1:
                    trail = self._track_histories[track_id]
                    for i in range(1, len(trail)):
                        thickness = max(1, int(2.5 * (i / len(trail))))
                        cv2.line(annotated, trail[i - 1], trail[i], color, thickness, lineType=cv2.LINE_AA)

                # Draw bounding box
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, self.line_thickness, lineType=cv2.LINE_AA)

                # Draw bottom contact dot
                cv2.circle(annotated, (bc_x, bc_y), 4, color, -1, lineType=cv2.LINE_AA)

                # Format label: "#ID Class [Speed km/h]"
                label_parts = [f"#{track_id} {info['class_name']}"]
                if info["speed"] is not None and info["speed"] > 0:
                    label_parts.append(f"{info['speed']:.1f} km/h")
                if info["direction"]:
                    label_parts.append(f"[{info['direction']}]")
                label_str = " | ".join(label_parts)

                # Measure text size
                (txt_w, txt_h), baseline = cv2.getTextSize(
                    label_str, cv2.FONT_HERSHEY_SIMPLEX, self.font_scale, 1
                )
                lbl_h = txt_h + 8
                lbl_w = txt_w + 8
                lbl_x1 = max(2, x1)
                lbl_y1 = y1 - lbl_h
                lbl_x2 = min(w - 2, lbl_x1 + lbl_w)
                lbl_y2 = y1

                # Check collision with existing label badges to prevent text overlapping
                def _collides(rx1: int, ry1: int, rx2: int, ry2: int) -> bool:
                    for ox1, oy1, ox2, oy2 in occupied_label_rects:
                        if not (rx2 < ox1 or rx1 > ox2 or ry2 < oy1 or ry1 > oy2):
                            return True
                    return False

                # If overlapping another label or out of top screen, shift position safely
                if lbl_y1 < 2 or _collides(lbl_x1, lbl_y1, lbl_x2, lbl_y2):
                    # Try inside upper part of bounding box
                    alt_y1 = y1 + 2
                    alt_y2 = y1 + 2 + lbl_h
                    if not _collides(lbl_x1, alt_y1, lbl_x2, alt_y2):
                        lbl_y1, lbl_y2 = alt_y1, alt_y2
                    else:
                        # Try below bounding box
                        alt2_y1 = min(h - lbl_h - 2, y2 + 2)
                        alt2_y2 = alt2_y1 + lbl_h
                        if not _collides(lbl_x1, alt2_y1, lbl_x2, alt2_y2):
                            lbl_y1, lbl_y2 = alt2_y1, alt2_y2
                        else:
                            # Stack above with extra margin
                            lbl_y1 = max(2, lbl_y1 - lbl_h - 2)
                            lbl_y2 = lbl_y1 + lbl_h

                occupied_label_rects.append((lbl_x1, lbl_y1, lbl_x2, lbl_y2))

                # Draw label badge background with rounded appearance
                cv2.rectangle(
                    annotated,
                    (lbl_x1, lbl_y1),
                    (lbl_x2, lbl_y2),
                    color,
                    -1,
                )
                # Text drop-shadow outline in black for maximum contrast
                cv2.putText(
                    annotated,
                    label_str,
                    (lbl_x1 + 4, lbl_y2 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    self.font_scale,
                    (0, 0, 0),
                    2,
                    cv2.LINE_AA,
                )
                # Sharp white text
                cv2.putText(
                    annotated,
                    label_str,
                    (lbl_x1 + 4, lbl_y2 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    self.font_scale,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

        # Cleanup expired track histories
        stale_ids = [tid for tid in self._track_histories if tid not in active_ids]
        for tid in stale_ids:
            del self._track_histories[tid]

        # 5. Draw Live Dashboard HUD
        if self.show_dashboard:
            self._draw_dashboard(
                annotated,
                active_count=len(tracks) if tracks else 0,
                counts=counts or {},
                speed_stats=speed_stats or {},
                frame_idx=frame_idx,
                fps=fps,
            )

        return annotated

    def _draw_counting_lines(self, frame: np.ndarray, lines: List[Dict[str, Any]]) -> None:
        """Render virtual counting lines with arrows and direction indicators."""
        for line in lines:
            p1 = line.get("point1", line.get("p1"))
            p2 = line.get("point2", line.get("p2"))
            if not p1 or not p2:
                continue

            x1, y1 = int(p1[0]), int(p1[1])
            x2, y2 = int(p2[0]), int(p2[1])
            name = line.get("name", line.get("id", "Line"))
            color = line.get("color", (0, 255, 255))  # Default vibrant yellow

            # Line stroke
            cv2.line(frame, (x1, y1), (x2, y2), color, 3, lineType=cv2.LINE_AA)

            # End caps
            cv2.circle(frame, (x1, y1), 6, color, -1, lineType=cv2.LINE_AA)
            cv2.circle(frame, (x2, y2), 6, color, -1, lineType=cv2.LINE_AA)

            # Midpoint and label
            mx = int((x1 + x2) / 2)
            my = int((y1 + y2) / 2)

            # Direction normal vector arrow if direction given
            direction = line.get("direction", None)
            if direction:
                dx = x2 - x1
                dy = y2 - y1
                length = math.hypot(dx, dy)
                if length > 1e-4:
                    # Normal vector (-dy, dx) / length
                    nx = -dy / length * 25.0
                    ny = dx / length * 25.0
                    if direction in ("up", "in", "north", "left"):
                        nx, ny = -nx, -ny
                    cv2.arrowedLine(
                        frame,
                        (mx, my),
                        (int(mx + nx), int(my + ny)),
                        color,
                        2,
                        tipLength=0.35,
                        line_type=cv2.LINE_AA,
                    )

            # Label text
            cv2.putText(
                frame,
                str(name),
                (mx + 8, my - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 0, 0),
                3,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                str(name),
                (mx + 8, my - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                1,
                cv2.LINE_AA,
            )

    def _draw_dashboard(
        self,
        frame: np.ndarray,
        active_count: int,
        counts: Dict[str, Any],
        speed_stats: Dict[str, Any],
        frame_idx: Optional[int] = None,
        fps: Optional[float] = None,
    ) -> None:
        """Render a modern semi-transparent HUD dashboard in the upper corner."""
        h, w = frame.shape[:2]

        lines_to_print: List[Tuple[str, Tuple[int, int, int]]] = []
        lines_to_print.append(("DHAKA-AI TRAFFIC MONITOR", (0, 255, 255)))

        if fps is not None:
            fps_str = f"FPS: {fps:.1f}"
            if frame_idx is not None:
                fps_str += f" | Frame: {frame_idx}"
            lines_to_print.append((fps_str, (200, 200, 200)))

        lines_to_print.append((f"Active Vehicles: {active_count}", (0, 255, 0)))

        # Aggregate counts
        total_count = counts.get("total", counts.get("total_count", 0))
        lines_to_print.append((f"Total Counted: {total_count}", (255, 255, 255)))

        # Directional counts
        count_in = counts.get("in", counts.get("downstream", None))
        count_out = counts.get("out", counts.get("upstream", None))
        if count_in is not None or count_out is not None:
            in_val = count_in if count_in is not None else 0
            out_val = count_out if count_out is not None else 0
            lines_to_print.append((f"IN: {in_val}  |  OUT: {out_val}", (255, 215, 0)))

        # Average speed
        avg_speed = speed_stats.get("avg_speed_kmh", speed_stats.get("avg_speed", None))
        if avg_speed is not None and avg_speed > 0:
            lines_to_print.append((f"Avg Speed: {avg_speed:.1f} km/h", (100, 255, 255)))

        # Ground truth speed (for VS13 benchmark verification)
        gt_spd = speed_stats.get("gt_speed_kmh", None)
        if gt_spd is not None and gt_spd > 0:
            lines_to_print.append((f"VS13 GT Speed: {gt_spd:.1f} km/h", (0, 215, 255)))

        # Class breakdown (top 4 most frequent)
        by_class = counts.get("by_class", {})
        if by_class and isinstance(by_class, dict):
            sorted_classes = sorted(by_class.items(), key=lambda kv: kv[1], reverse=True)[:4]
            breakdown_str = " | ".join([f"{k}: {v}" for k, v in sorted_classes if v > 0])
            if breakdown_str:
                lines_to_print.append(("Top Classes:", (180, 180, 255)))
                lines_to_print.append((breakdown_str, (240, 240, 240)))

        # Compute dynamic panel width and height to fit all text without truncation or overlap
        max_txt_w = 260
        for text, _ in lines_to_print:
            (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            max_txt_w = max(max_txt_w, tw)

        pad = 12
        line_height = 22
        panel_w = max_txt_w + pad * 2 + 10
        panel_h = pad * 2 + len(lines_to_print) * line_height

        # Position panel
        if self.dashboard_position == "top-right":
            x_start = w - panel_w - 15
            y_start = 15
        else:
            x_start = 15
            y_start = 15

        x_end = x_start + panel_w
        y_end = y_start + panel_h

        # Semi-transparent dark background
        sub_img = frame[y_start:y_end, x_start:x_end]
        if sub_img.shape[0] > 0 and sub_img.shape[1] > 0:
            dark_panel = np.zeros_like(sub_img)
            cv2.addWeighted(dark_panel, 0.7, sub_img, 0.3, 0, sub_img)
            frame[y_start:y_end, x_start:x_end] = sub_img

            # Border
            cv2.rectangle(frame, (x_start, y_start), (x_end, y_end), (0, 215, 255), 1, lineType=cv2.LINE_AA)

        # Draw lines of text
        curr_y = y_start + pad + 14
        for text, color in lines_to_print:
            cv2.putText(
                frame,
                text,
                (x_start + pad, curr_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA,
            )
            curr_y += line_height
