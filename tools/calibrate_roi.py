#!/usr/bin/env python3
"""Interactive OpenCV ROI & Homography Calibration Tool for Live Viva.

Allows fast calibration of:
1. 4-point Road-plane Homography ROI with real-world metric dimensions (e.g. 3.5m x 25m)
2. Virtual Counting Lines (Point 1 -> Point 2 with direction)
3. Optional Ignore Regions (polygons)

Saves clean YAML in under 60 seconds. Supports headless/preset mode for automated tests and CI.
"""

import argparse
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml


class ROICalibrator:
    """Interactive GUI / CLI helper for ROI, line, and homography calibration."""

    def __init__(
        self,
        video_path: Optional[str] = None,
        road_width_m: float = 3.5,
        road_length_m: float = 25.0,
    ):
        self.video_path = video_path
        self.road_width_m = road_width_m
        self.road_length_m = road_length_m

        self.cap: Optional[cv2.VideoCapture] = None
        self.current_frame: Optional[np.ndarray] = None
        self.frame_width = 1280
        self.frame_height = 720
        self.fps = 30.0

        # State storage
        self.homography_points: List[Tuple[int, int]] = []
        self.line1_points: List[Tuple[int, int]] = []
        self.line2_points: List[Tuple[int, int]] = []
        self.ignore_polygons: List[List[Tuple[int, int]]] = []
        self.current_ignore_poly: List[Tuple[int, int]] = []

        # Modes: 1: homography, 2: line1, 3: line2, 4: ignore
        self.mode = 1
        self.mode_names = {
            1: "Homography 4-Point Road Plane (Click 4 points)",
            2: "Counting Line 1 (Click 2 points: Downstream)",
            3: "Counting Line 2 (Click 2 points: Upstream)",
            4: "Ignore Region Polygon (Click points, 'c' to close)",
        }

        self._load_source()

    def _load_source(self) -> None:
        """Load video source or create synthetic test canvas."""
        if self.video_path and os.path.exists(self.video_path):
            self.cap = cv2.VideoCapture(self.video_path)
            ret, frame = self.cap.read()
            if ret and frame is not None:
                self.current_frame = frame
                self.frame_height, self.frame_width = frame.shape[:2]
                self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
                return

        # Fallback synthetic frame with simulated road
        self.current_frame = np.zeros((self.frame_height, self.frame_width, 3), dtype=np.uint8)
        self.current_frame[:] = (70, 70, 70)  # Road gray
        # Add road lane markings
        cv2.line(
            self.current_frame,
            (int(self.frame_width * 0.35), 0),
            (int(self.frame_width * 0.15), self.frame_height),
            (255, 255, 255),
            4,
        )
        cv2.line(
            self.current_frame,
            (int(self.frame_width * 0.65), 0),
            (int(self.frame_width * 0.85), self.frame_height),
            (255, 255, 255),
            4,
        )

    def mouse_callback(self, event: int, x: int, y: int, flags: int, param: Any) -> None:
        """Handle mouse clicks based on active calibration mode."""
        if event != cv2.EVENT_LBUTTONDOWN:
            return

        if self.mode == 1:
            if len(self.homography_points) < 4:
                self.homography_points.append((x, y))
                print(f"[Homography] Point {len(self.homography_points)}/4: ({x}, {y})")
        elif self.mode == 2:
            if len(self.line1_points) < 2:
                self.line1_points.append((x, y))
                print(f"[Line 1] Point {len(self.line1_points)}/2: ({x}, {y})")
        elif self.mode == 3:
            if len(self.line2_points) < 2:
                self.line2_points.append((x, y))
                print(f"[Line 2] Point {len(self.line2_points)}/2: ({x}, {y})")
        elif self.mode == 4:
            self.current_ignore_poly.append((x, y))
            print(f"[Ignore Poly] Added vertex: ({x}, {y})")

    def render_overlay(self) -> np.ndarray:
        """Render instructions, modes, and annotations on current frame."""
        vis = self.current_frame.copy()

        # 1. Render Homography points & polygon
        for idx, pt in enumerate(self.homography_points):
            cv2.circle(vis, pt, 6, (0, 255, 255), -1)
            cv2.putText(
                vis,
                f"H{idx+1}",
                (pt[0] + 8, pt[1] - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),
                2,
            )
        if len(self.homography_points) >= 2:
            pts = np.array(self.homography_points, dtype=np.int32).reshape((-1, 1, 2))
            is_closed = len(self.homography_points) == 4
            cv2.polylines(vis, [pts], isClosed=is_closed, color=(0, 255, 255), thickness=2)

        # 2. Render Line 1
        for idx, pt in enumerate(self.line1_points):
            cv2.circle(vis, pt, 6, (0, 255, 0), -1)
        if len(self.line1_points) == 2:
            cv2.line(vis, self.line1_points[0], self.line1_points[1], (0, 255, 0), 3)
            mid = (
                int((self.line1_points[0][0] + self.line1_points[1][0]) / 2),
                int((self.line1_points[0][1] + self.line1_points[1][1]) / 2),
            )
            cv2.putText(vis, "Line 1 (Downstream)", (mid[0], mid[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # 3. Render Line 2
        for idx, pt in enumerate(self.line2_points):
            cv2.circle(vis, pt, 6, (0, 165, 255), -1)
        if len(self.line2_points) == 2:
            cv2.line(vis, self.line2_points[0], self.line2_points[1], (0, 165, 255), 3)
            mid = (
                int((self.line2_points[0][0] + self.line2_points[1][0]) / 2),
                int((self.line2_points[0][1] + self.line2_points[1][1]) / 2),
            )
            cv2.putText(vis, "Line 2 (Upstream)", (mid[0], mid[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 2)

        # 4. Render Ignore Polygons
        for poly in self.ignore_polygons:
            pts = np.array(poly, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(vis, [pts], isClosed=True, color=(0, 0, 255), thickness=2)
        if self.current_ignore_poly:
            for pt in self.current_ignore_poly:
                cv2.circle(vis, pt, 4, (0, 0, 255), -1)
            pts = np.array(self.current_ignore_poly, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(vis, [pts], isClosed=False, color=(0, 0, 255), thickness=2)

        # 5. Top Banner with Instructions
        banner_h = 75
        cv2.rectangle(vis, (0, 0), (self.frame_width, banner_h), (20, 20, 20), -1)
        active_mode_str = f"MODE: [{self.mode}] {self.mode_names.get(self.mode, '')}"
        cv2.putText(vis, active_mode_str, (15, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)

        shortcuts_str = "[1] Homography  [2] Line 1  [3] Line 2  [4] Ignore Poly ('c' close)  [r] Reset  [s] Save  [q] Quit"
        cv2.putText(vis, shortcuts_str, (15, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

        return vis

    def advance_frame(self) -> None:
        """Advance to next video frame."""
        if self.cap is not None:
            ret, frame = self.cap.read()
            if ret and frame is not None:
                self.current_frame = frame

    def generate_preset_defaults(self) -> Dict[str, Any]:
        """Generate standardized fallback calibration coordinates for 1280x720 video."""
        w, h = self.frame_width, self.frame_height

        # Default 4-point homography trapezoid on road perspective
        h_pts = [
            [int(w * 0.38), int(h * 0.35)],  # Top-Left
            [int(w * 0.62), int(h * 0.35)],  # Top-Right
            [int(w * 0.85), int(h * 0.90)],  # Bottom-Right
            [int(w * 0.15), int(h * 0.90)],  # Bottom-Left
        ]

        # Counting Line 1 (downstream) and Line 2 (upstream)
        l1 = {
            "id": "line_1",
            "name": "Downstream",
            "point1": [int(w * 0.25), int(h * 0.55)],
            "point2": [int(w * 0.75), int(h * 0.55)],
            "direction": "down",
        }
        l2 = {
            "id": "line_2",
            "name": "Upstream",
            "point1": [int(w * 0.20), int(h * 0.75)],
            "point2": [int(w * 0.80), int(h * 0.75)],
            "direction": "up",
        }

        return self._format_yaml_data(
            homography_pts=h_pts,
            lines=[l1, l2],
            ignore_polys=[],
        )

    def _format_yaml_data(
        self,
        homography_pts: List[List[int]],
        lines: List[Dict[str, Any]],
        ignore_polys: List[List[List[int]]],
    ) -> Dict[str, Any]:
        """Construct calibration YAML dictionary."""
        w_m = float(self.road_width_m)
        l_m = float(self.road_length_m)

        # Standard planar metric coordinates: (0,0) top-left, (w, 0) top-right, (w, l) bottom-right, (0, l) bottom-left
        world_pts = [
            [0.0, 0.0],
            [w_m, 0.0],
            [w_m, l_m],
            [0.0, l_m],
        ]

        data: Dict[str, Any] = {
            "video_info": {
                "source": self.video_path or "default",
                "width": int(self.frame_width),
                "height": int(self.frame_height),
                "fps": float(self.fps),
            },
            "homography": {
                "image_points": homography_pts,
                "world_points": world_pts,
                "road_width_meters": w_m,
                "road_length_meters": l_m,
            },
            "counting_lines": lines,
            "ignore_polygons": ignore_polys,
        }
        return data

    def get_current_data(self) -> Dict[str, Any]:
        """Collect current selections into standard dictionary; fill missing with defaults."""
        defaults = self.generate_preset_defaults()

        # Homography
        if len(self.homography_points) == 4:
            h_pts = [[int(pt[0]), int(pt[1])] for pt in self.homography_points]
        else:
            h_pts = defaults["homography"]["image_points"]

        # Counting lines
        lines: List[Dict[str, Any]] = []
        if len(self.line1_points) == 2:
            lines.append({
                "id": "line_1",
                "name": "Downstream",
                "point1": [int(self.line1_points[0][0]), int(self.line1_points[0][1])],
                "point2": [int(self.line1_points[1][0]), int(self.line1_points[1][1])],
                "direction": "down",
            })
        else:
            lines.append(defaults["counting_lines"][0])

        if len(self.line2_points) == 2:
            lines.append({
                "id": "line_2",
                "name": "Upstream",
                "point1": [int(self.line2_points[0][0]), int(self.line2_points[0][1])],
                "point2": [int(self.line2_points[1][0]), int(self.line2_points[1][1])],
                "direction": "up",
            })
        elif len(defaults["counting_lines"]) > 1:
            lines.append(defaults["counting_lines"][1])

        # Ignore polygons
        ignore_polys: List[List[List[int]]] = []
        for poly in self.ignore_polygons:
            ignore_polys.append([[int(p[0]), int(p[1])] for p in poly])

        return self._format_yaml_data(
            homography_pts=h_pts,
            lines=lines,
            ignore_polys=ignore_polys,
        )

    def save_yaml(self, output_path: str, data: Optional[Dict[str, Any]] = None) -> str:
        """Write calibration YAML to disk."""
        if data is None:
            data = self.get_current_data()

        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            yaml.dump(data, f, default_flow_style=None, sort_keys=False)

        print(f"Calibration successfully saved to: {output_path}")
        return output_path


def run_interactive_gui(calibrator: ROICalibrator, output_path: str) -> None:
    """Run interactive OpenCV window loop with mouse clicks."""
    window_name = "Dhaka-AI Quick Viva Calibration Tool (<60s)"
    try:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, min(1280, calibrator.frame_width), min(720, calibrator.frame_height))
        cv2.setMouseCallback(window_name, calibrator.mouse_callback)

        print("\n--- ROI & Homography Calibration Started ---")
        print("Press 1, 2, 3, 4 to switch modes.")
        print("Press 's' to save and exit.")
        print("Press 'r' to reset current mode.")
        print("Press 'q' or ESC to exit without saving.\n")

        while True:
            vis = calibrator.render_overlay()
            cv2.imshow(window_name, vis)
            key = cv2.waitKey(20) & 0xFF

            if key in (27, ord("q")):
                print("Calibration cancelled without saving.")
                break
            elif key == ord("s"):
                calibrator.save_yaml(output_path)
                print("Done! Exiting...")
                break
            elif key == ord("1"):
                calibrator.mode = 1
                print(f"Switched to: {calibrator.mode_names[1]}")
            elif key == ord("2"):
                calibrator.mode = 2
                print(f"Switched to: {calibrator.mode_names[2]}")
            elif key == ord("3"):
                calibrator.mode = 3
                print(f"Switched to: {calibrator.mode_names[3]}")
            elif key == ord("4"):
                calibrator.mode = 4
                print(f"Switched to: {calibrator.mode_names[4]}")
            elif key == ord("c") and calibrator.mode == 4:
                if len(calibrator.current_ignore_poly) >= 3:
                    calibrator.ignore_polygons.append(calibrator.current_ignore_poly)
                    print(f"Closed polygon with {len(calibrator.current_ignore_poly)} vertices.")
                    calibrator.current_ignore_poly = []
            elif key == ord("r"):
                if calibrator.mode == 1:
                    calibrator.homography_points.clear()
                    print("Reset homography points.")
                elif calibrator.mode == 2:
                    calibrator.line1_points.clear()
                    print("Reset Line 1 points.")
                elif calibrator.mode == 3:
                    calibrator.line2_points.clear()
                    print("Reset Line 2 points.")
                elif calibrator.mode == 4:
                    calibrator.current_ignore_poly.clear()
                    calibrator.ignore_polygons.clear()
                    print("Reset ignore polygons.")
            elif key in (32, ord("n")):  # Space or n
                calibrator.advance_frame()

    except Exception as e:
        print(f"GUI Error ({e}). Falling back to saving preset calibration configuration...")
        calibrator.save_yaml(output_path, calibrator.generate_preset_defaults())
    finally:
        cv2.destroyAllWindows()
        if calibrator.cap is not None:
            calibrator.cap.release()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Quick (<60s) ROI, Counting Line & 4-Point Homography Calibration Tool"
    )
    parser.add_argument("--video", type=str, default=None, help="Path to video file or webcam index (default: None)")
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default="configs/calibration.yaml",
        help="Output YAML file path (default: configs/calibration.yaml)",
    )
    parser.add_argument(
        "--road-width",
        type=float,
        default=3.5,
        help="Real-world road width in meters (default: 3.5m)",
    )
    parser.add_argument(
        "--road-length",
        type=float,
        default=25.0,
        help="Real-world calibration segment length in meters (default: 25.0m)",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without GUI; generates standardized preset calibration YAML directly",
    )
    parser.add_argument(
        "--preset",
        action="store_true",
        help="Quick save default preset without opening GUI window",
    )

    args = parser.parse_args()

    calibrator = ROICalibrator(
        video_path=args.video,
        road_width_m=args.road_width,
        road_length_m=args.road_length,
    )

    if args.headless or args.preset or not os.environ.get("DISPLAY", "") and sys.platform.startswith("linux"):
        # Headless generation
        data = calibrator.generate_preset_defaults()
        calibrator.save_yaml(args.output, data)
        return

    # Attempt interactive GUI, fallback gracefully on headless error
    run_interactive_gui(calibrator, args.output)


if __name__ == "__main__":
    main()
