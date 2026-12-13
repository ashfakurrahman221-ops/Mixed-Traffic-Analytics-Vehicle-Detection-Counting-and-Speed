"""
Integration and End-to-End Tests for the Traffic Analytics Pipeline:
- YOLO Detector in mock mode (src/detection/detector.py)
- Visualizer HUD and overlays (src/visualizer.py)
- Interactive ROI Calibration Tool (tools/calibrate_roi.py)
- End-to-End Pipeline execution with per-track CSV and charts (run_pipeline.py)
"""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import yaml

from src.detection.detector import DHAKA_AI_CLASSES, Detection, YOLODetector
from src.visualizer import Visualizer
from tools.calibrate_roi import ROICalibrator


class TestDetectionAndVisualizer(unittest.TestCase):
    """Test suite for detection and visualizer modules."""

    def test_mock_detector(self):
        """Verify YOLODetector operates reliably in mock mode."""
        detector = YOLODetector(conf_threshold=0.2, mock=True)
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)

        detections = detector.detect(frame)
        self.assertIsInstance(detections, list)
        self.assertGreater(len(detections), 0)

        det = detections[0]
        self.assertIsInstance(det, Detection)
        self.assertEqual(len(det.bbox), 4)
        self.assertIn(det.class_name, DHAKA_AI_CLASSES)
        self.assertGreaterEqual(det.confidence, 0.2)

        # Check road contact bottom_center
        bc = det.bottom_center
        self.assertAlmostEqual(bc[0], (det.bbox[0] + det.bbox[2]) / 2.0)
        self.assertAlmostEqual(bc[1], det.bbox[3])

    def test_visualizer_rendering(self):
        """Verify Visualizer annotates frame without shape or datatype errors."""
        viz = Visualizer()

        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        tracks_data = [
            {
                "track_id": 1,
                "bbox": [500, 300, 580, 400],
                "class_id": 5,
                "class_name": "car",
                "speed_kmh": 42.5,
                "direction": "down",
                "trajectory": [(500, 250), (500, 275), (500, 300)],
            }
        ]

        annotated = viz.draw(
            frame,
            tracks=tracks_data,
            counting_lines=[
                {"id": "l1", "name": "Downstream", "point1": (300, 420), "point2": (980, 420), "direction": "down"}
            ],
            calibration_roi=[(480, 250), (800, 250), (1080, 680), (200, 680)],
            counts={"total": 1, "in": 1, "out": 0, "by_class": {"car": 1}},
            speed_stats={"avg_speed_kmh": 42.5},
            frame_idx=10,
            fps=30.0,
        )

        self.assertEqual(annotated.shape, frame.shape)
        self.assertEqual(annotated.dtype, np.uint8)


class TestCalibrationTool(unittest.TestCase):
    """Test suite for ROI calibration tool."""

    def test_roi_calibrator_preset_save(self):
        """Verify calibration preset saves valid YAML without tuple tags."""
        with tempfile.NamedTemporaryFile(suffix=".yaml", delete=False) as f:
            out_yaml = f.name

        try:
            calibrator = ROICalibrator()
            # Set synthetic calibration points
            calibrator.homography_points = [(480, 250), (800, 250), (1080, 680), (200, 680)]
            calibrator.line1_points = [(300, 420), (980, 420)]
            calibrator.line2_points = [(240, 580), (1040, 580)]

            saved_path = calibrator.save_yaml(out_yaml)
            self.assertTrue(os.path.exists(out_yaml))

            # Verify clean YAML without python tuple tags
            with open(out_yaml, "r", encoding="utf-8") as f:
                content = f.read()
                self.assertNotIn("!!python/tuple", content)

            reloaded = yaml.safe_load(content)
            self.assertIn("homography", reloaded)
            self.assertIn("counting_lines", reloaded)
            self.assertEqual(len(reloaded["homography"]["image_points"]), 4)
        finally:
            if os.path.exists(out_yaml):
                os.remove(out_yaml)


class TestPipelineE2E(unittest.TestCase):
    """Test suite for end-to-end pipeline execution."""

    def test_pipeline_execution_mock(self):
        """Run the full traffic pipeline with mock detector for 15 frames."""
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            out_video = str(out_dir / "e2e_video.mp4")
            out_csv = str(out_dir / "e2e_tracks.csv")
            out_minute_csv = str(out_dir / "e2e_minutes.csv")
            out_chart = str(out_dir / "e2e_chart.png")

            # Run pipeline CLI entrypoint
            cmd = [
                sys.executable,
                "run_pipeline.py",
                "--mock",
                "--max-frames", "15",
                "--output-video", out_video,
                "--output-csv", out_csv,
                "--output-minute-csv", out_minute_csv,
                "--output-chart", out_chart,
            ]

            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            self.assertEqual(proc.returncode, 0, f"Pipeline failed: {proc.stderr}")

            # Verify outputs were created
            self.assertTrue(os.path.exists(out_video), "Output video was not generated")
            self.assertTrue(os.path.exists(out_csv), "Per-track CSV was not generated")
            self.assertTrue(os.path.exists(out_minute_csv), "Minute count CSV was not generated")
            self.assertTrue(os.path.exists(out_chart), "Traffic chart was not generated")

            # Verify CSV content
            with open(out_csv, "r", encoding="utf-8") as f:
                lines = f.readlines()
                self.assertGreater(len(lines), 1, "Per-track CSV is empty")
                header = lines[0]
                self.assertIn("track_id", header)
                self.assertIn("vehicle_class", header)
                self.assertIn("avg_speed_kmh", header)


if __name__ == "__main__":
    unittest.main()
