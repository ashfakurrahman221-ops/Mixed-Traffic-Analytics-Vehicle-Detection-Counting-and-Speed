"""
Unit tests for configuration schemas and loaders (src/config.py).
Covers config loading, schema validation, constraints, and error handling.
"""

import os
import tempfile
import unittest
from pathlib import Path

import yaml
from pydantic import ValidationError

from src.config import (
    BaselineConfig,
    ConfigBase,
    CountingLine,
    DetectorConfig,
    DHAKA_AI_CLASSES,
    PipelineConfig,
    SpeedCalibrationConfig,
    TrackerConfig,
    UA_DETRAC_CLASSES,
    VisualizerConfig,
    load_config,
    save_config,
)


class TestConfig(unittest.TestCase):
    """Test suite for config module."""

    def test_default_configs_exist_and_load(self):
        """Verify that default YAML config files exist and load successfully."""
        config_dir = Path("configs")
        expected_configs = [
            "default_pipeline.yaml",
            "ua_detrac_eval.yaml",
            "vs13_calibration.yaml",
        ]
        for cfg_name in expected_configs:
            cfg_path = config_dir / cfg_name
            self.assertTrue(cfg_path.is_file(), f"Config file missing: {cfg_path}")
            cfg = load_config(cfg_path)
            self.assertIsInstance(cfg, PipelineConfig)
            self.assertIsNotNone(cfg.detector)
            self.assertIsNotNone(cfg.tracker)

    def test_detector_config_validation(self):
        """Test DetectorConfig constraints and defaults."""
        det_cfg = DetectorConfig()
        self.assertEqual(det_cfg.confidence_threshold, 0.3)
        self.assertEqual(det_cfg.iou_threshold, 0.45)
        self.assertEqual(det_cfg.device, "cpu")

        # Invalid confidence threshold (> 1.0)
        with self.assertRaises((ValidationError, ValueError)):
            DetectorConfig(confidence_threshold=1.5)

        # Invalid iou threshold (< 0.0)
        with self.assertRaises((ValidationError, ValueError)):
            DetectorConfig(iou_threshold=-0.1)

    def test_tracker_config_validation(self):
        """Test TrackerConfig constraints and tracker_type values."""
        trk_cfg = TrackerConfig(tracker_type="bytetrack")
        self.assertEqual(trk_cfg.tracker_type, "bytetrack")

        trk_sort = TrackerConfig(tracker_type="SORT")
        self.assertEqual(trk_sort.tracker_type, "sort")

        # Invalid tracker type
        with self.assertRaises((ValidationError, ValueError)):
            TrackerConfig(tracker_type="unsupported_tracker")

    def test_counting_line_validation(self):
        """Test CountingLine coordinates validation."""
        line = CountingLine(
            id="line_1",
            points=[(0, 100), (640, 100)],
            direction=(0.0, 1.0),
        )
        self.assertEqual(line.id, "line_1")
        self.assertEqual(line.points, [(0, 100), (640, 100)])

        # Identical endpoints should raise ValueError
        with self.assertRaises((ValidationError, ValueError)):
            CountingLine(id="invalid_line", points=[(100, 100), (100, 100)])

        # Fewer than 2 endpoints
        with self.assertRaises((ValidationError, ValueError)):
            CountingLine(id="invalid_line", points=[(100, 100)])

    def test_speed_calibration_validation(self):
        """Test SpeedCalibrationConfig 4-point homography constraint."""
        valid_src = [(100.0, 200.0), (300.0, 200.0), (400.0, 400.0), (50.0, 400.0)]
        valid_dst = [(0.0, 0.0), (10.0, 0.0), (10.0, 25.0), (0.0, 25.0)]

        speed_cfg = SpeedCalibrationConfig(
            enabled=True,
            src_points=valid_src,
            dst_points=valid_dst,
        )
        self.assertTrue(speed_cfg.enabled)
        self.assertEqual(len(speed_cfg.src_points), 4)

        # Mismatched number of points (only 3 points)
        with self.assertRaises((ValidationError, ValueError)):
            SpeedCalibrationConfig(
                enabled=True,
                src_points=valid_src[:3],
                dst_points=valid_dst,
            )

    def test_config_dict_access(self):
        """Test dict-like item get and set on ConfigBase."""
        cfg = PipelineConfig()
        self.assertEqual(cfg["device"], "cpu")
        self.assertIn("detector", cfg)
        self.assertEqual(cfg.get("non_existent", "default_val"), "default_val")

        cfg["device"] = "cuda"
        self.assertEqual(cfg["device"], "cuda")

    def test_load_nonexistent_config(self):
        """Loading a non-existent config file must raise FileNotFoundError."""
        with self.assertRaises(FileNotFoundError):
            load_config("non_existent_config_file_xyz.yaml")

    def test_save_and_reload_config(self):
        """Test serialization and reloading of PipelineConfig."""
        cfg = PipelineConfig(
            input_video="test.mp4",
            device="cpu",
            counting_lines=[
                CountingLine(id="test_l", points=[(10, 10), (100, 100)])
            ],
        )

        with tempfile.NamedTemporaryFile(suffix=".yaml", delete=False) as f:
            temp_path = f.name

        try:
            save_config(cfg, temp_path)
            reloaded = load_config(temp_path)
            self.assertEqual(reloaded.input_video, "test.mp4")
            self.assertEqual(len(reloaded.counting_lines), 1)
            self.assertEqual(reloaded.counting_lines[0].id, "test_l")
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)

    def test_class_lists(self):
        """Verify standard vehicle class lists are defined properly."""
        self.assertGreater(len(DHAKA_AI_CLASSES), 15)
        self.assertIn("rickshaw", DHAKA_AI_CLASSES)
        self.assertIn("car", DHAKA_AI_CLASSES)
        self.assertIn("auto_rickshaw", DHAKA_AI_CLASSES)
        self.assertIn("car", UA_DETRAC_CLASSES)


if __name__ == "__main__":
    unittest.main()
