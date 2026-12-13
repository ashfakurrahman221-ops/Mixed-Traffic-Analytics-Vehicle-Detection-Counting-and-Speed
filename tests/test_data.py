"""
Unit tests for data loaders and dataset helpers (src/data/):
- Dhaka-AI multi-label stratification and YOLO label parsing (dhaka_ai.py)
- UA-DETRAC XML annotation parser and MOT DataFrame exporter (ua_detrac.py)
- VS13 speed calibration and ground truth loader (vs13.py)
"""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.data.dhaka_ai import (
    DhakaAIDatasetSplitter,
    get_dhaka_ai_class_mapping,
    get_dhaka_ai_name_to_idx,
)
from src.data.ua_detrac import UADetracParser, UADetracSequence, UADetracTarget
from src.data.vs13 import VS13DataLoader, VS13Metadata, VS13VehicleRecord


class TestDhakaAIData(unittest.TestCase):
    """Test suite for Dhaka-AI dataset helper."""

    def test_class_mappings(self):
        """Verify 21-class Dhaka-AI index and name bidirectional mappings."""
        idx_to_name = get_dhaka_ai_class_mapping()
        name_to_idx = get_dhaka_ai_name_to_idx()

        self.assertEqual(len(idx_to_name), 21)
        self.assertEqual(len(name_to_idx), 21)
        for idx, name in idx_to_name.items():
            self.assertEqual(name_to_idx[name], idx)

    def test_parse_yolo_label_and_split(self):
        """Test YOLO txt parsing and multi-label stratification."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            # Create a mock label file
            label_file = tmp_path / "img_001.txt"
            label_file.write_text("0 0.5 0.5 0.2 0.2\n4 0.3 0.3 0.1 0.1\n")

            splitter = DhakaAIDatasetSplitter()
            classes = splitter.parse_yolo_label_file(label_file)
            self.assertEqual(set(classes), {0, 4})

            # Test stratification with dummy image labels
            image_labels = {
                f"img_{i}.jpg": [i % 5, (i + 1) % 5] for i in range(50)
            }
            splits = splitter.split_iterative(
                image_labels, split_ratios=(0.7, 0.15, 0.15)
            )

            self.assertIn("train", splits)
            self.assertIn("val", splits)
            self.assertIn("test", splits)
            total_samples = len(splits["train"]) + len(splits["val"]) + len(splits["test"])
            self.assertEqual(total_samples, 50)
            self.assertGreater(len(splits["train"]), len(splits["val"]))


class TestUADetracParser(unittest.TestCase):
    """Test suite for UA-DETRAC XML parser."""

    def test_parse_synthetic_ua_detrac_xml(self):
        """Verify parsing sequence XML with targets and ignored regions."""
        xml_content = """<?xml version="1.0" encoding="utf-8"?>
<sequence name="MVI_20011">
    <sequence_attribute camera_state="stable" sence_condition="day" color_mode="color"/>
    <ignored_region>
        <box left="0.0" top="0.0" width="100.0" height="100.0"/>
    </ignored_region>
    <frame density="1" num="1">
        <target_list>
            <target id="1">
                <box left="120.0" top="150.0" width="80.0" height="60.0"/>
                <attribute vehicle_type="car" color="black" truncation_ratio="0.0"/>
            </target>
        </target_list>
    </frame>
    <frame density="1" num="2">
        <target_list>
            <target id="1">
                <box left="125.0" top="155.0" width="80.0" height="60.0"/>
                <attribute vehicle_type="car" color="black" truncation_ratio="0.0"/>
            </target>
        </target_list>
    </frame>
</sequence>
"""
        with tempfile.NamedTemporaryFile(suffix=".xml", mode="w", delete=False) as f:
            f.write(xml_content)
            xml_path = f.name

        try:
            parser = UADetracParser()
            seq = parser.parse_xml(xml_path)

            self.assertEqual(seq.name, "MVI_20011")
            self.assertEqual(seq.total_frames, 2)
            self.assertEqual(len(seq.ignored_regions), 1)

            # Test MOT DataFrame export
            df = seq.to_mot_format()
            self.assertEqual(len(df), 2)
            self.assertIn("frame", df.columns)
            self.assertIn("id", df.columns)
        finally:
            Path(xml_path).unlink(missing_ok=True)


class TestVS13DataLoader(unittest.TestCase):
    """Test suite for VS13 metadata and homography calibration."""

    def test_synthetic_vs13_metadata(self):
        """Verify homography matrix calculation and speed dictionary extraction."""
        meta = VS13Metadata(
            session_name="vs13_test",
            fps=30.0,
            src_points=[(100.0, 100.0), (300.0, 100.0), (400.0, 500.0), (0.0, 500.0)],
            dst_points=[(0.0, 0.0), (10.0, 0.0), (10.0, 25.0), (0.0, 25.0)],
            vehicles={
                1: VS13VehicleRecord(vehicle_id=1, true_speed_kmh=45.5, entry_frame=10, exit_frame=30),
                2: VS13VehicleRecord(vehicle_id=2, true_speed_kmh=62.0, entry_frame=20, exit_frame=40),
            },
        )

        H = meta.get_homography()
        self.assertEqual(H.shape, (3, 3))

        # Project pixel (100, 100) -> should be close to (0, 0)
        world_pts = meta.image_to_world([(100.0, 100.0)])
        self.assertAlmostEqual(world_pts[0, 0], 0.0, places=1)
        self.assertAlmostEqual(world_pts[0, 1], 0.0, places=1)

        # Retrieve ground truth speed dictionary
        gt_speeds = meta.get_gt_speeds()
        self.assertEqual(gt_speeds[1], 45.5)
        self.assertEqual(gt_speeds[2], 62.0)


if __name__ == "__main__":
    unittest.main()
