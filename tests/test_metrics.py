"""
Unit tests for evaluation metrics (src/metrics/):
- mAP@0.5 and mAP@[0.5:0.95] (detection.py)
- MOTA, IDF1, IDSW, MOTP (tracking.py)
- Vehicle Counting Accuracy & RMSE (counting.py)
- Speed MAE, RMSE, MAPE & Radar Tolerances (speed.py)
"""

import unittest
import numpy as np

from src.metrics.detection import (
    DetectionGroundTruth,
    DetectionPrediction,
    MAPCalculator,
    compute_box_matrix_iou,
    compute_iou,
)
from src.metrics.tracking import MOTEvaluator, TrackBox
from src.metrics.counting import CountingEvaluator
from src.metrics.speed import SpeedEvaluator


class TestDetectionMetrics(unittest.TestCase):
    """Test suite for object detection metrics (IoU, AP, mAP)."""

    def test_compute_iou(self):
        """Verify IoU calculation on known geometries."""
        b1 = np.array([0, 0, 10, 10])
        b2 = np.array([0, 0, 10, 10])
        self.assertAlmostEqual(compute_iou(b1, b2), 1.0)

        b3 = np.array([5, 0, 15, 10])  # Overlap 5x10 = 50, union = 100 + 100 - 50 = 150 -> 1/3
        self.assertAlmostEqual(compute_iou(b1, b3), 50.0 / 150.0, places=4)

        b4 = np.array([20, 20, 30, 30])
        self.assertAlmostEqual(compute_iou(b1, b4), 0.0)

    def test_map_perfect_predictions(self):
        """When predictions match ground truths exactly, mAP@0.5 should be 1.0."""
        calc = MAPCalculator(iou_threshold=0.5)
        predictions = [
            DetectionPrediction(image_id=1, bbox=(10, 10, 50, 50), confidence=0.95, class_id="car"),
            DetectionPrediction(image_id=1, bbox=(60, 60, 100, 100), confidence=0.90, class_id="bus"),
            DetectionPrediction(image_id=2, bbox=(20, 20, 80, 80), confidence=0.88, class_id="car"),
        ]
        ground_truths = [
            DetectionGroundTruth(image_id=1, bbox=(10, 10, 50, 50), class_id="car"),
            DetectionGroundTruth(image_id=1, bbox=(60, 60, 100, 100), class_id="bus"),
            DetectionGroundTruth(image_id=2, bbox=(20, 20, 80, 80), class_id="car"),
        ]

        result = calc.evaluate(predictions=predictions, ground_truths=ground_truths)
        self.assertAlmostEqual(result.map50, 1.0, places=3)
        self.assertEqual(result.total_tp, 3)
        self.assertEqual(result.total_fp, 0)
        self.assertEqual(result.total_fn, 0)

    def test_map_with_fp_and_fn(self):
        """Verify FP and FN penalties on AP."""
        calc = MAPCalculator(iou_threshold=0.5)
        predictions = [
            # 1 True Positive
            DetectionPrediction(image_id=1, bbox=(10, 10, 50, 50), confidence=0.95, class_id="car"),
            # 1 False Positive (no matching GT)
            DetectionPrediction(image_id=1, bbox=(200, 200, 250, 250), confidence=0.80, class_id="car"),
        ]
        ground_truths = [
            DetectionGroundTruth(image_id=1, bbox=(10, 10, 50, 50), class_id="car"),
            # 1 False Negative (unmatched GT)
            DetectionGroundTruth(image_id=1, bbox=(80, 80, 120, 120), class_id="car"),
        ]

        result = calc.evaluate(predictions=predictions, ground_truths=ground_truths)
        self.assertEqual(result.total_tp, 1)
        self.assertEqual(result.total_fp, 1)
        self.assertEqual(result.total_fn, 1)
        self.assertLess(result.map50, 1.0)
        self.assertGreater(result.map50, 0.0)


class TestTrackingMetrics(unittest.TestCase):
    """Test suite for MOT metrics (MOTA, IDF1, IDSW)."""

    def test_perfect_tracking(self):
        """Continuous, flawless tracking across frames should yield MOTA=1.0 and IDF1=1.0."""
        evaluator = MOTEvaluator(iou_threshold=0.5)
        gt_boxes = [
            TrackBox(frame=1, track_id=1, bbox=(10, 10, 50, 50)),
            TrackBox(frame=2, track_id=1, bbox=(15, 15, 55, 55)),
            TrackBox(frame=3, track_id=1, bbox=(20, 20, 60, 60)),
        ]
        pred_boxes = [
            TrackBox(frame=1, track_id=101, bbox=(10, 10, 50, 50)),
            TrackBox(frame=2, track_id=101, bbox=(15, 15, 55, 55)),
            TrackBox(frame=3, track_id=101, bbox=(20, 20, 60, 60)),
        ]

        res = evaluator.evaluate(ground_truth=gt_boxes, predictions=pred_boxes)
        self.assertAlmostEqual(res.mota, 1.0, places=3)
        self.assertAlmostEqual(res.idf1, 1.0, places=3)
        self.assertEqual(res.idsw, 0)
        self.assertEqual(res.fp, 0)
        self.assertEqual(res.fn, 0)

    def test_id_switch_detection(self):
        """When tracker swaps ID mid-trajectory, IDSW should be detected and incremented."""
        evaluator = MOTEvaluator(iou_threshold=0.5)
        gt_boxes = [
            TrackBox(frame=1, track_id=1, bbox=(10, 10, 50, 50)),
            TrackBox(frame=2, track_id=1, bbox=(15, 15, 55, 55)),
            TrackBox(frame=3, track_id=1, bbox=(20, 20, 60, 60)),
        ]
        # Prediction swaps track ID from 101 to 102 on frame 3
        pred_boxes = [
            TrackBox(frame=1, track_id=101, bbox=(10, 10, 50, 50)),
            TrackBox(frame=2, track_id=101, bbox=(15, 15, 55, 55)),
            TrackBox(frame=3, track_id=102, bbox=(20, 20, 60, 60)),
        ]

        res = evaluator.evaluate(ground_truth=gt_boxes, predictions=pred_boxes)
        self.assertEqual(res.idsw, 1)
        self.assertLess(res.idf1, 1.0)


class TestCountingMetrics(unittest.TestCase):
    """Test suite for line crossing count evaluation."""

    def test_perfect_counting(self):
        """Matching predictions and ground truth yields 100% accuracy and 0 MAE."""
        evaluator = CountingEvaluator()
        gt = {"inbound": 50, "outbound": 40}
        pred = {"inbound": 50, "outbound": 40}

        res = evaluator.evaluate(ground_truth=gt, predictions=pred)
        self.assertAlmostEqual(res.overall_accuracy, 1.0)
        self.assertEqual(res.total_absolute_error, 0)
        self.assertEqual(res.mae, 0.0)
        self.assertEqual(res.rmse, 0.0)

    def test_count_error(self):
        """Verify absolute and relative errors."""
        evaluator = CountingEvaluator()
        gt = {"lane_1": 100}
        pred = {"lane_1": 95}  # Error 5, rel_error 0.05, accuracy 0.95

        res = evaluator.evaluate(ground_truth=gt, predictions=pred)
        self.assertAlmostEqual(res.overall_accuracy, 0.95, places=3)
        self.assertEqual(res.total_absolute_error, 5)


class TestSpeedMetrics(unittest.TestCase):
    """Test suite for vehicle speed evaluation in km/h."""

    def test_perfect_speed_estimates(self):
        """Identical predicted speeds give MAE = 0.0 and 100% radar tolerance."""
        evaluator = SpeedEvaluator()
        gt_speeds = {"veh_1": 45.0, "veh_2": 60.0, "veh_3": 35.0}
        pred_speeds = {"veh_1": 45.0, "veh_2": 60.0, "veh_3": 35.0}

        res = evaluator.evaluate(ground_truth=gt_speeds, predictions=pred_speeds)
        self.assertAlmostEqual(res.mae, 0.0)
        self.assertAlmostEqual(res.rmse, 0.0)
        self.assertAlmostEqual(res.mape, 0.0)
        self.assertEqual(res.tolerance_rates["<=3.0kmh"], 1.0)

    def test_speed_mae_and_tolerances(self):
        """Verify MAE and tolerance threshold binning."""
        evaluator = SpeedEvaluator(tolerances_kmh=(3.0, 5.0, 10.0))
        gt_speeds = {"v1": 50.0, "v2": 60.0, "v3": 70.0}
        # v1 error: +2 km/h (within <=3)
        # v2 error: -4 km/h (within <=5)
        # v3 error: +8 km/h (within <=10)
        pred_speeds = {"v1": 52.0, "v2": 56.0, "v3": 78.0}

        res = evaluator.evaluate(ground_truth=gt_speeds, predictions=pred_speeds)
        # MAE = (2 + 4 + 8) / 3 = 14 / 3 = 4.67
        self.assertAlmostEqual(res.mae, 14.0 / 3.0, places=2)
        # <=3 km/h: 1 out of 3 -> 33.3%
        self.assertAlmostEqual(res.tolerance_rates["<=3.0kmh"], 1.0 / 3.0, places=2)
        # <=5 km/h: 2 out of 3 -> 66.7%
        self.assertAlmostEqual(res.tolerance_rates["<=5.0kmh"], 2.0 / 3.0, places=2)
        # <=10 km/h: 3 out of 3 -> 100%
        self.assertAlmostEqual(res.tolerance_rates["<=10.0kmh"], 1.0, places=2)


if __name__ == "__main__":
    unittest.main()
