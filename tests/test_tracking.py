"""
Unit tests for tracking modules (src/tracking/):
- Tracker association (BYTETracker, Kalman filter, IoU matching)
- Ignore-region polygon filtering (IgnoreRegionFilter)
- Majority-vote class stabilization (MajorityVoteClassStabilizer)
"""

import unittest
import numpy as np

from src.tracking.class_stabilizer import MajorityVoteClassStabilizer
from src.tracking.ignore_region import IgnoreRegionFilter
from src.tracking.matching import bbox_ious, iou_distance, linear_assignment
from src.tracking.kalman_filter import KalmanFilter
from src.tracking.track import STrack, TrackState
from src.tracking.byte_tracker import BYTETracker


class TestClassStabilizer(unittest.TestCase):
    """Test suite for majority-vote class stabilizer."""

    def test_simple_majority(self):
        """Verify unweighted majority voting."""
        stabilizer = MajorityVoteClassStabilizer(window_size=5, use_confidence_weights=False)
        # Class 1 observed 3 times, Class 2 observed 1 time
        stabilizer.update(1, 0.9)
        stabilizer.update(1, 0.8)
        stabilizer.update(2, 0.95)
        stabilizer.update(1, 0.7)
        self.assertEqual(stabilizer.get_stabilized_class(), 1)

    def test_confidence_weighted_voting(self):
        """Verify confidence weighted voting where high confidence overrides noise."""
        stabilizer = MajorityVoteClassStabilizer(window_size=5, use_confidence_weights=True)
        # Two weak detections of class 2 (0.2 + 0.2 = 0.4) vs one strong detection of class 5 (0.95)
        stabilizer.update(2, 0.2)
        stabilizer.update(2, 0.2)
        stabilizer.update(5, 0.95)
        self.assertEqual(stabilizer.get_stabilized_class(), 5)

    def test_window_size_sliding(self):
        """Verify that older observations are pushed out when window size is reached."""
        stabilizer = MajorityVoteClassStabilizer(window_size=3, use_confidence_weights=False)
        stabilizer.update(1, 0.9)
        stabilizer.update(1, 0.9)
        stabilizer.update(2, 0.9)
        self.assertEqual(stabilizer.get_stabilized_class(), 1)

        # Push two more class 2 observations -> window now has [2, 2, 2]
        stabilizer.update(2, 0.9)
        stabilizer.update(2, 0.9)
        self.assertEqual(stabilizer.get_stabilized_class(), 2)

    def test_reset(self):
        """Verify reset clears history."""
        stabilizer = MajorityVoteClassStabilizer()
        stabilizer.update(3, 0.9)
        self.assertEqual(stabilizer.get_stabilized_class(), 3)
        stabilizer.reset()
        self.assertEqual(stabilizer.get_stabilized_class(), -1)


class TestIgnoreRegion(unittest.TestCase):
    """Test suite for ignore region polygon filtering."""

    def setUp(self):
        # Define a square ignore region in top-left: [0, 0] to [100, 100]
        self.poly = np.array([[0, 0], [100, 0], [100, 100], [0, 100]], dtype=np.float32)
        self.filter = IgnoreRegionFilter([self.poly])

    def test_point_inside_and_outside(self):
        """Verify point-in-polygon queries."""
        self.assertTrue(self.filter.is_point_ignored((50.0, 50.0)))
        self.assertFalse(self.filter.is_point_ignored((150.0, 150.0)))
        # Boundary
        self.assertTrue(self.filter.is_point_ignored((0.0, 50.0)))

    def test_bbox_ignored(self):
        """Verify bbox filtering via bottom_center anchor point."""
        # Bottom center is (50, 80) -> inside polygon
        bbox_inside = [20, 20, 80, 80]
        self.assertTrue(self.filter.is_bbox_ignored(bbox_inside, point_mode="bottom_center"))

        # Bottom center is (50, 150) -> outside polygon
        bbox_outside = [20, 20, 80, 150]
        self.assertFalse(self.filter.is_bbox_ignored(bbox_outside, point_mode="bottom_center"))

    def test_filter_detections(self):
        """Verify array-level detection filtering."""
        detections = np.array([
            [10, 10, 50, 50, 0.9, 0],    # bottom center (30, 50) -> inside
            [200, 200, 300, 300, 0.8, 1], # bottom center (250, 300) -> outside
            [0, 0, 80, 80, 0.7, 2],       # bottom center (40, 80) -> inside
        ], dtype=np.float32)

        filtered = self.filter.filter_detections(detections)
        self.assertEqual(len(filtered), 1)
        self.assertAlmostEqual(filtered[0, 0], 200.0)

    def test_invalid_polygon(self):
        """Polygons with fewer than 3 vertices should raise ValueError."""
        with self.assertRaises(ValueError):
            IgnoreRegionFilter([[(0, 0), (1, 1)]])


class TestMatchingAndKalman(unittest.TestCase):
    """Test suite for IoU calculations, Hungarian matching, and Kalman filter."""

    def test_iou_distance(self):
        """Verify IoU distance calculation."""
        boxes1 = np.array([[0, 0, 10, 10]], dtype=np.float32)
        boxes2 = np.array([
            [0, 0, 10, 10],   # Exact match -> IoU 1.0
            [100, 100, 110, 110], # No overlap -> IoU 0.0
        ], dtype=np.float32)

        ious = bbox_ious(boxes1, boxes2)
        self.assertAlmostEqual(ious[0, 0], 1.0, places=3)
        self.assertAlmostEqual(ious[0, 1], 0.0, places=3)

        # Also test iou_distance on STrack objects
        t1 = STrack([0, 0, 10, 10], score=0.9, class_id=0)
        t2 = STrack([0, 0, 10, 10], score=0.8, class_id=0)
        t3 = STrack([100, 100, 110, 110], score=0.8, class_id=0)

        cost = iou_distance([t1], [t2, t3])
        self.assertAlmostEqual(cost[0, 0], 0.0, places=3)
        self.assertAlmostEqual(cost[0, 1], 1.0, places=3)

    def test_linear_assignment(self):
        """Verify Hungarian assignment matches lowest cost pairs."""
        cost_matrix = np.array([
            [0.1, 0.9],
            [0.8, 0.2],
        ], dtype=np.float32)

        matches, unmatched_a, unmatched_b = linear_assignment(cost_matrix, thresh=0.5)
        self.assertEqual(len(matches), 2)
        self.assertTrue((matches[0] == [0, 0]).all() or (matches[1] == [0, 0]).all())
        self.assertEqual(len(unmatched_a), 0)
        self.assertEqual(len(unmatched_b), 0)

    def test_kalman_filter_box_prediction(self):
        """Verify Kalman filter predict and update cycle on bounding boxes."""
        kf = KalmanFilter()
        measurement = np.array([100, 100, 2.0, 50], dtype=np.float32) # cx, cy, aspect_ratio, h
        mean, cov = kf.initiate(measurement)
        self.assertEqual(len(mean), 8)

        # Predict
        pred_mean, pred_cov = kf.predict(mean, cov)
        self.assertIsNotNone(pred_mean)

        # Update
        new_meas = np.array([102, 102, 2.0, 50], dtype=np.float32)
        updated_mean, updated_cov = kf.update(pred_mean, pred_cov, new_meas)
        self.assertAlmostEqual(updated_mean[0], 102.0, delta=1.0)


class TestBYTETracker(unittest.TestCase):
    """Test suite for BYTETracker end-to-end association."""

    def test_tracker_lifecycle(self):
        """Verify track initiation, confirmation, and position tracking."""
        tracker = BYTETracker(track_thresh=0.4, frame_rate=30)
        tracker.reset()

        # Frame 1: Detection
        det1 = np.array([[100, 100, 150, 150, 0.9, 0]], dtype=np.float32)
        tracks1 = tracker.update(det1)
        # Note: In standard ByteTrack, new tracks start unconfirmed on frame 1
        self.assertEqual(tracker.frame_id, 1)

        # Frame 2: Continuous detection nearby -> confirmed track
        det2 = np.array([[102, 102, 152, 152, 0.92, 0]], dtype=np.float32)
        tracks2 = tracker.update(det2)
        self.assertGreaterEqual(len(tracks2), 1)
        active_track = tracks2[0]
        self.assertTrue(active_track.is_activated)
        self.assertEqual(active_track.class_id, 0)

        # Frame 3: Track moves forward
        det3 = np.array([[105, 105, 155, 155, 0.88, 0]], dtype=np.float32)
        tracks3 = tracker.update(det3)
        self.assertEqual(len(tracks3), 1)
        self.assertEqual(tracks3[0].track_id, active_track.track_id)

    def test_tracker_with_ignore_region(self):
        """Verify detections inside ignore region do not spawn new tracks."""
        poly = np.array([[0, 0], [100, 0], [100, 100], [0, 100]], dtype=np.float32)
        ign_filter = IgnoreRegionFilter([poly])
        tracker = BYTETracker(track_thresh=0.4, ignore_region_filter=ign_filter)
        tracker.reset()

        # Detections inside ignore region
        det_ignored = np.array([[10, 10, 50, 50, 0.9, 0]], dtype=np.float32)
        tracks = tracker.update(det_ignored)
        self.assertEqual(len(tracks), 0)
        self.assertEqual(len(tracker.tracked_tracks), 0)


if __name__ == "__main__":
    unittest.main()
