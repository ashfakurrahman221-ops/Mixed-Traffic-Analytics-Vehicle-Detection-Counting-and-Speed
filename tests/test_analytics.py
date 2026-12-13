"""
Unit tests for src/analytics modules:
HomographyTransformer, CountingLine, and SpeedEstimator.
"""

import unittest
import numpy as np

from src.analytics.homography import HomographyTransformer
from src.analytics.line_counter import CountingLine, segments_intersect
from src.analytics.speed_estimator import SpeedEstimator, MetricTrackKalman
from src.tracking.track import STrack


class TestHomography(unittest.TestCase):
    def setUp(self):
        # 100x100 pixel square mapped to 10m x 20m ground rectangle
        self.src = np.array([
            [0.0, 0.0],
            [100.0, 0.0],
            [100.0, 100.0],
            [0.0, 100.0],
        ], dtype=np.float32)
        self.dst = np.array([
            [0.0, 0.0],
            [10.0, 0.0],
            [10.0, 20.0],
            [0.0, 20.0],
        ], dtype=np.float32)
        self.transformer = HomographyTransformer(self.src, self.dst)

    def test_forward_transform(self):
        # Center of pixel square (50, 50) -> should map to center of metric rect (5.0, 10.0)
        X_m, Y_m = self.transformer.transform_point(50.0, 50.0)
        self.assertAlmostEqual(X_m, 5.0, places=2)
        self.assertAlmostEqual(Y_m, 10.0, places=2)

    def test_inverse_transform(self):
        # Ground (5.0, 10.0) -> should map back to pixel (50.0, 50.0)
        px, py = self.transformer.inverse_transform_point(5.0, 10.0)
        self.assertAlmostEqual(px, 50.0, places=2)
        self.assertAlmostEqual(py, 50.0, places=2)

    def test_track_contact_point(self):
        # Bbox [40, 30, 60, 50] -> bottom center is (50, 50) -> (5.0, 10.0)
        bbox = [40.0, 30.0, 60.0, 50.0]
        X_m, Y_m = self.transformer.transform_track_contact_point(bbox, anchor="bottom_center")
        self.assertAlmostEqual(X_m, 5.0, places=2)
        self.assertAlmostEqual(Y_m, 10.0, places=2)


class TestLineCounter(unittest.TestCase):
    def test_segment_intersection(self):
        # Segment 1: (0, 5) to (10, 5) horizontal line
        # Segment 2: (5, 0) to (5, 10) vertical line
        self.assertTrue(segments_intersect((0, 5), (10, 5), (5, 0), (5, 10)))
        # Non-intersecting parallel lines
        self.assertFalse(segments_intersect((0, 0), (10, 0), (0, 5), (10, 5)))

    def test_counting_and_direction(self):
        # Line from (0, 100) to (200, 100)
        line = CountingLine(
            line_id="main_gate",
            pt1=(0, 100),
            pt2=(200, 100),
            direction_names=("incoming", "outgoing"),
        )

        # Track 1 moves downwards across the line (from y=90 to y=110)
        ev1 = line.check_crossing(
            track_id=1,
            prev_point=(50, 90),
            curr_point=(50, 110),
            class_id=0,
            frame_id=10,
        )
        self.assertIsNotNone(ev1)
        self.assertEqual(ev1.track_id, 1)
        self.assertEqual(line.total_count, 1)
        self.assertEqual(line.counts_by_class[0], 1)
        self.assertEqual(ev1.direction, "incoming")

        # Track 2 moves upwards across the line (from y=110 to y=90)
        ev2 = line.check_crossing(
            track_id=2,
            prev_point=(120, 110),
            curr_point=(120, 90),
            class_id=1,
            frame_id=11,
        )
        self.assertIsNotNone(ev2)
        self.assertEqual(ev2.track_id, 2)
        self.assertEqual(line.total_count, 2)
        self.assertEqual(line.counts_by_class[1], 1)
        self.assertEqual(ev2.direction, "outgoing")

    def test_strict_anti_double_counting(self):
        line = CountingLine(
            line_id="single_counter",
            pt1=(0, 50),
            pt2=(100, 50),
            once_per_track=True,
        )
        # First crossing
        ev1 = line.check_crossing(track_id=5, prev_point=(20, 40), curr_point=(20, 60))
        self.assertIsNotNone(ev1)
        self.assertEqual(line.total_count, 1)

        # Same track crosses back or oscillates across line
        ev2 = line.check_crossing(track_id=5, prev_point=(20, 60), curr_point=(20, 40))
        self.assertIsNone(ev2)
        self.assertEqual(line.total_count, 1)


class TestSpeedEstimator(unittest.TestCase):
    def test_constant_speed_tracking(self):
        # 1 pixel = 0.1 meter (100 pixels = 10 meters)
        src = np.array([[0, 0], [1000, 0], [1000, 1000], [0, 1000]], dtype=np.float32)
        dst = np.array([[0, 0], [100, 0], [100, 100], [0, 100]], dtype=np.float32)
        transformer = HomographyTransformer(src, dst)

        fps = 30.0
        estimator = SpeedEstimator(homography=transformer, fps=fps, min_hits_for_speed=3)

        # Vehicle moving along Y axis at 10 m/s (36 km/h)
        # In dt = 1/30 s, displacement is 10 / 30 = 0.3333 m -> 3.333 pixels
        px = 500.0
        py = 100.0
        speed_estimates = []

        for frame_id in range(1, 30):
            py += 3.3333
            bbox = [px - 10, py - 20, px + 10, py]  # Bottom center is (px, py)
            spd = estimator.update_track(track_id=1, bbox=bbox, frame_id=frame_id)
            if spd is not None:
                speed_estimates.append(spd)

        self.assertGreater(len(speed_estimates), 10)
        # Final estimated speed should be very close to 36.0 km/h (+- 3 km/h)
        final_speed = speed_estimates[-1]
        self.assertAlmostEqual(final_speed, 36.0, delta=3.0)


if __name__ == "__main__":
    unittest.main()
