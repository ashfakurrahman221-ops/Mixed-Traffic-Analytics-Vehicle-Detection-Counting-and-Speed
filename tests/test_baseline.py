"""
Unit tests for src/baseline modules:
MOG2Subtractor, BlobDetector, BlobTracker, and BaselinePipeline.
"""

import unittest
import numpy as np

from src.baseline.background_subtractor import MOG2Subtractor
from src.baseline.blob_detector import BlobDetector
from src.baseline.blob_tracker import BlobTracker, BlobTrack
from src.baseline.baseline_pipeline import BaselinePipeline
from src.analytics.line_counter import CountingLine


class TestBaseline(unittest.TestCase):
    def test_blob_detector(self):
        # Create a synthetic binary mask with a 40x40 white square at (50, 50)
        mask = np.zeros((200, 200), dtype=np.uint8)
        mask[50:90, 50:90] = 255

        detector = BlobDetector(min_area=100.0, max_area=10000.0)
        blobs = detector.detect(mask)

        self.assertEqual(len(blobs), 1)
        blob = blobs[0]
        # Bounding box should be (50, 50, 40, 40)
        self.assertAlmostEqual(blob.centroid[0], 70.0, delta=2.0)
        self.assertAlmostEqual(blob.centroid[1], 70.0, delta=2.0)
        self.assertAlmostEqual(blob.area, 1600.0, delta=100.0)

    def test_blob_tracker(self):
        tracker = BlobTracker(max_distance=50.0, min_hits=2)
        tracker.reset()

        # Simulate 3 frames of a moving blob
        detector = BlobDetector(min_area=50.0)
        for i in range(3):
            mask = np.zeros((200, 200), dtype=np.uint8)
            # Blob moves rightwards: x shifts by 10 each frame
            x_start = 50 + i * 10
            mask[50:80, x_start:x_start + 30] = 255

            blobs = detector.detect(mask)
            active_tracks = tracker.update(blobs)

            if i >= 1:
                # Should be confirmed on frame 2 & 3
                self.assertEqual(len(active_tracks), 1)
                self.assertEqual(active_tracks[0].track_id, 1)

    def test_baseline_pipeline_end_to_end(self):
        line = CountingLine(
            line_id="test_line",
            pt1=(0, 100),
            pt2=(200, 100),
        )
        pipeline = BaselinePipeline(
            counting_lines=[line],
            detector_kwargs={"min_area": 100.0},
            tracker_kwargs={"min_hits": 2, "max_distance": 50.0},
        )
        pipeline.reset()

        # Simulate 15 background frames to warm up MOG2
        bg_frame = np.zeros((200, 200, 3), dtype=np.uint8)
        for f in range(15):
            pipeline.process_frame(bg_frame)

        # Now simulate a moving vehicle moving down across y=100
        # From y=60 to y=140 in steps of 10 pixels
        crossing_detected = False
        for f, y in enumerate(range(60, 150, 10), start=16):
            frame = bg_frame.copy()
            frame[y:y + 30, 80:110] = 255  # Moving bright rectangle
            res = pipeline.process_frame(frame, frame_id=f)
            if res["crossing_events"]:
                crossing_detected = True

        # Ensure crossing was detected and total count is 1
        self.assertTrue(crossing_detected)
        self.assertEqual(line.total_count, 1)


if __name__ == "__main__":
    unittest.main()
