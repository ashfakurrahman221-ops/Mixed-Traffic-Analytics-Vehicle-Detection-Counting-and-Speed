"""
Classical Computer Vision Baseline Pipeline:
MOG2 background subtractor + morphological operations + contour blob tracking + virtual line counter.
"""

from typing import Dict, List, Optional, Tuple, Union
import numpy as np

from .background_subtractor import MOG2Subtractor
from .blob_detector import Blob, BlobDetector
from .blob_tracker import BlobTrack, BlobTracker
from ..analytics.line_counter import CountingLine, CrossingEvent


class BaselinePipeline:
    """Full classical baseline for traffic monitoring:
    segments foreground using MOG2, extracts blob contours, tracks blobs,
    and detects virtual line crossings without deep neural networks.
    """

    def __init__(
        self,
        counting_lines: Optional[List[CountingLine]] = None,
        subtractor_kwargs: Optional[dict] = None,
        detector_kwargs: Optional[dict] = None,
        tracker_kwargs: Optional[dict] = None,
    ) -> None:
        """
        Args:
            counting_lines: Optional list of CountingLine instances for flow monitoring.
            subtractor_kwargs: Parameters passed to MOG2Subtractor.
            detector_kwargs: Parameters passed to BlobDetector.
            tracker_kwargs: Parameters passed to BlobTracker.
        """
        sub_kw = subtractor_kwargs or {}
        det_kw = detector_kwargs or {}
        trk_kw = tracker_kwargs or {}

        self.subtractor = MOG2Subtractor(**sub_kw)
        self.detector = BlobDetector(**det_kw)
        self.tracker = BlobTracker(**trk_kw)
        self.counting_lines: List[CountingLine] = counting_lines or []
        self.frame_id = 0

    def add_counting_line(self, line: CountingLine) -> None:
        """Register a new virtual counting line."""
        self.counting_lines.append(line)

    def reset(self) -> None:
        """Reset state of tracker, lines, and frame counter."""
        self.tracker.reset()
        for line in self.counting_lines:
            line.reset()
        self.frame_id = 0

    def process_frame(
        self,
        frame: np.ndarray,
        frame_id: Optional[int] = None,
        timestamp: Optional[float] = None,
    ) -> Dict:
        """Process a single video frame through the classical CV baseline pipeline.

        Args:
            frame: BGR video frame.
            frame_id: Optional frame index.
            timestamp: Optional timestamp in seconds.

        Returns:
            result: Dictionary containing:
                - 'frame_id': int
                - 'fg_mask': np.ndarray (cleaned binary mask)
                - 'detected_blobs': List[Blob]
                - 'active_tracks': List[BlobTrack]
                - 'crossing_events': List[CrossingEvent]
                - 'line_counts': Dict[str, int]
        """
        if frame_id is not None:
            self.frame_id = frame_id
        else:
            self.frame_id += 1

        # 1. Background subtraction and morphology
        fg_mask = self.subtractor.apply(frame)

        # 2. Contour blob detection
        detected_blobs = self.detector.detect(fg_mask)

        # 3. Blob centroid tracking
        active_tracks = self.tracker.update(detected_blobs)

        # 4. Virtual line crossing detection
        new_events: List[CrossingEvent] = []
        for line in self.counting_lines:
            events = line.update_tracks(
                tracks=active_tracks,
                frame_id=self.frame_id,
                timestamp=timestamp,
            )
            new_events.extend(events)

        line_counts = {line.line_id: line.total_count for line in self.counting_lines}

        return {
            "frame_id": self.frame_id,
            "fg_mask": fg_mask,
            "detected_blobs": detected_blobs,
            "active_tracks": active_tracks,
            "crossing_events": new_events,
            "line_counts": line_counts,
        }
