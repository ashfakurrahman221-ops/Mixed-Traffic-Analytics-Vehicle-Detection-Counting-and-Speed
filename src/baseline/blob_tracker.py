"""
Centroid-based blob tracker for classical background subtraction pipelines.
Associates detected contours across frames using Euclidean distance and Hungarian assignment.
"""

from typing import List, Optional, Tuple
import numpy as np
from scipy.optimize import linear_sum_assignment

from .blob_detector import Blob


class BlobTrack:
    """Track record for a single moving blob object."""

    _count: int = 0

    def __init__(self, initial_blob: Blob, min_hits: int = 3) -> None:
        BlobTrack._count += 1
        self.track_id = BlobTrack._count
        self.min_hits = min_hits
        self.centroid = initial_blob.centroid
        self.bbox_tlwh = initial_blob.bbox_tlwh
        self.bbox_tlbr = initial_blob.bbox_tlbr
        self.area = initial_blob.area
        self.history: List[Tuple[float, float]] = [initial_blob.bottom_center]

        self.hits = 1
        self.age = 1
        self.time_since_update = 0

    @classmethod
    def reset_id(cls) -> None:
        cls._count = 0

    @property
    def is_confirmed(self) -> bool:
        """True if the track has been detected enough consecutive times."""
        return self.hits >= self.min_hits

    @property
    def bottom_center(self) -> Tuple[float, float]:
        """Current bottom-center ground contact coordinate."""
        return self.history[-1]

    def update(self, blob: Blob) -> None:
        """Update track state with a newly associated blob detection."""
        self.centroid = blob.centroid
        self.bbox_tlwh = blob.bbox_tlwh
        self.bbox_tlbr = blob.bbox_tlbr
        self.area = blob.area
        self.history.append(blob.bottom_center)
        self.hits += 1
        self.time_since_update = 0
        self.age += 1

    def mark_missed(self) -> None:
        """Mark track as unobserved in the current frame."""
        self.time_since_update += 1
        self.age += 1


class BlobTracker:
    """Tracks blobs across consecutive frames using centroid distance."""

    def __init__(
        self,
        max_distance: float = 80.0,
        max_age: int = 15,
        min_hits: int = 3,
    ) -> None:
        """
        Args:
            max_distance: Maximum pixel distance between centroids for valid association.
            max_age: Maximum frames a track can go undetected before being removed.
            min_hits: Consecutive detections required to confirm a track.
        """
        self.max_distance = float(max_distance)
        self.max_age = int(max_age)
        self.min_hits = int(min_hits)
        self.tracks: List[BlobTrack] = []

    def reset(self) -> None:
        """Reset all active tracks and track ID counter."""
        self.tracks.clear()
        BlobTrack.reset_id()

    def update(self, detected_blobs: List[Blob]) -> List[BlobTrack]:
        """Update tracks with detections from the current frame.

        Args:
            detected_blobs: List of Blob instances detected in the current frame.

        Returns:
            active_tracks: List of currently confirmed, active BlobTrack instances.
        """
        if not self.tracks:
            # Initialize tracks for all detections
            for blob in detected_blobs:
                self.tracks.append(BlobTrack(blob, min_hits=self.min_hits))
            return [t for t in self.tracks if t.is_confirmed]

        if not detected_blobs:
            # No detections, increment time_since_update for all tracks
            for track in self.tracks:
                track.mark_missed()
            self._prune_tracks()
            return [t for t in self.tracks if t.is_confirmed and t.time_since_update == 0]

        # Compute pairwise distance matrix between track centroids and blob centroids
        num_tracks = len(self.tracks)
        num_blobs = len(detected_blobs)
        cost_matrix = np.zeros((num_tracks, num_blobs), dtype=np.float32)

        for i, track in enumerate(self.tracks):
            tx, ty = track.centroid
            for j, blob in enumerate(detected_blobs):
                bx, by = blob.centroid
                dist = np.hypot(tx - bx, ty - by)
                cost_matrix[i, j] = dist

        # Hungarian assignment
        row_ind, col_ind = linear_sum_assignment(cost_matrix)

        matched_tracks = set()
        matched_blobs = set()

        for r, c in zip(row_ind, col_ind):
            if cost_matrix[r, c] <= self.max_distance:
                self.tracks[r].update(detected_blobs[c])
                matched_tracks.add(r)
                matched_blobs.add(c)

        # Mark unmatched tracks as missed
        for i, track in enumerate(self.tracks):
            if i not in matched_tracks:
                track.mark_missed()

        # Create new tracks for unmatched blobs
        for j, blob in enumerate(detected_blobs):
            if j not in matched_blobs:
                self.tracks.append(BlobTrack(blob, min_hits=self.min_hits))

        # Prune old / stale tracks
        self._prune_tracks()

        # Return confirmed tracks active in this frame
        return [t for t in self.tracks if t.is_confirmed and t.time_since_update == 0]

    def _prune_tracks(self) -> None:
        """Remove tracks that have exceeded max_age."""
        self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_age]
