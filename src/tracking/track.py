"""
Track representation and state management for multi-object tracking.
Supports ByteTrack / SORT lifecycle with Kalman filtering and class stabilization.
"""

from enum import IntEnum
from typing import List, Optional, Tuple
import numpy as np

from .kalman_filter import KalmanFilter
from .class_stabilizer import MajorityVoteClassStabilizer


class TrackState(IntEnum):
    """Lifecycle states of a tracked object."""
    New = 0
    Tracked = 1
    Lost = 2
    Removed = 3


class BaseTrack:
    """Base class for tracks providing unique ID generation and state lifecycle."""

    _count: int = 0

    def __init__(self) -> None:
        self.track_id: int = 0
        self.is_activated: bool = False
        self.state: TrackState = TrackState.New
        self.history: List[Tuple[float, float]] = []
        self.frame_id: int = 0
        self.start_frame: int = 0
        self.tracklet_len: int = 0

    @classmethod
    def next_id(cls) -> int:
        cls._count += 1
        return cls._count

    @classmethod
    def reset_id(cls) -> None:
        cls._count = 0

    def mark_lost(self) -> None:
        self.state = TrackState.Lost

    def mark_removed(self) -> None:
        self.state = TrackState.Removed


class STrack(BaseTrack):
    """Single-object Track with Kalman state prediction, bounding box geometry,
    trajectory history, and majority-vote class stabilization.
    """

    shared_kalman = KalmanFilter()

    def __init__(
        self,
        tlwh: np.ndarray,
        score: float,
        class_id: int = 0,
        stabilizer_window: int = 15,
    ) -> None:
        """
        Args:
            tlwh: Bounding box in [top_left_x, top_left_y, width, height] format.
            score: Detection confidence score.
            class_id: Detected class identifier.
            stabilizer_window: Window size for majority-vote class stabilization.
        """
        super().__init__()
        self._tlwh = np.asarray(tlwh, dtype=np.float32)
        self.score = float(score)
        self.raw_class_id = int(class_id)
        self.class_stabilizer = MajorityVoteClassStabilizer(window_size=stabilizer_window)
        self.stabilized_class_id = self.class_stabilizer.update(self.raw_class_id, self.score)

        self.kalman_filter: Optional[KalmanFilter] = None
        self.mean: Optional[np.ndarray] = None
        self.covariance: Optional[np.ndarray] = None

    @property
    def class_id(self) -> int:
        """Stabilized class label."""
        return self.stabilized_class_id

    @property
    def tlwh(self) -> np.ndarray:
        """Get current bounding box in [top_left_x, top_left_y, width, height] format."""
        if self.mean is None:
            return self._tlwh.copy()
        ret = self.mean[:4].copy()
        ret[2] *= ret[3]  # w = aspect_ratio * h
        ret[:2] -= ret[2:] / 2.0  # x1 = center_x - w/2, y1 = center_y - h/2
        return ret

    @property
    def tlbr(self) -> np.ndarray:
        """Get current bounding box in [x1, y1, x2, y2] format."""
        box = self.tlwh
        return np.array([box[0], box[1], box[0] + box[2], box[1] + box[3]], dtype=np.float32)

    @property
    def bottom_center(self) -> Tuple[float, float]:
        """Road-contact anchor point (center_x, bottom_y)."""
        box = self.tlbr
        return float((box[0] + box[2]) / 2.0), float(box[3])

    @property
    def center(self) -> Tuple[float, float]:
        """Center point (center_x, center_y)."""
        box = self.tlbr
        return float((box[0] + box[2]) / 2.0), float((box[1] + box[3]) / 2.0)

    @staticmethod
    def tlwh_to_xyah(tlwh: np.ndarray) -> np.ndarray:
        """Convert [top_left_x, top_left_y, width, height] to [center_x, center_y, aspect_ratio, height]."""
        ret = np.asarray(tlwh, dtype=np.float32).copy()
        ret[:2] += ret[2:] / 2.0
        ret[2] /= max(1e-6, ret[3])
        return ret

    @staticmethod
    def tlbr_to_tlwh(tlbr: np.ndarray) -> np.ndarray:
        """Convert [x1, y1, x2, y2] to [x1, y1, width, height]."""
        ret = np.asarray(tlbr, dtype=np.float32).copy()
        ret[2] -= ret[0]
        ret[3] -= ret[1]
        return ret

    def predict(self) -> None:
        """Run Kalman filter prediction."""
        if self.mean is not None and self.covariance is not None and self.kalman_filter is not None:
            mean_state = self.mean.copy()
            if self.state != TrackState.Tracked:
                mean_state[7] = 0.0  # Suppress height change when lost
            self.mean, self.covariance = self.kalman_filter.predict(mean_state, self.covariance)

    def activate(self, kalman_filter: KalmanFilter, frame_id: int) -> None:
        """Start a new track.

        Args:
            kalman_filter: KalmanFilter instance.
            frame_id: Current frame index.
        """
        self.kalman_filter = kalman_filter
        self.track_id = self.next_id()
        self.mean, self.covariance = self.kalman_filter.initiate(self.tlwh_to_xyah(self._tlwh))

        self.tracklet_len = 0
        self.state = TrackState.Tracked
        if frame_id == 1:
            self.is_activated = True
        self.frame_id = frame_id
        self.start_frame = frame_id
        self.history.append(self.bottom_center)

    def re_activate(self, new_track: "STrack", frame_id: int, new_id: bool = False) -> None:
        """Re-activate a lost track with a new matched observation.

        Args:
            new_track: Observed track containing new bounding box and score.
            frame_id: Current frame index.
            new_id: Whether to assign a new track ID instead of preserving existing.
        """
        assert self.kalman_filter is not None
        assert self.mean is not None
        assert self.covariance is not None

        self.mean, self.covariance = self.kalman_filter.update(
            self.mean, self.covariance, self.tlwh_to_xyah(new_track.tlwh)
        )
        self.tracklet_len = 0
        self.state = TrackState.Tracked
        self.is_activated = True
        self.frame_id = frame_id
        if new_id:
            self.track_id = self.next_id()
        self.score = new_track.score
        self.raw_class_id = new_track.raw_class_id
        self.stabilized_class_id = self.class_stabilizer.update(self.raw_class_id, self.score)
        self.history.append(self.bottom_center)

    def update(self, new_track: "STrack", frame_id: int) -> None:
        """Update a currently tracked object with a new observation.

        Args:
            new_track: Observed track containing new bounding box and score.
            frame_id: Current frame index.
        """
        assert self.kalman_filter is not None
        assert self.mean is not None
        assert self.covariance is not None

        self.frame_id = frame_id
        self.tracklet_len += 1

        new_tlwh = new_track.tlwh
        self.mean, self.covariance = self.kalman_filter.update(
            self.mean, self.covariance, self.tlwh_to_xyah(new_tlwh)
        )
        self.state = TrackState.Tracked
        self.is_activated = True

        self.score = new_track.score
        self.raw_class_id = new_track.raw_class_id
        self.stabilized_class_id = self.class_stabilizer.update(self.raw_class_id, self.score)
        self.history.append(self.bottom_center)
