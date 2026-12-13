"""
Kalman filter speed estimation module in real-world metric space (km/h).
Integrates homography road-plane projection and a 2D kinematic Kalman filter
(constant velocity model with acceleration process noise) to yield smooth, accurate speeds.
"""

from typing import Dict, List, Optional, Tuple, Union
import numpy as np

from .homography import HomographyTransformer


class MetricTrackKalman:
    """Kalman filter for a single track operating in metric road coordinates [X, Y, Vx, Vy]."""

    def __init__(self, init_pos: Tuple[float, float], fps: float = 30.0, accel_std: float = 2.0, meas_std: float = 0.5) -> None:
        """
        Args:
            init_pos: Initial (X, Y) coordinate in meters.
            fps: Frame rate of the video.
            accel_std: Expected object acceleration standard deviation in m/s^2.
            meas_std: Measurement noise standard deviation in meters.
        """
        self.fps = max(1.0, float(fps))
        self.dt = 1.0 / self.fps

        # State: [X, Y, Vx, Vy]^T
        self.state = np.array([init_pos[0], init_pos[1], 0.0, 0.0], dtype=np.float64)

        # Transition matrix F
        self.F = np.array([
            [1.0, 0.0, self.dt, 0.0],
            [0.0, 1.0, 0.0, self.dt],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ], dtype=np.float64)

        # Measurement matrix H
        self.H = np.array([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
        ], dtype=np.float64)

        # Process noise covariance Q (continuous white noise acceleration model)
        dt2 = self.dt ** 2
        dt3 = self.dt ** 3 / 2.0
        dt4 = self.dt ** 4 / 4.0
        q_pos_vel = accel_std ** 2
        self.Q = q_pos_vel * np.array([
            [dt4, 0.0, dt3, 0.0],
            [0.0, dt4, 0.0, dt3],
            [dt3, 0.0, dt2, 0.0],
            [0.0, dt3, 0.0, dt2],
        ], dtype=np.float64)

        # Measurement noise covariance R
        self.R = np.eye(2, dtype=np.float64) * (meas_std ** 2)

        # Estimation error covariance P
        self.P = np.diag([meas_std ** 2, meas_std ** 2, 5.0 ** 2, 5.0 ** 2]).astype(np.float64)

        self.updates_count = 1
        self.speeds_kmh: List[float] = []

    def predict(self) -> np.ndarray:
        """Prediction step."""
        self.state = np.dot(self.F, self.state)
        self.P = np.dot(np.dot(self.F, self.P), self.F.T) + self.Q
        return self.state

    def update(self, pos: Tuple[float, float]) -> float:
        """Update step with new metric measurement (X, Y).

        Returns:
            Current speed estimate in km/h.
        """
        self.predict()

        z = np.array([pos[0], pos[1]], dtype=np.float64)
        y = z - np.dot(self.H, self.state)  # Innovation
        S = np.dot(np.dot(self.H, self.P), self.H.T) + self.R
        K = np.dot(np.dot(self.P, self.H.T), np.linalg.inv(S))

        self.state = self.state + np.dot(K, y)
        I = np.eye(4, dtype=np.float64)
        self.P = np.dot(I - np.dot(K, self.H), self.P)

        self.updates_count += 1

        # Compute speed magnitude: v = sqrt(Vx^2 + Vy^2) in m/s -> km/h
        vx = self.state[2]
        vy = self.state[3]
        v_ms = np.hypot(vx, vy)
        v_kmh = float(v_ms * 3.6)

        # Clamping for tiny stationary drift
        if v_kmh < 0.8:
            v_kmh = 0.0

        self.speeds_kmh.append(v_kmh)
        return v_kmh

    @property
    def current_speed_kmh(self) -> float:
        """Most recent estimated speed in km/h."""
        if not self.speeds_kmh:
            return 0.0
        return self.speeds_kmh[-1]

    @property
    def smoothed_speed_kmh(self) -> float:
        """Median or moving average speed over recent observations."""
        if not self.speeds_kmh:
            return 0.0
        window = self.speeds_kmh[-min(len(self.speeds_kmh), 10):]
        return float(np.median(window))


class SpeedEstimator:
    """Multi-track velocity and speed estimator in km/h using Homography and Kalman Filtering."""

    def __init__(
        self,
        homography: HomographyTransformer,
        fps: float = 30.0,
        accel_std: float = 2.0,
        meas_std: float = 0.5,
        min_hits_for_speed: int = 3,
    ) -> None:
        """
        Args:
            homography: Configured HomographyTransformer mapping pixel space to road space (meters).
            fps: Video frames per second.
            accel_std: Object acceleration standard deviation (m/s^2).
            meas_std: Measurement noise standard deviation (meters).
            min_hits_for_speed: Minimum number of consecutive detections before reporting valid speed.
        """
        self.homography = homography
        self.fps = float(fps)
        self.accel_std = accel_std
        self.meas_std = meas_std
        self.min_hits_for_speed = min_hits_for_speed

        self.track_filters: Dict[int, MetricTrackKalman] = {}
        self.track_last_frame: Dict[int, int] = {}

    def update_track(
        self,
        track_id: int,
        bbox: Union[np.ndarray, List[float]],
        frame_id: int,
        anchor: str = "bottom_center",
    ) -> Optional[float]:
        """Update speed estimate for a track using its bounding box [x1, y1, x2, y2].

        Args:
            track_id: Track unique identifier.
            bbox: Bounding box [x1, y1, x2, y2].
            frame_id: Frame number.
            anchor: Bbox anchor for ground contact ('bottom_center').

        Returns:
            Estimated speed in km/h, or None if track has fewer than min_hits_for_speed hits.
        """
        # Transform image contact point to metric road plane (meters)
        metric_pos = self.homography.transform_track_contact_point(bbox, anchor=anchor)

        if track_id not in self.track_filters:
            self.track_filters[track_id] = MetricTrackKalman(
                init_pos=metric_pos,
                fps=self.fps,
                accel_std=self.accel_std,
                meas_std=self.meas_std,
            )
            self.track_last_frame[track_id] = frame_id
            return None

        tracker = self.track_filters[track_id]
        self.track_last_frame[track_id] = frame_id
        speed_kmh = tracker.update(metric_pos)

        if tracker.updates_count < self.min_hits_for_speed:
            return None

        return tracker.smoothed_speed_kmh

    def get_speed(self, track_id: int) -> Optional[float]:
        """Get the current smoothed speed in km/h for a given track ID."""
        tracker = self.track_filters.get(track_id)
        if tracker is None or tracker.updates_count < self.min_hits_for_speed:
            return None
        return tracker.smoothed_speed_kmh

    def clean_old_tracks(self, current_frame_id: int, max_age: int = 60) -> None:
        """Remove state for tracks that have not been observed recently."""
        stale_ids = [
            tid for tid, last_fid in self.track_last_frame.items()
            if current_frame_id - last_fid > max_age
        ]
        for tid in stale_ids:
            self.track_filters.pop(tid, None)
            self.track_last_frame.pop(tid, None)

    def reset(self) -> None:
        """Reset all tracked filters."""
        self.track_filters.clear()
        self.track_last_frame.clear()
