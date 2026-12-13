"""
Kalman Filter for Object Tracking (ByteTrack / SORT format).

State vector (8-dim):
    [x, y, a, h, vx, vy, va, vh]
where:
    (x, y): center position of the bounding box
    a: aspect ratio (width / height)
    h: bounding box height
    (vx, vy, va, vh): respective velocities

Measurement vector (4-dim):
    [x, y, a, h]
"""

from typing import Tuple
import numpy as np


class KalmanFilter:
    """A standard Kalman filter for tracking bounding boxes in image space."""

    def __init__(self) -> None:
        ndim = 4
        dt = 1.0

        # State transition matrix F (8x8)
        self._motion_mat = np.eye(2 * ndim, 2 * ndim)
        for i in range(ndim):
            self._motion_mat[i, ndim + i] = dt

        # Measurement projection matrix H (4x8)
        self._update_mat = np.eye(ndim, 2 * ndim)

        # Motion and measurement noise weights (following ByteTrack standard)
        self._std_weight_position = 1.0 / 20
        self._std_weight_velocity = 1.0 / 160

    def initiate(self, measurement: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Create track from unassociated measurement.

        Args:
            measurement: Bounding box coordinates [x, y, a, h] with center position (x, y),
                         aspect ratio a, and height h.

        Returns:
            mean: The 8-dimensional mean vector of the new track.
            covariance: The 8x8 covariance matrix of the new track.
        """
        mean_pos = measurement
        mean_vel = np.zeros_like(mean_pos)
        mean = np.r_[mean_pos, mean_vel]

        std = [
            2 * self._std_weight_position * measurement[3],
            2 * self._std_weight_position * measurement[3],
            1e-2,
            2 * self._std_weight_position * measurement[3],
            10 * self._std_weight_velocity * measurement[3],
            10 * self._std_weight_velocity * measurement[3],
            1e-5,
            10 * self._std_weight_velocity * measurement[3],
        ]
        covariance = np.diag(np.square(std))
        return mean, covariance

    def predict(self, mean: np.ndarray, covariance: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Run Kalman filter prediction step.

        Args:
            mean: The 8-dimensional mean vector of the object state at the previous time step.
            covariance: The 8x8 covariance matrix of the object state at the previous time step.

        Returns:
            mean: The 8-dimensional predicted state mean.
            covariance: The 8x8 predicted state covariance.
        """
        std_pos = [
            self._std_weight_position * mean[3],
            self._std_weight_position * mean[3],
            1e-2,
            self._std_weight_position * mean[3],
        ]
        std_vel = [
            self._std_weight_velocity * mean[3],
            self._std_weight_velocity * mean[3],
            1e-5,
            self._std_weight_velocity * mean[3],
        ]
        motion_cov = np.diag(np.square(np.r_[std_pos, std_vel]))

        mean = np.dot(self._motion_mat, mean)
        covariance = (
            np.linalg.multi_dot((self._motion_mat, covariance, self._motion_mat.T))
            + motion_cov
        )
        return mean, covariance

    def project(self, mean: np.ndarray, covariance: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Project state distribution to measurement space.

        Args:
            mean: The 8-dimensional state mean vector.
            covariance: The 8x8 state covariance matrix.

        Returns:
            mean: The 4-dimensional projected mean vector.
            covariance: The 4x4 projected innovation covariance matrix.
        """
        std = [
            self._std_weight_position * mean[3],
            self._std_weight_position * mean[3],
            1e-1,
            self._std_weight_position * mean[3],
        ]
        innovation_cov = np.diag(np.square(std))

        mean = np.dot(self._update_mat, mean)
        covariance = (
            np.linalg.multi_dot((self._update_mat, covariance, self._update_mat.T))
            + innovation_cov
        )
        return mean, covariance

    def update(
        self, mean: np.ndarray, covariance: np.ndarray, measurement: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Run Kalman filter update step with a new measurement.

        Args:
            mean: The predicted state mean vector (8-dim).
            covariance: The predicted state covariance matrix (8x8).
            measurement: The 4-dimensional measurement vector [x, y, a, h].

        Returns:
            mean: The updated state mean vector.
            covariance: The updated state covariance matrix.
        """
        projected_mean, projected_cov = self.project(mean, covariance)

        # Kalman gain: K = Cov * H^T * inv(Projected_Cov)
        # Using solve for numerical stability: solve(A, B) = A^-1 * B
        chol_factor = np.linalg.cholesky(projected_cov)
        kalman_gain = np.linalg.solve(
            chol_factor,
            np.dot(covariance, self._update_mat.T).T,
        )
        kalman_gain = np.linalg.solve(chol_factor.T, kalman_gain).T

        innovation = measurement - projected_mean
        new_mean = mean + np.dot(innovation, kalman_gain.T)
        new_covariance = covariance - np.linalg.multi_dot(
            (kalman_gain, projected_cov, kalman_gain.T)
        )
        return new_mean, new_covariance
