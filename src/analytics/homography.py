"""
Homography road-plane transformation module.
Maps pixel coordinates in 2D perspective camera views to 2D metric ground plane coordinates (meters).
"""

from typing import List, Optional, Tuple, Union
import cv2
import numpy as np


class HomographyTransformer:
    """Computes and applies projective perspective transformation (homography)
    between camera image space (pixels) and road/ground plane space (meters).
    """

    def __init__(
        self,
        src_points: Optional[Union[np.ndarray, List[Tuple[float, float]]]] = None,
        dst_points: Optional[Union[np.ndarray, List[Tuple[float, float]]]] = None,
        homography_matrix: Optional[np.ndarray] = None,
    ) -> None:
        """
        Args:
            src_points: 4 or more corresponding points in image pixel coordinates [(x, y), ...].
            dst_points: 4 or more corresponding points in real-world metric ground plane coordinates [(X_m, Y_m), ...].
            homography_matrix: Pre-computed 3x3 homography transformation matrix.
        """
        self.H: Optional[np.ndarray] = None
        self.H_inv: Optional[np.ndarray] = None

        if homography_matrix is not None:
            self.set_matrix(homography_matrix)
        elif src_points is not None and dst_points is not None:
            self.compute_from_points(src_points, dst_points)

    def compute_from_points(
        self,
        src_points: Union[np.ndarray, List[Tuple[float, float]]],
        dst_points: Union[np.ndarray, List[Tuple[float, float]]],
    ) -> np.ndarray:
        """Compute the 3x3 homography matrix from corresponding point pairs.

        Args:
            src_points: Source image points [(u, v), ...].
            dst_points: Destination metric points [(X, Y), ...].

        Returns:
            H: 3x3 homography matrix.
        """
        src = np.asarray(src_points, dtype=np.float32)
        dst = np.asarray(dst_points, dtype=np.float32)

        if len(src) < 4 or len(dst) < 4:
            raise ValueError("At least 4 point correspondences are required to compute homography.")
        if len(src) != len(dst):
            raise ValueError(f"Mismatch in point count: {len(src)} src vs {len(dst)} dst.")

        if len(src) == 4:
            H = cv2.getPerspectiveTransform(src, dst)
        else:
            H, _ = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)

        self.set_matrix(H)
        return H

    def set_matrix(self, H: np.ndarray) -> None:
        """Set precomputed homography matrix and its inverse."""
        H = np.asarray(H, dtype=np.float64)
        if H.shape != (3, 3):
            raise ValueError(f"Homography matrix must be 3x3, got {H.shape}")
        if np.abs(np.linalg.det(H)) < 1e-12:
            raise ValueError("Homography matrix is singular or near-singular.")
        self.H = H
        self.H_inv = np.linalg.inv(H)

    def transform_point(self, x: float, y: float) -> Tuple[float, float]:
        """Transform a single 2D pixel coordinate (x, y) to metric ground coordinate (X_m, Y_m).

        Args:
            x: Pixel x coordinate.
            y: Pixel y coordinate.

        Returns:
            (X_m, Y_m): Metric coordinates on ground plane in meters.
        """
        if self.H is None:
            raise RuntimeError("Homography matrix has not been initialized.")

        pt = np.array([float(x), float(y), 1.0], dtype=np.float64)
        transformed = np.dot(self.H, pt)
        w = transformed[2]
        if np.abs(w) < 1e-8:
            w = 1e-8 if w >= 0 else -1e-8

        return float(transformed[0] / w), float(transformed[1] / w)

    def transform_points(self, points: Union[np.ndarray, List[Tuple[float, float]]]) -> np.ndarray:
        """Transform an array of 2D points from pixel space to metric ground space.

        Args:
            points: Array of shape (N, 2) in image pixels.

        Returns:
            Array of shape (N, 2) in real-world meters.
        """
        if self.H is None:
            raise RuntimeError("Homography matrix has not been initialized.")

        pts = np.asarray(points, dtype=np.float32)
        if pts.size == 0:
            return np.empty((0, 2), dtype=np.float32)

        pts_reshaped = pts.reshape(-1, 1, 2)
        transformed = cv2.perspectiveTransform(pts_reshaped, self.H)
        return transformed.reshape(-1, 2)

    def inverse_transform_point(self, X_m: float, Y_m: float) -> Tuple[float, float]:
        """Map real-world metric coordinates back to image pixel space.

        Args:
            X_m: Ground plane X in meters.
            Y_m: Ground plane Y in meters.

        Returns:
            (x, y): Pixel coordinates.
        """
        if self.H_inv is None:
            raise RuntimeError("Homography matrix has not been initialized.")

        pt = np.array([float(X_m), float(Y_m), 1.0], dtype=np.float64)
        transformed = np.dot(self.H_inv, pt)
        w = transformed[2]
        if np.abs(w) < 1e-8:
            w = 1e-8 if w >= 0 else -1e-8

        return float(transformed[0] / w), float(transformed[1] / w)

    def transform_track_contact_point(
        self, bbox: Union[np.ndarray, List[float]], anchor: str = "bottom_center"
    ) -> Tuple[float, float]:
        """Extract the road-contact point of a bounding box [x1, y1, x2, y2]
        and project it to ground-plane metric coordinates.

        Args:
            bbox: Bounding box [x1, y1, x2, y2].
            anchor: 'bottom_center' (recommended for vehicles) or 'center'.

        Returns:
            (X_m, Y_m): Ground plane position in meters.
        """
        x1, y1, x2, y2 = bbox[0], bbox[1], bbox[2], bbox[3]
        if anchor == "bottom_center":
            px = (x1 + x2) / 2.0
            py = float(y2)
        elif anchor == "center":
            px = (x1 + x2) / 2.0
            py = (y1 + y2) / 2.0
        else:
            raise ValueError(f"Unknown anchor mode: {anchor}")

        return self.transform_point(px, py)
