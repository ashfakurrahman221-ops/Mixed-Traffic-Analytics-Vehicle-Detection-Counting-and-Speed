"""
Contour-based vehicle blob detector.
Extracts connected components from binary foreground masks and filters noise.
"""

from dataclasses import dataclass
from typing import List, Tuple
import cv2
import numpy as np


@dataclass
class Blob:
    """Detected foreground object representation."""
    centroid: Tuple[float, float]
    bbox_tlwh: Tuple[int, int, int, int]  # (x, y, w, h)
    bbox_tlbr: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    area: float
    contour: np.ndarray

    @property
    def bottom_center(self) -> Tuple[float, float]:
        """Road-contact point of the detected blob."""
        x1, _, x2, y2 = self.bbox_tlbr
        return (x1 + x2) / 2.0, float(y2)


class BlobDetector:
    """Detects and measures vehicle blobs from thresholded foreground masks."""

    def __init__(
        self,
        min_area: float = 300.0,
        max_area: float = 100000.0,
        min_width: int = 15,
        min_height: int = 15,
        max_aspect_ratio: float = 5.0,
    ) -> None:
        """
        Args:
            min_area: Minimum contour area in pixels to be considered a vehicle.
            max_area: Maximum contour area to reject large camera shake / illumination blobs.
            min_width: Minimum bounding box width.
            min_height: Minimum bounding box height.
            max_aspect_ratio: Maximum aspect ratio (w/h or h/w) to filter thin artifact lines.
        """
        self.min_area = min_area
        self.max_area = max_area
        self.min_width = min_width
        self.min_height = min_height
        self.max_aspect_ratio = max_aspect_ratio

    def detect(self, fg_mask: np.ndarray) -> List[Blob]:
        """Extract candidate vehicle blobs from a binary foreground mask.

        Args:
            fg_mask: Single-channel uint8 binary foreground image.

        Returns:
            blobs: List of validated Blob instances.
        """
        if fg_mask is None or fg_mask.size == 0:
            return []

        contours, _ = cv2.findContours(
            fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        blobs: List[Blob] = []
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < self.min_area or area > self.max_area:
                continue

            x, y, w, h = cv2.boundingRect(cnt)
            if w < self.min_width or h < self.min_height:
                continue

            aspect_ratio = max(w / max(1, h), h / max(1, w))
            if aspect_ratio > self.max_aspect_ratio:
                continue

            # Centroid from spatial moments
            moments = cv2.moments(cnt)
            if moments["m00"] > 1e-5:
                cx = float(moments["m10"] / moments["m00"])
                cy = float(moments["m01"] / moments["m00"])
            else:
                cx = float(x + w / 2.0)
                cy = float(y + h / 2.0)

            blob = Blob(
                centroid=(cx, cy),
                bbox_tlwh=(int(x), int(y), int(w), int(h)),
                bbox_tlbr=(int(x), int(y), int(x + w), int(y + h)),
                area=area,
                contour=cnt,
            )
            blobs.append(blob)

        return blobs
