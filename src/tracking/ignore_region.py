"""
Ignore-region polygon filtering for multi-object tracking.
Filters out false positive detections and spurious tracks occurring in non-traversable
or irrelevant image zones (e.g. sidewalks, sky, occluded roadside areas).
"""

from typing import List, Optional, Tuple, Union
import cv2
import numpy as np


class IgnoreRegionFilter:
    """Filters points, bounding boxes, or detections against a set of exclusion polygons."""

    def __init__(self, polygons: Optional[List[Union[np.ndarray, List[Tuple[float, float]]]]] = None) -> None:
        """
        Args:
            polygons: Optional list of 2D polygon vertices. Each polygon is an array of shape (N, 2)
                      or a list of (x, y) coordinate pairs.
        """
        self.polygons: List[np.ndarray] = []
        if polygons is not None:
            for poly in polygons:
                self.add_polygon(poly)

    def add_polygon(self, polygon: Union[np.ndarray, List[Tuple[float, float]]]) -> None:
        """Add an ignore polygon to the filter.

        Args:
            polygon: Vertices of polygon as shape (N, 2) or list of (x, y).
        """
        poly_arr = np.asarray(polygon, dtype=np.float32)
        if poly_arr.ndim != 2 or poly_arr.shape[1] != 2:
            raise ValueError(f"Polygon must have shape (N, 2), got {poly_arr.shape}")
        if len(poly_arr) < 3:
            raise ValueError("Polygon must have at least 3 vertices.")
        self.polygons.append(poly_arr)

    def is_point_ignored(self, point: Tuple[float, float]) -> bool:
        """Check if a 2D point (x, y) falls inside any ignore polygon.

        Args:
            point: Tuple of (x, y) coordinates.

        Returns:
            True if the point lies inside or on the boundary of an ignore region.
        """
        if not self.polygons:
            return False

        pt = (float(point[0]), float(point[1]))
        for poly in self.polygons:
            # cv2.pointPolygonTest: returns > 0 for inside, 0 on edge, < 0 outside
            dist = cv2.pointPolygonTest(poly, pt, measureDist=False)
            if dist >= 0:
                return True
        return False

    def is_bbox_ignored(
        self, bbox: Union[np.ndarray, List[float]], point_mode: str = "bottom_center"
    ) -> bool:
        """Check if a bounding box [x1, y1, x2, y2] falls within an ignore region.

        Args:
            bbox: Bounding box in [x1, y1, x2, y2] format.
            point_mode: How to represent the box position:
                - 'bottom_center': ((x1+x2)/2, y2), optimal for road contact point.
                - 'center': ((x1+x2)/2, (y1+y2)/2).
                - 'top_center': ((x1+x2)/2, y1).

        Returns:
            True if the selected anchor point falls inside an ignore region.
        """
        if not self.polygons:
            return False

        x1, y1, x2, y2 = bbox[0], bbox[1], bbox[2], bbox[3]
        if point_mode == "bottom_center":
            anchor = ((x1 + x2) / 2.0, float(y2))
        elif point_mode == "center":
            anchor = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
        elif point_mode == "top_center":
            anchor = ((x1 + x2) / 2.0, float(y1))
        else:
            raise ValueError(f"Unsupported point_mode: {point_mode}")

        return self.is_point_ignored(anchor)

    def filter_detections(
        self,
        detections: np.ndarray,
        point_mode: str = "bottom_center",
    ) -> np.ndarray:
        """Filter out detections whose anchor points fall within any ignore polygon.

        Args:
            detections: Array of shape (N, 5+) where the first 4 columns are [x1, y1, x2, y2].
            point_mode: Reference anchor point ('bottom_center', 'center').

        Returns:
            Filtered detections array containing only valid detections outside ignore regions.
        """
        if not self.polygons or len(detections) == 0:
            return detections

        keep_indices = []
        for i, det in enumerate(detections):
            if not self.is_bbox_ignored(det[:4], point_mode=point_mode):
                keep_indices.append(i)

        if not keep_indices:
            return np.empty((0, detections.shape[1]), dtype=detections.dtype)
        return detections[keep_indices]

    def create_mask(self, height: int, width: int) -> np.ndarray:
        """Generate a binary mask where ignore regions are 255 and valid regions are 0.

        Args:
            height: Image height.
            width: Image width.

        Returns:
            uint8 binary mask of shape (height, width).
        """
        mask = np.zeros((height, width), dtype=np.uint8)
        for poly in self.polygons:
            pts = poly.astype(np.int32).reshape((-1, 1, 2))
            cv2.fillPoly(mask, [pts], 255)
        return mask
