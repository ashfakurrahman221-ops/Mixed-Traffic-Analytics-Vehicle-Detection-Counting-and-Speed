"""
Matching utilities for multi-object tracking.
Includes bounding box IoU calculation and linear sum assignment (Hungarian algorithm).
"""

from typing import List, Tuple
import numpy as np
from scipy.optimize import linear_sum_assignment


def bbox_ious(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise Intersection over Union (IoU) between two sets of bounding boxes.

    Args:
        boxes_a: Array of shape (N, 4) in [x1, y1, x2, y2] format.
        boxes_b: Array of shape (M, 4) in [x1, y1, x2, y2] format.

    Returns:
        ious: Array of shape (N, M) containing IoU values in [0, 1].
    """
    if boxes_a.size == 0 or boxes_b.size == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    boxes_a = np.ascontiguousarray(boxes_a, dtype=np.float32)
    boxes_b = np.ascontiguousarray(boxes_b, dtype=np.float32)

    # Coordinates
    a_x1, a_y1, a_x2, a_y2 = boxes_a[:, 0], boxes_a[:, 1], boxes_a[:, 2], boxes_a[:, 3]
    b_x1, b_y1, b_x2, b_y2 = boxes_b[:, 0], boxes_b[:, 1], boxes_b[:, 2], boxes_b[:, 3]

    # Areas
    a_area = np.maximum(0.0, a_x2 - a_x1) * np.maximum(0.0, a_y2 - a_y1)
    b_area = np.maximum(0.0, b_x2 - b_x1) * np.maximum(0.0, b_y2 - b_y1)

    # Broadcast intersections
    inter_x1 = np.maximum(a_x1[:, None], b_x1[None, :])
    inter_y1 = np.maximum(a_y1[:, None], b_y1[None, :])
    inter_x2 = np.minimum(a_x2[:, None], b_x2[None, :])
    inter_y2 = np.minimum(a_y2[:, None], b_y2[None, :])

    inter_w = np.maximum(0.0, inter_x2 - inter_x1)
    inter_h = np.maximum(0.0, inter_y2 - inter_y1)
    intersection = inter_w * inter_h

    union = a_area[:, None] + b_area[None, :] - intersection
    ious = np.zeros_like(intersection)
    valid_mask = union > 0
    ious[valid_mask] = intersection[valid_mask] / union[valid_mask]

    return ious


def iou_distance(atracks: list, btracks: list) -> np.ndarray:
    """Compute cost matrix based on 1 - IoU between two lists of tracks / detections.

    Args:
        atracks: List of tracks or objects with `.tlbr` property.
        btracks: List of tracks or objects with `.tlbr` property.

    Returns:
        cost_matrix: (N, M) matrix of (1 - IoU).
    """
    if len(atracks) == 0 or len(btracks) == 0:
        return np.zeros((len(atracks), len(btracks)), dtype=np.float32)

    atlbrs = np.array([track.tlbr for track in atracks], dtype=np.float32)
    btlbrs = np.array([track.tlbr for track in btracks], dtype=np.float32)

    ious = bbox_ious(atlbrs, btlbrs)
    cost_matrix = 1.0 - ious
    return cost_matrix


def linear_assignment(
    cost_matrix: np.ndarray, thresh: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Perform optimal linear sum assignment with cost thresholding.

    Args:
        cost_matrix: 2D array of shape (N, M) representing assignment costs.
        thresh: Maximum allowed cost for an assignment to be valid.

    Returns:
        matches: Array of shape (K, 2) with matched (row_idx, col_idx).
        unmatched_a: 1D array of unmatched row indices.
        unmatched_b: 1D array of unmatched column indices.
    """
    if cost_matrix.size == 0:
        return (
            np.empty((0, 2), dtype=int),
            np.arange(cost_matrix.shape[0], dtype=int),
            np.arange(cost_matrix.shape[1], dtype=int),
        )

    # Scipy Hungarian assignment
    row_ind, col_ind = linear_sum_assignment(cost_matrix)

    matches = []
    unmatched_a = list(range(cost_matrix.shape[0]))
    unmatched_b = list(range(cost_matrix.shape[1]))

    for r, c in zip(row_ind, col_ind):
        if cost_matrix[r, c] <= thresh:
            matches.append([r, c])
            if r in unmatched_a:
                unmatched_a.remove(r)
            if c in unmatched_b:
                unmatched_b.remove(c)

    if len(matches) == 0:
        matches_arr = np.empty((0, 2), dtype=int)
    else:
        matches_arr = np.array(matches, dtype=int)

    return matches_arr, np.array(unmatched_a, dtype=int), np.array(unmatched_b, dtype=int)
