"""
Object Detection Evaluation Metrics (mAP@0.5 and mAP@[0.5:0.95]).
Implements standard PASCAL VOC and COCO precision-recall curve integration.
"""

from __future__ import annotations

import collections
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np


def compute_iou(box1: np.ndarray, box2: np.ndarray) -> float:
    """
    Compute Intersection over Union (IoU) of two boxes [x1, y1, x2, y2].
    """
    x1 = max(float(box1[0]), float(box2[0]))
    y1 = max(float(box1[1]), float(box2[1]))
    x2 = min(float(box1[2]), float(box2[2]))
    y2 = min(float(box1[3]), float(box2[3]))

    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter_area = inter_w * inter_h

    area1 = max(0.0, float(box1[2] - box1[0])) * max(0.0, float(box1[3] - box1[1]))
    area2 = max(0.0, float(box2[2] - box2[0])) * max(0.0, float(box2[3] - box2[1]))

    union_area = area1 + area2 - inter_area
    if union_area <= 0.0:
        return 0.0
    return inter_area / union_area


def compute_box_matrix_iou(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    """
    Compute pairwise IoU matrix between N boxes and M boxes.
    
    Args:
        boxes1: (N, 4) [x1, y1, x2, y2]
        boxes2: (M, 4) [x1, y1, x2, y2]

    Returns:
        (N, M) IoU matrix.
    """
    if len(boxes1) == 0 or len(boxes2) == 0:
        return np.zeros((len(boxes1), len(boxes2)), dtype=np.float32)

    b1_x1, b1_y1, b1_x2, b1_y2 = boxes1[:, 0], boxes1[:, 1], boxes1[:, 2], boxes1[:, 3]
    b2_x1, b2_y1, b2_x2, b2_y2 = boxes2[:, 0], boxes2[:, 1], boxes2[:, 2], boxes2[:, 3]

    inter_x1 = np.maximum(b1_x1[:, None], b2_x1[None, :])
    inter_y1 = np.maximum(b1_y1[:, None], b2_y1[None, :])
    inter_x2 = np.minimum(b1_x2[:, None], b2_x2[None, :])
    inter_y2 = np.minimum(b1_y2[:, None], b2_y2[None, :])

    inter_w = np.maximum(0.0, inter_x2 - inter_x1)
    inter_h = np.maximum(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area1 = (b1_x2 - b1_x1) * (b1_y2 - b1_y1)
    area2 = (b2_x2 - b2_x1) * (b2_y2 - b2_y1)

    union = area1[:, None] + area2[None, :] - inter_area
    union = np.maximum(union, 1e-8)
    return inter_area / union


@dataclass
class DetectionPrediction:
    """Predicted bounding box detection."""

    image_id: Union[int, str]
    bbox: Tuple[float, float, float, float]  # (x1, y1, x2, y2)
    confidence: float
    class_id: Union[int, str]


@dataclass
class DetectionGroundTruth:
    """Ground truth bounding box."""

    image_id: Union[int, str]
    bbox: Tuple[float, float, float, float]  # (x1, y1, x2, y2)
    class_id: Union[int, str]
    is_ignored: bool = False


@dataclass
class MAPResult:
    """Comprehensive mAP evaluation metrics result."""

    map50: float
    map50_95: Optional[float] = None
    class_aps: Dict[str, float] = field(default_factory=dict)
    class_precisions: Dict[str, float] = field(default_factory=dict)
    class_recalls: Dict[str, float] = field(default_factory=dict)
    total_predictions: int = 0
    total_ground_truths: int = 0
    total_tp: int = 0
    total_fp: int = 0
    total_fn: int = 0

    def summary(self) -> Dict[str, Any]:
        return {
            "mAP@0.5": round(self.map50, 4),
            "mAP@[0.5:0.95]": round(self.map50_95, 4) if self.map50_95 is not None else None,
            "total_tp": self.total_tp,
            "total_fp": self.total_fp,
            "total_fn": self.total_fn,
            "class_aps": {k: round(v, 4) for k, v in self.class_aps.items()},
        }


class MAPCalculator:
    """
    Calculator for Mean Average Precision (mAP) supporting mAP@0.5 and mAP@[0.5:0.95].
    """

    def __init__(
        self,
        iou_threshold: float = 0.50,
        interpolation: str = "continuous",  # "continuous" (COCO/VOC2010+) or "11point" (VOC2007)
    ) -> None:
        self.iou_threshold = iou_threshold
        self.interpolation = interpolation

    def compute_average_precision(
        self,
        precisions: np.ndarray,
        recalls: np.ndarray,
    ) -> float:
        """
        Compute Average Precision (AP) from precision-recall curve.
        """
        if len(precisions) == 0 or len(recalls) == 0:
            return 0.0

        if self.interpolation == "11point":
            ap = 0.0
            for t in np.linspace(0.0, 1.0, 11):
                p = precisions[recalls >= t]
                p_max = np.max(p) if len(p) > 0 else 0.0
                ap += p_max / 11.0
            return float(ap)
        else:
            # Continuous interpolation: append sentinel values
            mrec = np.concatenate(([0.0], recalls, [1.0]))
            mpre = np.concatenate(([0.0], precisions, [0.0]))

            # Make precision monotonically decreasing
            for i in range(len(mpre) - 2, -1, -1):
                mpre[i] = max(mpre[i], mpre[i + 1])

            # Find points where recall changes
            i = np.where(mrec[1:] != mrec[:-1])[0]
            ap = np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1])
            return float(ap)

    def evaluate(
        self,
        predictions: List[DetectionPrediction],
        ground_truths: List[DetectionGroundTruth],
        compute_coco_range: bool = False,
    ) -> MAPResult:
        """
        Evaluate mAP over all classes.

        Args:
            predictions: List of DetectionPrediction instances.
            ground_truths: List of DetectionGroundTruth instances.
            compute_coco_range: If True, also compute mAP@[0.5:0.95] with step 0.05.

        Returns:
            MAPResult instance.
        """
        if compute_coco_range:
            iou_thresholds = np.linspace(0.50, 0.95, 10)
        else:
            iou_thresholds = np.array([self.iou_threshold])

        # Group GT by class and image_id
        gt_by_class: Dict[str, Dict[Union[int, str], List[DetectionGroundTruth]]] = collections.defaultdict(
            lambda: collections.defaultdict(list)
        )
        for gt in ground_truths:
            cls_key = str(gt.class_id)
            gt_by_class[cls_key][gt.image_id].append(gt)

        # Group predictions by class
        preds_by_class: Dict[str, List[DetectionPrediction]] = collections.defaultdict(list)
        for pred in predictions:
            preds_by_class[str(pred.class_id)].append(pred)

        # All unique classes present in either GT or predictions
        all_classes = sorted(set(list(gt_by_class.keys()) + list(preds_by_class.keys())))

        aps_per_threshold: List[Dict[str, float]] = []
        class_precisions: Dict[str, float] = {}
        class_recalls: Dict[str, float] = {}
        overall_tp, overall_fp, overall_fn = 0, 0, 0

        for iou_thresh in iou_thresholds:
            class_aps: Dict[str, float] = {}

            for cls_key in all_classes:
                cls_preds = sorted(preds_by_class[cls_key], key=lambda x: x.confidence, reverse=True)
                cls_gts = gt_by_class[cls_key]

                # Count valid (non-ignored) GTs for this class
                num_gts = sum(
                    sum(1 for g in gts if not g.is_ignored)
                    for gts in cls_gts.values()
                )

                if num_gts == 0:
                    # No GT for this class
                    if len(cls_preds) > 0:
                        class_aps[cls_key] = 0.0
                    continue

                if len(cls_preds) == 0:
                    class_aps[cls_key] = 0.0
                    continue

                tp = np.zeros(len(cls_preds), dtype=float)
                fp = np.zeros(len(cls_preds), dtype=float)

                # Keep track of matched GTs: image_id -> set of matched GT indices
                matched_gt: Dict[Union[int, str], set] = collections.defaultdict(set)

                for p_idx, pred in enumerate(cls_preds):
                    img_gts = cls_gts.get(pred.image_id, [])
                    if not img_gts:
                        fp[p_idx] = 1.0
                        continue

                    best_iou = -1.0
                    best_gt_idx = -1

                    for g_idx, gt in enumerate(img_gts):
                        iou = compute_iou(np.array(pred.bbox), np.array(gt.bbox))
                        if iou > best_iou:
                            best_iou = iou
                            best_gt_idx = g_idx

                    if best_iou >= iou_thresh:
                        if not img_gts[best_gt_idx].is_ignored:
                            if best_gt_idx not in matched_gt[pred.image_id]:
                                tp[p_idx] = 1.0
                                matched_gt[pred.image_id].add(best_gt_idx)
                            else:
                                fp[p_idx] = 1.0  # Duplicate detection
                    else:
                        fp[p_idx] = 1.0

                cum_tp = np.cumsum(tp)
                cum_fp = np.cumsum(fp)
                recalls = cum_tp / max(1, num_gts)
                precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1e-8)

                ap = self.compute_average_precision(precisions, recalls)
                class_aps[cls_key] = ap

                # For the primary threshold, record precision/recall and totals
                if np.isclose(iou_thresh, self.iou_threshold):
                    class_precisions[cls_key] = float(precisions[-1]) if len(precisions) > 0 else 0.0
                    class_recalls[cls_key] = float(recalls[-1]) if len(recalls) > 0 else 0.0
                    c_tp = int(np.sum(tp))
                    c_fp = int(np.sum(fp))
                    c_fn = max(0, num_gts - c_tp)
                    overall_tp += c_tp
                    overall_fp += c_fp
                    overall_fn += c_fn

            aps_per_threshold.append(class_aps)

        # Primary mAP@0.5
        primary_aps = aps_per_threshold[0]
        map50 = float(np.mean(list(primary_aps.values()))) if primary_aps else 0.0

        map50_95 = None
        if compute_coco_range and len(aps_per_threshold) > 1:
            all_threshold_means = [
                float(np.mean(list(t_aps.values()))) if t_aps else 0.0
                for t_aps in aps_per_threshold
            ]
            map50_95 = float(np.mean(all_threshold_means))

        return MAPResult(
            map50=map50,
            map50_95=map50_95,
            class_aps=primary_aps,
            class_precisions=class_precisions,
            class_recalls=class_recalls,
            total_predictions=len(predictions),
            total_ground_truths=len(ground_truths),
            total_tp=overall_tp,
            total_fp=overall_fp,
            total_fn=overall_fn,
        )
