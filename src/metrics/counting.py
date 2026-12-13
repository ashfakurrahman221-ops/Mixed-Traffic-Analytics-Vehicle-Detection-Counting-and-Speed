"""
Vehicle Line Counting Accuracy and Evaluation Metrics.
Evaluates directional counting line performance against ground-truth counts per line and per class.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd


@dataclass
class LineCountStat:
    """Statistics for an individual counting line."""

    line_id: str
    ground_truth: int
    predicted: int
    absolute_error: int
    relative_error: float
    accuracy: float  # 1.0 - relative_error clamped to [0, 1]


@dataclass
class CountingResult:
    """Overall counting performance evaluation result."""

    total_gt: int
    total_pred: int
    total_absolute_error: int
    overall_accuracy: float
    rmse: float
    mae: float
    line_stats: Dict[str, LineCountStat] = field(default_factory=dict)
    class_stats: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    def summary(self) -> Dict[str, Any]:
        return {
            "total_ground_truth": self.total_gt,
            "total_predicted": self.total_pred,
            "total_absolute_error": self.total_absolute_error,
            "overall_accuracy": round(self.overall_accuracy, 4),
            "mae": round(self.mae, 2),
            "rmse": round(self.rmse, 2),
            "per_line": {
                k: {
                    "gt": v.ground_truth,
                    "pred": v.predicted,
                    "abs_error": v.absolute_error,
                    "accuracy": round(v.accuracy, 4),
                }
                for k, v in self.line_stats.items()
            },
        }


class CountingEvaluator:
    """
    Evaluator for vehicle passage counts across virtual detection lines.
    """

    @staticmethod
    def compute_accuracy(pred: int, gt: int) -> float:
        """
        Compute counting accuracy metric:
        Accuracy = max(0.0, 1.0 - |pred - gt| / max(1, gt))
        """
        if gt == 0:
            return 1.0 if pred == 0 else 0.0
        rel_err = abs(pred - gt) / float(gt)
        return max(0.0, 1.0 - rel_err)

    @classmethod
    def evaluate(
        cls,
        ground_truth: Dict[str, Union[int, Dict[str, int]]],
        predictions: Dict[str, Union[int, Dict[str, int]]],
    ) -> CountingResult:
        """
        Evaluate counts.

        Args:
            ground_truth: Mapping of line_id -> count, or line_id -> {class_name: count}.
            predictions: Mapping of line_id -> count, or line_id -> {class_name: count}.

        Returns:
            CountingResult with per-line and per-class breakdown.
        """
        all_lines = sorted(set(list(ground_truth.keys()) + list(predictions.keys())))

        line_stats: Dict[str, LineCountStat] = {}
        class_gt: Dict[str, int] = {}
        class_pred: Dict[str, int] = {}

        total_gt = 0
        total_pred = 0
        squared_errors: List[float] = []
        abs_errors: List[float] = []

        for line in all_lines:
            gt_val = ground_truth.get(line, 0)
            pred_val = predictions.get(line, 0)

            # Check if value is nested by class
            if isinstance(gt_val, dict) or isinstance(pred_val, dict):
                gt_dict = gt_val if isinstance(gt_val, dict) else {}
                pred_dict = pred_val if isinstance(pred_val, dict) else {}

                l_gt = sum(gt_dict.values())
                l_pred = sum(pred_dict.values())

                # Accumulate class counts
                all_cls = set(list(gt_dict.keys()) + list(pred_dict.keys()))
                for c in all_cls:
                    class_gt[c] = class_gt.get(c, 0) + gt_dict.get(c, 0)
                    class_pred[c] = class_pred.get(c, 0) + pred_dict.get(c, 0)
            else:
                l_gt = int(gt_val)
                l_pred = int(pred_val)

            total_gt += l_gt
            total_pred += l_pred

            abs_err = abs(l_pred - l_gt)
            rel_err = abs_err / max(1, l_gt)
            acc = cls.compute_accuracy(l_pred, l_gt)

            abs_errors.append(float(abs_err))
            squared_errors.append(float(abs_err ** 2))

            line_stats[line] = LineCountStat(
                line_id=line,
                ground_truth=l_gt,
                predicted=l_pred,
                absolute_error=abs_err,
                relative_error=rel_err,
                accuracy=acc,
            )

        total_abs_err = abs(total_pred - total_gt)
        overall_acc = cls.compute_accuracy(total_pred, total_gt)
        mae = float(np.mean(abs_errors)) if abs_errors else 0.0
        rmse = float(np.sqrt(np.mean(squared_errors))) if squared_errors else 0.0

        # Class stats
        class_stats: Dict[str, Dict[str, Any]] = {}
        for c in sorted(set(list(class_gt.keys()) + list(class_pred.keys()))):
            c_gt = class_gt.get(c, 0)
            c_pred = class_pred.get(c, 0)
            c_abs = abs(c_pred - c_gt)
            class_stats[c] = {
                "ground_truth": c_gt,
                "predicted": c_pred,
                "abs_error": c_abs,
                "accuracy": round(cls.compute_accuracy(c_pred, c_gt), 4),
            }

        return CountingResult(
            total_gt=total_gt,
            total_pred=total_pred,
            total_absolute_error=total_abs_err,
            overall_accuracy=overall_acc,
            rmse=rmse,
            mae=mae,
            line_stats=line_stats,
            class_stats=class_stats,
        )
