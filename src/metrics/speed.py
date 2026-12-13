"""
Vehicle Speed Estimation Accuracy and Error Metrics (MAE, RMSE, MAPE).
Evaluates estimated vehicle speeds in km/h against reference radar / benchmark speeds.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd


@dataclass
class VehicleSpeedError:
    """Error record for a single vehicle."""

    vehicle_id: Union[int, str]
    ground_truth_kmh: float
    predicted_kmh: float
    absolute_error_kmh: float
    percentage_error: float


@dataclass
class SpeedMetricResult:
    """Comprehensive speed evaluation metrics result."""

    mae: float
    rmse: float
    mape: float
    max_error: float
    median_error: float
    std_error: float
    total_evaluated: int
    tolerance_rates: Dict[str, float] = field(default_factory=dict)
    vehicle_errors: List[VehicleSpeedError] = field(default_factory=list)

    def summary(self) -> Dict[str, Any]:
        return {
            "MAE_kmh": round(self.mae, 2),
            "RMSE_kmh": round(self.rmse, 2),
            "MAPE_pct": round(self.mape, 2),
            "Median_Error_kmh": round(self.median_error, 2),
            "Max_Error_kmh": round(self.max_error, 2),
            "Total_Evaluated": self.total_evaluated,
            "Tolerance_Rates": {k: f"{round(v * 100.0, 1)}%" for k, v in self.tolerance_rates.items()},
        }


class SpeedEvaluator:
    """
    Evaluator for vehicle speed estimates against ground truth speed measurements.
    """

    def __init__(
        self,
        tolerances_kmh: Tuple[float, ...] = (3.0, 5.0, 10.0),
    ) -> None:
        self.tolerances_kmh = tolerances_kmh

    def evaluate(
        self,
        ground_truth: Union[Dict[Union[int, str], float], pd.DataFrame, List[Tuple[float, float]]],
        predictions: Optional[Dict[Union[int, str], float]] = None,
    ) -> SpeedMetricResult:
        """
        Evaluate speed metrics.

        Args:
            ground_truth: Mapping of vehicle_id -> true_speed_kmh,
                          or DataFrame containing 'true_speed_kmh' and 'pred_speed_kmh',
                          or list of (pred_speed, true_speed) pairs.
            predictions: Mapping of vehicle_id -> pred_speed_kmh (if ground_truth is a dict).

        Returns:
            SpeedMetricResult instance.
        """
        pairs: List[Tuple[Union[int, str], float, float]] = []

        if isinstance(ground_truth, dict) and predictions is not None:
            common_ids = sorted(set(ground_truth.keys()).intersection(set(predictions.keys())))
            for vid in common_ids:
                gt_val = float(ground_truth[vid])
                pred_val = float(predictions[vid])
                pairs.append((vid, gt_val, pred_val))

        elif isinstance(ground_truth, pd.DataFrame):
            df = ground_truth
            cols = {c.lower(): c for c in df.columns}
            gt_col = cols.get("true_speed_kmh", cols.get("gt_speed", cols.get("ground_truth")))
            pred_col = cols.get("pred_speed_kmh", cols.get("pred_speed", cols.get("predicted")))
            id_col = cols.get("vehicle_id", cols.get("track_id", cols.get("id")))

            if gt_col is None or pred_col is None:
                raise ValueError("DataFrame must contain columns for true speed and predicted speed")

            for idx, row in df.iterrows():
                vid = row[id_col] if id_col else idx
                gt_val = float(row[gt_col])
                pred_val = float(row[pred_col])
                pairs.append((vid, gt_val, pred_val))

        elif isinstance(ground_truth, list):
            for idx, item in enumerate(ground_truth):
                if len(item) == 2:
                    # (pred, gt)
                    p_val, g_val = float(item[0]), float(item[1])
                    pairs.append((idx, g_val, p_val))
                elif len(item) == 3:
                    # (vid, gt, pred)
                    pairs.append((item[0], float(item[1]), float(item[2])))

        if not pairs:
            return SpeedMetricResult(
                mae=0.0,
                rmse=0.0,
                mape=0.0,
                max_error=0.0,
                median_error=0.0,
                std_error=0.0,
                total_evaluated=0,
                tolerance_rates={f"<={t}kmh": 1.0 for t in self.tolerances_kmh},
            )

        v_errors: List[VehicleSpeedError] = []
        abs_errors: List[float] = []
        sq_errors: List[float] = []
        pct_errors: List[float] = []

        for vid, gt_val, pred_val in pairs:
            # Skip invalid / NaN values
            if math.isnan(gt_val) or math.isnan(pred_val):
                continue

            abs_err = abs(pred_val - gt_val)
            pct_err = (abs_err / max(1.0, gt_val)) * 100.0

            abs_errors.append(abs_err)
            sq_errors.append(abs_err ** 2)
            pct_errors.append(pct_err)

            v_errors.append(
                VehicleSpeedError(
                    vehicle_id=vid,
                    ground_truth_kmh=gt_val,
                    predicted_kmh=pred_val,
                    absolute_error_kmh=abs_err,
                    percentage_error=pct_err,
                )
            )

        if not abs_errors:
            return SpeedMetricResult(
                mae=0.0,
                rmse=0.0,
                mape=0.0,
                max_error=0.0,
                median_error=0.0,
                std_error=0.0,
                total_evaluated=0,
            )

        mae = float(np.mean(abs_errors))
        rmse = float(np.sqrt(np.mean(sq_errors)))
        mape = float(np.mean(pct_errors))
        max_err = float(np.max(abs_errors))
        med_err = float(np.median(abs_errors))
        std_err = float(np.std(abs_errors))

        tolerance_rates: Dict[str, float] = {}
        n_eval = len(abs_errors)
        for t in self.tolerances_kmh:
            passed = sum(1 for e in abs_errors if e <= t)
            tolerance_rates[f"<={t}kmh"] = float(passed / n_eval)

        return SpeedMetricResult(
            mae=mae,
            rmse=rmse,
            mape=mape,
            max_error=max_err,
            median_error=med_err,
            std_error=std_err,
            total_evaluated=n_eval,
            tolerance_rates=tolerance_rates,
            vehicle_errors=v_errors,
        )
