"""
Evaluation metrics for object detection, multi-object tracking, vehicle counting, and speed estimation.
"""

from src.metrics.counting import (
    CountingEvaluator,
    CountingResult,
    LineCountStat,
)
from src.metrics.detection import (
    DetectionGroundTruth,
    DetectionPrediction,
    MAPCalculator,
    MAPResult,
    compute_box_matrix_iou,
    compute_iou,
)
from src.metrics.speed import (
    SpeedEvaluator,
    SpeedMetricResult,
    VehicleSpeedError,
)
from src.metrics.tracking import (
    MOTEvaluator,
    MOTResult,
    TrackBox,
)

__all__ = [
    "compute_iou",
    "compute_box_matrix_iou",
    "DetectionPrediction",
    "DetectionGroundTruth",
    "MAPCalculator",
    "MAPResult",
    "TrackBox",
    "MOTEvaluator",
    "MOTResult",
    "CountingEvaluator",
    "CountingResult",
    "LineCountStat",
    "SpeedEvaluator",
    "SpeedMetricResult",
    "VehicleSpeedError",
]
