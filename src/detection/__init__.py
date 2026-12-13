"""Detection module for traffic vehicle detection supporting Dhaka-AI 21 vehicle classes."""

from src.detection.detector import (
    DHAKA_AI_CLASSES,
    COCO_TO_DHAKA_MAP,
    Detection,
    YOLODetector,
)

__all__ = [
    "DHAKA_AI_CLASSES",
    "COCO_TO_DHAKA_MAP",
    "Detection",
    "YOLODetector",
]
