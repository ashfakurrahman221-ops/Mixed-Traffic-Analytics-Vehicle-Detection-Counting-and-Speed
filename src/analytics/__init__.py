"""
Traffic analytics module providing road-plane homography, virtual counting lines,
and Kalman filter speed estimation.
"""

from .homography import HomographyTransformer
from .line_counter import CountingLine, CrossingEvent, segments_intersect
from .speed_estimator import SpeedEstimator, MetricTrackKalman

__all__ = [
    "HomographyTransformer",
    "CountingLine",
    "CrossingEvent",
    "segments_intersect",
    "SpeedEstimator",
    "MetricTrackKalman",
]
