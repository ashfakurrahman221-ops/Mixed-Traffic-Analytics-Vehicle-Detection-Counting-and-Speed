"""
Tracking module providing ByteTrack, Kalman filter, class stabilization, and ignore-region filtering.
"""

from .kalman_filter import KalmanFilter
from .matching import bbox_ious, iou_distance, linear_assignment
from .track import BaseTrack, STrack, TrackState
from .class_stabilizer import MajorityVoteClassStabilizer
from .ignore_region import IgnoreRegionFilter
from .byte_tracker import BYTETracker

__all__ = [
    "KalmanFilter",
    "bbox_ious",
    "iou_distance",
    "linear_assignment",
    "BaseTrack",
    "STrack",
    "TrackState",
    "MajorityVoteClassStabilizer",
    "IgnoreRegionFilter",
    "BYTETracker",
]
