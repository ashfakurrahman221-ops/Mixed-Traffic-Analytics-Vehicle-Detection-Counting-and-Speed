"""
Classical computer vision baseline module:
MOG2 background subtractor, morphological post-processing, contour blob tracker, and line counter.
"""

from .background_subtractor import MOG2Subtractor
from .blob_detector import Blob, BlobDetector
from .blob_tracker import BlobTrack, BlobTracker
from .baseline_pipeline import BaselinePipeline

__all__ = [
    "MOG2Subtractor",
    "Blob",
    "BlobDetector",
    "BlobTrack",
    "BlobTracker",
    "BaselinePipeline",
]
