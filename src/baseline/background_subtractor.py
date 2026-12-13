"""
MOG2 Background Subtractor with morphological filtering and shadow removal.
Used as the classical computer vision baseline for vehicle segmentation.
"""

from typing import Optional, Tuple
import cv2
import numpy as np


class MOG2Subtractor:
    """Gaussian Mixture-based Background/Foreground Segmentation (MOG2)
    with morphological noise filtering and shadow elimination.
    """

    def __init__(
        self,
        history: int = 500,
        var_threshold: float = 16.0,
        detect_shadows: bool = True,
        open_kernel_size: Tuple[int, int] = (3, 3),
        close_kernel_size: Tuple[int, int] = (7, 7),
        dilate_kernel_size: Optional[Tuple[int, int]] = (3, 3),
    ) -> None:
        """
        Args:
            history: Number of frames used to model background statistics.
            var_threshold: Mahalanobis distance squared threshold for background classification.
            detect_shadows: Whether to detect and mark shadow pixels.
            open_kernel_size: Kernel dimensions for morphological opening (noise removal).
            close_kernel_size: Kernel dimensions for morphological closing (hole filling).
            dilate_kernel_size: Optional kernel dimensions for dilation to connect vehicle parts.
        """
        self.subtractor = cv2.createBackgroundSubtractorMOG2(
            history=history,
            varThreshold=var_threshold,
            detectShadows=detect_shadows,
        )
        self.detect_shadows = detect_shadows

        # Morphological structuring elements
        self.kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, open_kernel_size)
        self.kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, close_kernel_size)
        self.kernel_dilate = (
            cv2.getStructuringElement(cv2.MORPH_RECT, dilate_kernel_size)
            if dilate_kernel_size is not None
            else None
        )

    def apply(self, frame: np.ndarray, learning_rate: float = -1.0) -> np.ndarray:
        """Process a video frame and generate a cleaned binary foreground mask.

        Args:
            frame: Input BGR or grayscale image (H, W, C) or (H, W).
            learning_rate: Value between 0 and 1 indicating background adaptation rate,
                           or -1 to use default automatic rate.

        Returns:
            binary_mask: Cleaned binary mask of shape (H, W), uint8 with values 0 or 255.
        """
        if frame is None or frame.size == 0:
            raise ValueError("Input frame is empty.")

        # Compute raw foreground mask
        raw_mask = self.subtractor.apply(frame, learningRate=learning_rate)

        # In OpenCV MOG2 with detectShadows=True:
        # Foreground = 255, Shadow = 127, Background = 0.
        # Remove shadows by retaining only genuine foreground (pixel value 255)
        if self.detect_shadows:
            _, clean_mask = cv2.threshold(raw_mask, 200, 255, cv2.THRESH_BINARY)
        else:
            clean_mask = raw_mask

        # Morphological opening: removes isolated noise pixels
        clean_mask = cv2.morphologyEx(clean_mask, cv2.MORPH_OPEN, self.kernel_open)

        # Morphological closing: joins fragmented blobs and fills internal holes
        clean_mask = cv2.morphologyEx(clean_mask, cv2.MORPH_CLOSE, self.kernel_close)

        # Optional dilation
        if self.kernel_dilate is not None:
            clean_mask = cv2.dilate(clean_mask, self.kernel_dilate, iterations=1)

        return clean_mask

    def get_background_image(self) -> Optional[np.ndarray]:
        """Compute the current static background model image."""
        bg = self.subtractor.getBackgroundImage()
        return bg
