"""Canny edge detection for ControlNet conditioning.

Extracts edge maps from input images using the Canny algorithm,
producing binary edge images suitable for edge-conditioned ControlNet models.
"""

import logging

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


class CannyEdgeDetector:
    """Extract Canny edge maps from images for ControlNet conditioning.

    Args:
        low_threshold: Lower threshold for hysteresis edge detection.
        high_threshold: Upper threshold for hysteresis edge detection.

    Example:
        >>> detector = CannyEdgeDetector(low_threshold=100, high_threshold=200)
        >>> edge_image = detector(image)
    """

    def __init__(self, low_threshold: int = 100, high_threshold: int = 200) -> None:
        if low_threshold < 0 or high_threshold < 0:
            raise ValueError("Thresholds must be non-negative.")
        if low_threshold >= high_threshold:
            raise ValueError(
                f"low_threshold ({low_threshold}) must be less than "
                f"high_threshold ({high_threshold})."
            )
        self.low_threshold = low_threshold
        self.high_threshold = high_threshold

    def __call__(self, image: Image.Image) -> Image.Image:
        """Detect edges in the input image using the Canny algorithm.

        Args:
            image: Input PIL Image (will be converted to grayscale internally).

        Returns:
            PIL Image containing the binary edge map.
        """
        try:
            import cv2
        except ImportError:
            raise ImportError(
                "OpenCV is required for Canny edge detection. "
                "Install it with: pip install opencv-python"
            )

        image_array = np.array(image)

        # Convert to grayscale if needed
        if len(image_array.shape) == 3:
            gray = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)
        else:
            gray = image_array

        edges = cv2.Canny(gray, self.low_threshold, self.high_threshold)

        # Convert back to 3-channel for ControlNet (expects RGB)
        edges_rgb = np.stack([edges] * 3, axis=-1)

        logger.debug(
            "Canny edge detection complete: thresholds=(%d, %d), shape=%s",
            self.low_threshold,
            self.high_threshold,
            edges_rgb.shape,
        )

        return Image.fromarray(edges_rgb)
