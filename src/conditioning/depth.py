"""Depth estimation for ControlNet conditioning.

Produces depth maps from input images using pretrained monocular depth
estimation models, suitable for depth-conditioned ControlNet models.
"""

import logging

import numpy as np
import torch
from PIL import Image

logger = logging.getLogger(__name__)


class DepthEstimator:
    """Estimate depth maps from images for ControlNet conditioning.

    Uses a pretrained depth estimation pipeline from the transformers library.
    Supports MiDaS-based models and other depth estimators available on
    HuggingFace Hub.

    Args:
        model_id: HuggingFace model identifier for the depth estimator.
        device: Device to run inference on.

    Example:
        >>> estimator = DepthEstimator()
        >>> depth_image = estimator(image)
    """

    def __init__(
        self,
        model_id: str = "Intel/dpt-hybrid-midas",
        device: str | None = None,
    ) -> None:
        self.model_id = model_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._pipeline = None

    def _load_pipeline(self):
        """Lazy-load the depth estimation pipeline."""
        if self._pipeline is not None:
            return

        try:
            from transformers import pipeline
        except ImportError:
            raise ImportError(
                "The transformers library is required for depth estimation. "
                "Install it with: pip install transformers"
            )

        logger.info("Loading depth estimation model: %s", self.model_id)
        self._pipeline = pipeline(
            "depth-estimation",
            model=self.model_id,
            device=self.device,
        )

    def __call__(self, image: Image.Image) -> Image.Image:
        """Estimate a depth map from the input image.

        Args:
            image: Input PIL Image.

        Returns:
            PIL Image containing the depth map (grayscale converted to RGB).
        """
        self._load_pipeline()

        result = self._pipeline(image)
        depth = result["depth"]

        # Normalize depth to 0-255 range
        depth_array = np.array(depth, dtype=np.float32)
        depth_min = depth_array.min()
        depth_max = depth_array.max()

        if depth_max - depth_min > 0:
            depth_normalized = (
                (depth_array - depth_min) / (depth_max - depth_min) * 255
            ).astype(np.uint8)
        else:
            depth_normalized = np.zeros_like(depth_array, dtype=np.uint8)

        # Convert to 3-channel for ControlNet
        depth_rgb = np.stack([depth_normalized] * 3, axis=-1)

        logger.debug("Depth estimation complete: shape=%s", depth_rgb.shape)

        return Image.fromarray(depth_rgb)
