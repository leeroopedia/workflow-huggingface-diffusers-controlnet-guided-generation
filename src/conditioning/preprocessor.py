"""Unified conditioning image preprocessor.

Dispatches to the appropriate preprocessing method based on the
conditioning type (canny, depth, etc.) and handles common operations
like resizing and format conversion.
"""

import logging
from typing import Literal

from PIL import Image

from .canny import CannyEdgeDetector
from .depth import DepthEstimator

logger = logging.getLogger(__name__)

ConditioningType = Literal["canny", "depth", "none"]


class ConditioningPreprocessor:
    """Unified preprocessor that dispatches to specific conditioning extractors.

    Handles selecting the correct preprocessing algorithm based on the
    conditioning type, resizing to the target resolution, and validating
    the output format.

    Args:
        conditioning_type: Type of conditioning to extract.
        target_width: Target width for the conditioning image.
        target_height: Target height for the conditioning image.
        **kwargs: Additional arguments passed to the specific preprocessor.

    Example:
        >>> preprocessor = ConditioningPreprocessor("canny", target_width=512, target_height=512)
        >>> control_image = preprocessor(input_image)
    """

    def __init__(
        self,
        conditioning_type: ConditioningType = "canny",
        target_width: int = 512,
        target_height: int = 512,
        **kwargs,
    ) -> None:
        self.conditioning_type = conditioning_type
        self.target_width = target_width
        self.target_height = target_height

        if conditioning_type == "canny":
            self._processor = CannyEdgeDetector(
                low_threshold=kwargs.get("low_threshold", 100),
                high_threshold=kwargs.get("high_threshold", 200),
            )
        elif conditioning_type == "depth":
            self._processor = DepthEstimator(
                model_id=kwargs.get("model_id", "Intel/dpt-hybrid-midas"),
                device=kwargs.get("device"),
            )
        elif conditioning_type == "none":
            self._processor = None
        else:
            raise ValueError(
                f"Unknown conditioning type: {conditioning_type}. "
                f"Supported types: canny, depth, none"
            )

    def __call__(self, image: Image.Image) -> Image.Image:
        """Preprocess the image to produce a conditioning signal.

        Args:
            image: Input PIL Image.

        Returns:
            Preprocessed conditioning image at the target resolution.
        """
        # Convert to RGB if needed
        if image.mode != "RGB":
            image = image.convert("RGB")

        # Resize to target dimensions
        if image.size != (self.target_width, self.target_height):
            logger.info(
                "Resizing image from %s to (%d, %d)",
                image.size,
                self.target_width,
                self.target_height,
            )
            image = image.resize(
                (self.target_width, self.target_height), Image.LANCZOS
            )

        # Apply conditioning extraction if processor is set
        if self._processor is not None:
            image = self._processor(image)

        return image
