"""ControlNet-guided image generation.

Orchestrates the full inference pipeline: conditioning preparation,
model loading, parameter configuration, and image generation with
ControlNet spatial guidance.
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path

import torch
from PIL import Image

from ..conditioning import ConditioningPreprocessor
from ..models.loader import ControlNetModelLoader

logger = logging.getLogger(__name__)


@dataclass
class GenerationConfig:
    """Configuration for a single ControlNet generation run.

    Attributes:
        prompt: Text prompt describing the desired image.
        negative_prompt: Text describing what to avoid in the image.
        num_inference_steps: Number of denoising steps.
        guidance_scale: Classifier-free guidance scale.
        controlnet_conditioning_scale: Strength of ControlNet influence.
        control_guidance_start: Fraction of steps where ControlNet starts.
        control_guidance_end: Fraction of steps where ControlNet stops.
        width: Output image width in pixels.
        height: Output image height in pixels.
        num_images: Number of images to generate.
        seed: Random seed for reproducibility.
        guess_mode: Enable guess mode (ControlNet without text conditioning).
    """

    prompt: str = "a professional photograph"
    negative_prompt: str | None = "low quality, blurry, distorted"
    num_inference_steps: int = 30
    guidance_scale: float = 7.5
    controlnet_conditioning_scale: float | list[float] = 1.0
    control_guidance_start: float | list[float] = 0.0
    control_guidance_end: float | list[float] = 1.0
    width: int = 512
    height: int = 512
    num_images: int = 1
    seed: int | None = None
    guess_mode: bool = False


@dataclass
class GenerationResult:
    """Result from a ControlNet generation run.

    Attributes:
        images: List of generated PIL Images.
        conditioning_image: The conditioning image used for generation.
        config: The configuration used for this run.
    """

    images: list[Image.Image] = field(default_factory=list)
    conditioning_image: Image.Image | None = None
    config: GenerationConfig | None = None


class ControlNetGenerator:
    """High-level ControlNet image generation orchestrator.

    Combines conditioning preparation, model loading, and inference
    into a single callable interface for generating images with
    ControlNet spatial guidance.

    Args:
        base_model_id: HuggingFace model identifier for the base diffusion model.
        controlnet_model_ids: List of ControlNet model identifiers.
        conditioning_type: Type of conditioning preprocessing to apply.
        pipeline_class: Pipeline class name to use.
        torch_dtype: Data type for model weights.
        enable_cpu_offload: Enable model CPU offloading for memory savings.
        scheduler: Optional scheduler class name to swap in.

    Example:
        >>> generator = ControlNetGenerator(
        ...     controlnet_model_ids=["lllyasviel/sd-controlnet-canny"],
        ...     conditioning_type="canny",
        ... )
        >>> result = generator.generate(
        ...     image=input_image,
        ...     config=GenerationConfig(prompt="a beautiful landscape"),
        ... )
        >>> result.images[0].save("output.png")
    """

    def __init__(
        self,
        base_model_id: str = "stable-diffusion-v1-5/stable-diffusion-v1-5",
        controlnet_model_ids: list[str] | None = None,
        conditioning_type: str = "canny",
        pipeline_class: str = "StableDiffusionControlNetPipeline",
        torch_dtype: torch.dtype = torch.float16,
        enable_cpu_offload: bool = True,
        scheduler: str | None = None,
    ) -> None:
        if controlnet_model_ids is None:
            controlnet_model_ids = ["lllyasviel/sd-controlnet-canny"]

        self.conditioning_type = conditioning_type
        self._pipeline = None
        self._pipeline_class = pipeline_class

        self._loader = ControlNetModelLoader(
            base_model_id=base_model_id,
            torch_dtype=torch_dtype,
            enable_cpu_offload=enable_cpu_offload,
        )
        self._controlnet_model_ids = controlnet_model_ids
        self._scheduler = scheduler

    def _ensure_pipeline(self) -> None:
        """Load the pipeline lazily on first use."""
        if self._pipeline is not None:
            return

        self._pipeline = self._loader.load_pipeline(
            controlnet_model_ids=self._controlnet_model_ids,
            pipeline_class=self._pipeline_class,
            scheduler=self._scheduler,
        )

    def generate(
        self,
        image: Image.Image,
        config: GenerationConfig | None = None,
        preprocess: bool = True,
    ) -> GenerationResult:
        """Generate images with ControlNet guidance.

        Args:
            image: Input image for conditioning. If preprocess=True, the
                conditioning signal (edges, depth, etc.) will be extracted
                automatically. If preprocess=False, the image is used directly
                as the conditioning signal.
            config: Generation configuration. Uses defaults if not provided.
            preprocess: Whether to apply conditioning preprocessing.

        Returns:
            GenerationResult containing the generated images and metadata.
        """
        if config is None:
            config = GenerationConfig()

        self._ensure_pipeline()

        # Prepare conditioning image
        if preprocess:
            preprocessor = ConditioningPreprocessor(
                conditioning_type=self.conditioning_type,
                target_width=config.width,
                target_height=config.height,
            )
            conditioning_image = preprocessor(image)
        else:
            conditioning_image = image

        # Set up generator for reproducibility
        generator = None
        if config.seed is not None:
            generator = torch.Generator(device="cpu").manual_seed(config.seed)

        logger.info(
            "Generating %d image(s): steps=%d, guidance_scale=%.1f, "
            "controlnet_scale=%s",
            config.num_images,
            config.num_inference_steps,
            config.guidance_scale,
            config.controlnet_conditioning_scale,
        )

        output = self._pipeline(
            prompt=config.prompt,
            negative_prompt=config.negative_prompt,
            image=conditioning_image,
            num_inference_steps=config.num_inference_steps,
            guidance_scale=config.guidance_scale,
            controlnet_conditioning_scale=config.controlnet_conditioning_scale,
            control_guidance_start=config.control_guidance_start,
            control_guidance_end=config.control_guidance_end,
            width=config.width,
            height=config.height,
            num_images_per_prompt=config.num_images,
            generator=generator,
            guess_mode=config.guess_mode,
        )

        logger.info("Generation complete: %d image(s) produced", len(output.images))

        return GenerationResult(
            images=output.images,
            conditioning_image=conditioning_image,
            config=config,
        )

    def generate_img2img(
        self,
        input_image: Image.Image,
        control_image: Image.Image,
        config: GenerationConfig | None = None,
        strength: float = 0.8,
        preprocess_control: bool = True,
    ) -> GenerationResult:
        """Generate images using ControlNet with img2img refinement.

        Combines an input image with ControlNet conditioning for guided
        image-to-image transformation.

        Args:
            input_image: Base image to transform.
            control_image: Image for conditioning signal extraction.
            config: Generation configuration. Uses defaults if not provided.
            strength: Denoising strength for img2img (0.0-1.0).
            preprocess_control: Whether to preprocess the control image.

        Returns:
            GenerationResult containing the generated images and metadata.
        """
        if config is None:
            config = GenerationConfig()

        # Load img2img pipeline variant
        if self._pipeline is None or self._pipeline_class != "StableDiffusionControlNetImg2ImgPipeline":
            self._pipeline_class = "StableDiffusionControlNetImg2ImgPipeline"
            self._pipeline = None
            self._ensure_pipeline()

        # Prepare conditioning image
        if preprocess_control:
            preprocessor = ConditioningPreprocessor(
                conditioning_type=self.conditioning_type,
                target_width=config.width,
                target_height=config.height,
            )
            conditioning_image = preprocessor(control_image)
        else:
            conditioning_image = control_image

        generator = None
        if config.seed is not None:
            generator = torch.Generator(device="cpu").manual_seed(config.seed)

        logger.info(
            "Generating img2img: strength=%.2f, steps=%d, "
            "controlnet_scale=%s",
            strength,
            config.num_inference_steps,
            config.controlnet_conditioning_scale,
        )

        output = self._pipeline(
            prompt=config.prompt,
            negative_prompt=config.negative_prompt,
            image=input_image,
            control_image=conditioning_image,
            strength=strength,
            num_inference_steps=config.num_inference_steps,
            guidance_scale=config.guidance_scale,
            controlnet_conditioning_scale=config.controlnet_conditioning_scale,
            control_guidance_start=config.control_guidance_start,
            control_guidance_end=config.control_guidance_end,
            num_images_per_prompt=config.num_images,
            generator=generator,
            guess_mode=config.guess_mode,
        )

        return GenerationResult(
            images=output.images,
            conditioning_image=conditioning_image,
            config=config,
        )
