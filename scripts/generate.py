#!/usr/bin/env python3
"""Generate images with ControlNet spatial guidance.

Main entry point for text-to-image generation with ControlNet conditioning.
Supports single and multi-ControlNet configurations with various conditioning
types (Canny edges, depth maps, etc.).

Usage:
    python scripts/generate.py --image input.png --prompt "a beautiful house"
    python scripts/generate.py --image input.png --prompt "a cat" --conditioning-type canny
    python scripts/generate.py --config config/default.yaml
    python scripts/generate.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.conditioning import ConditioningPreprocessor
from src.inference.generator import ControlNetGenerator, GenerationConfig
from src.utils.io import load_image, save_images, create_comparison_grid

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Required inputs
    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path or URL to the input image for conditioning.",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        required=True,
        help="Text prompt describing the desired output image.",
    )

    # Model configuration
    parser.add_argument(
        "--base-model",
        type=str,
        default="stable-diffusion-v1-5/stable-diffusion-v1-5",
        help="Base diffusion model ID from HuggingFace Hub.",
    )
    parser.add_argument(
        "--controlnet-model",
        type=str,
        nargs="+",
        default=["lllyasviel/sd-controlnet-canny"],
        help="ControlNet model ID(s). Multiple IDs enable multi-ControlNet.",
    )
    parser.add_argument(
        "--scheduler",
        type=str,
        default=None,
        help="Scheduler class name to use (e.g., UniPCMultistepScheduler).",
    )

    # Conditioning configuration
    parser.add_argument(
        "--conditioning-type",
        type=str,
        choices=["canny", "depth", "none"],
        default="canny",
        help="Type of conditioning preprocessing to apply.",
    )
    parser.add_argument(
        "--controlnet-scale",
        type=float,
        nargs="+",
        default=[1.0],
        help="ControlNet conditioning scale(s). One per ControlNet model.",
    )
    parser.add_argument(
        "--guidance-start",
        type=float,
        nargs="+",
        default=[0.0],
        help="Fraction of denoising steps where ControlNet starts.",
    )
    parser.add_argument(
        "--guidance-end",
        type=float,
        nargs="+",
        default=[1.0],
        help="Fraction of denoising steps where ControlNet stops.",
    )
    parser.add_argument(
        "--guess-mode",
        action="store_true",
        help="Enable guess mode (ControlNet without text conditioning).",
    )

    # Generation parameters
    parser.add_argument(
        "--negative-prompt",
        type=str,
        default="low quality, blurry, distorted",
        help="Negative prompt describing what to avoid.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=30,
        help="Number of denoising steps.",
    )
    parser.add_argument(
        "--guidance-scale",
        type=float,
        default=7.5,
        help="Classifier-free guidance scale.",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=512,
        help="Output image width in pixels.",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=512,
        help="Output image height in pixels.",
    )
    parser.add_argument(
        "--num-images",
        type=int,
        default=1,
        help="Number of images to generate.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducibility.",
    )

    # Canny-specific parameters
    parser.add_argument(
        "--canny-low",
        type=int,
        default=100,
        help="Canny edge detector low threshold.",
    )
    parser.add_argument(
        "--canny-high",
        type=int,
        default=200,
        help="Canny edge detector high threshold.",
    )

    # Output configuration
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Directory to save generated images.",
    )
    parser.add_argument(
        "--save-conditioning",
        action="store_true",
        help="Also save the conditioning image.",
    )
    parser.add_argument(
        "--save-grid",
        action="store_true",
        help="Save a comparison grid of all outputs.",
    )

    # Runtime configuration
    parser.add_argument(
        "--no-cpu-offload",
        action="store_true",
        help="Disable model CPU offloading (requires more VRAM).",
    )

    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Run ControlNet-guided image generation."""
    args = parse_args(argv)

    # Resolve conditioning scale for single vs multi-ControlNet
    controlnet_scale = args.controlnet_scale
    if len(controlnet_scale) == 1:
        controlnet_scale = controlnet_scale[0]

    guidance_start = args.guidance_start
    if len(guidance_start) == 1:
        guidance_start = guidance_start[0]

    guidance_end = args.guidance_end
    if len(guidance_end) == 1:
        guidance_end = guidance_end[0]

    # Load input image
    logger.info("Loading input image: %s", args.image)
    input_image = load_image(args.image)

    # Create generator
    generator = ControlNetGenerator(
        base_model_id=args.base_model,
        controlnet_model_ids=args.controlnet_model,
        conditioning_type=args.conditioning_type,
        enable_cpu_offload=not args.no_cpu_offload,
        scheduler=args.scheduler,
    )

    # Build generation config
    config = GenerationConfig(
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance_scale,
        controlnet_conditioning_scale=controlnet_scale,
        control_guidance_start=guidance_start,
        control_guidance_end=guidance_end,
        width=args.width,
        height=args.height,
        num_images=args.num_images,
        seed=args.seed,
        guess_mode=args.guess_mode,
    )

    # Generate
    logger.info("Starting generation...")
    result = generator.generate(image=input_image, config=config)

    # Save outputs
    output_dir = Path(args.output_dir)
    saved = save_images(result.images, output_dir, prefix="controlnet")
    logger.info("Saved %d image(s) to %s", len(saved), output_dir)

    if args.save_conditioning and result.conditioning_image:
        cond_path = output_dir / "conditioning.png"
        result.conditioning_image.save(cond_path)
        logger.info("Saved conditioning image: %s", cond_path)

    if args.save_grid and len(result.images) > 1:
        grid_images = []
        if result.conditioning_image:
            grid_images.append(result.conditioning_image)
        grid_images.extend(result.images)
        grid = create_comparison_grid(grid_images)
        grid_path = output_dir / "comparison_grid.png"
        grid.save(grid_path)
        logger.info("Saved comparison grid: %s", grid_path)

    logger.info("Generation complete!")


if __name__ == "__main__":
    main()
