#!/usr/bin/env python3
"""Generate images with ControlNet guidance and img2img refinement.

Combines ControlNet spatial conditioning with image-to-image transformation,
allowing you to refine an existing image while maintaining spatial structure
from a conditioning signal.

Usage:
    python scripts/generate_img2img.py \\
        --input-image base.png \\
        --control-image edges.png \\
        --prompt "a watercolor painting" \\
        --strength 0.8
    python scripts/generate_img2img.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.inference.generator import ControlNetGenerator, GenerationConfig
from src.utils.io import load_image, save_images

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

    parser.add_argument(
        "--input-image",
        type=str,
        required=True,
        help="Path or URL to the base image for img2img transformation.",
    )
    parser.add_argument(
        "--control-image",
        type=str,
        required=True,
        help="Path or URL to the control conditioning image.",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        required=True,
        help="Text prompt describing the desired output.",
    )
    parser.add_argument(
        "--strength",
        type=float,
        default=0.8,
        help="Denoising strength for img2img (0.0-1.0). Higher = more change.",
    )
    parser.add_argument(
        "--base-model",
        type=str,
        default="stable-diffusion-v1-5/stable-diffusion-v1-5",
        help="Base diffusion model ID.",
    )
    parser.add_argument(
        "--controlnet-model",
        type=str,
        nargs="+",
        default=["lllyasviel/sd-controlnet-canny"],
        help="ControlNet model ID(s).",
    )
    parser.add_argument(
        "--conditioning-type",
        type=str,
        choices=["canny", "depth", "none"],
        default="canny",
        help="Conditioning preprocessing type.",
    )
    parser.add_argument(
        "--controlnet-scale",
        type=float,
        default=0.8,
        help="ControlNet conditioning scale.",
    )
    parser.add_argument(
        "--negative-prompt",
        type=str,
        default="low quality, blurry, distorted",
        help="Negative prompt.",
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
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Directory to save generated images.",
    )
    parser.add_argument(
        "--no-cpu-offload",
        action="store_true",
        help="Disable model CPU offloading.",
    )

    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Run ControlNet img2img generation."""
    args = parse_args(argv)

    logger.info("Loading images...")
    input_image = load_image(args.input_image)
    control_image = load_image(args.control_image)

    generator = ControlNetGenerator(
        base_model_id=args.base_model,
        controlnet_model_ids=args.controlnet_model,
        conditioning_type=args.conditioning_type,
        pipeline_class="StableDiffusionControlNetImg2ImgPipeline",
        enable_cpu_offload=not args.no_cpu_offload,
    )

    config = GenerationConfig(
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance_scale,
        controlnet_conditioning_scale=args.controlnet_scale,
        seed=args.seed,
    )

    logger.info("Starting img2img generation...")
    result = generator.generate_img2img(
        input_image=input_image,
        control_image=control_image,
        config=config,
        strength=args.strength,
    )

    output_dir = Path(args.output_dir)
    saved = save_images(result.images, output_dir, prefix="img2img")
    logger.info("Saved %d image(s) to %s", len(saved), output_dir)
    logger.info("Generation complete!")


if __name__ == "__main__":
    main()
