#!/usr/bin/env python3
"""Preprocess images to create ControlNet conditioning signals.

Standalone utility script for creating conditioning images (Canny edges,
depth maps, etc.) without running the full generation pipeline. Useful for
inspecting conditioning signals before generation.

Usage:
    python scripts/preprocess.py --image input.png --type canny --output edges.png
    python scripts/preprocess.py --image photo.jpg --type depth --output depth.png
    python scripts/preprocess.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.conditioning import ConditioningPreprocessor
from src.utils.io import load_image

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
        "--image",
        type=str,
        required=True,
        help="Path or URL to the input image.",
    )
    parser.add_argument(
        "--type",
        type=str,
        choices=["canny", "depth"],
        default="canny",
        help="Type of conditioning to extract.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output file path. Defaults to {input_stem}_{type}.png.",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=512,
        help="Target width.",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=512,
        help="Target height.",
    )

    # Canny parameters
    parser.add_argument(
        "--canny-low",
        type=int,
        default=100,
        help="Canny low threshold.",
    )
    parser.add_argument(
        "--canny-high",
        type=int,
        default=200,
        help="Canny high threshold.",
    )

    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Preprocess an image to create a conditioning signal."""
    args = parse_args(argv)

    logger.info("Loading image: %s", args.image)
    image = load_image(args.image)

    preprocessor = ConditioningPreprocessor(
        conditioning_type=args.type,
        target_width=args.width,
        target_height=args.height,
        low_threshold=args.canny_low,
        high_threshold=args.canny_high,
    )

    logger.info("Extracting %s conditioning...", args.type)
    result = preprocessor(image)

    # Determine output path
    if args.output:
        output_path = Path(args.output)
    else:
        input_stem = Path(args.image).stem
        output_path = Path(f"{input_stem}_{args.type}.png")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.save(output_path)
    logger.info("Saved conditioning image: %s", output_path)


if __name__ == "__main__":
    main()
