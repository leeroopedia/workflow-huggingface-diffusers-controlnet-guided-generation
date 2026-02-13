"""Image I/O and visualization utilities.

Provides functions for loading images from various sources, saving
generated outputs, and creating comparison grids for visual evaluation.
"""

import logging
from pathlib import Path

from PIL import Image

logger = logging.getLogger(__name__)


def load_image(source: str | Path) -> Image.Image:
    """Load an image from a file path or URL.

    Args:
        source: Local file path or HTTP(S) URL to an image.

    Returns:
        Loaded PIL Image in RGB mode.

    Raises:
        FileNotFoundError: If the local file does not exist.
        ValueError: If the source format is not recognized.
    """
    source = str(source)

    if source.startswith(("http://", "https://")):
        import requests
        from io import BytesIO

        logger.info("Downloading image from URL: %s", source)
        response = requests.get(source, timeout=30)
        response.raise_for_status()
        image = Image.open(BytesIO(response.content))
    else:
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Image file not found: {source}")
        image = Image.open(path)

    return image.convert("RGB")


def save_images(
    images: list[Image.Image],
    output_dir: str | Path,
    prefix: str = "output",
    format: str = "png",
) -> list[Path]:
    """Save a list of images to a directory.

    Args:
        images: List of PIL Images to save.
        output_dir: Directory to save images in.
        prefix: Filename prefix for saved images.
        format: Image format (png, jpg, etc.).

    Returns:
        List of paths to saved images.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    saved_paths = []
    for i, image in enumerate(images):
        filename = f"{prefix}_{i:04d}.{format}"
        path = output_dir / filename
        image.save(path)
        saved_paths.append(path)
        logger.info("Saved image: %s", path)

    return saved_paths


def create_comparison_grid(
    images: list[Image.Image],
    labels: list[str] | None = None,
    columns: int = 3,
    padding: int = 10,
    background_color: tuple[int, int, int] = (255, 255, 255),
) -> Image.Image:
    """Create a grid image comparing multiple outputs.

    Args:
        images: List of PIL Images to arrange in a grid.
        labels: Optional labels for each image (not rendered, for metadata).
        columns: Number of columns in the grid.
        padding: Padding between images in pixels.
        background_color: RGB background color for the grid.

    Returns:
        Single PIL Image containing the arranged grid.
    """
    if not images:
        raise ValueError("At least one image is required to create a grid.")

    # Determine cell size from the first image
    cell_width, cell_height = images[0].size

    rows = (len(images) + columns - 1) // columns
    grid_width = columns * cell_width + (columns + 1) * padding
    grid_height = rows * cell_height + (rows + 1) * padding

    grid = Image.new("RGB", (grid_width, grid_height), background_color)

    for idx, image in enumerate(images):
        row = idx // columns
        col = idx % columns
        x = padding + col * (cell_width + padding)
        y = padding + row * (cell_height + padding)

        # Resize if dimensions don't match
        if image.size != (cell_width, cell_height):
            image = image.resize((cell_width, cell_height), Image.LANCZOS)

        grid.paste(image, (x, y))

    return grid
