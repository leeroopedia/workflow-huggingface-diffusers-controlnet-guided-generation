# ControlNet Guided Generation

> Generate images with precise spatial control using ControlNet conditioning signals like edge maps, depth maps, and pose skeletons alongside text prompts.

## Overview

### What is this?

ControlNet is a technique for adding spatial guidance to diffusion-based image generation. Instead of relying solely on a text prompt to describe what you want, you provide a **conditioning image** — such as an edge map, depth map, or pose skeleton — that tells the model *where* things should appear. This workflow covers the full process from preparing conditioning images through generating spatially guided outputs.

### Why use this?

Standard text-to-image generation gives you limited control over composition and layout. You can describe *what* you want but not precisely *where* elements should be placed. ControlNet solves this by injecting spatial structure from a reference image into the generation process, producing images that follow your desired layout while matching the text description. Without ControlNet, achieving specific spatial arrangements requires extensive prompt engineering and repeated generation attempts.

### When to use this?

Use this workflow when you need control over the spatial structure of generated images — not just what appears, but where it appears.

**Example use cases:**

- Converting sketches or edge drawings to photorealistic images
- Generating images that follow a specific pose or body position
- Maintaining consistent composition across multiple generations
- Architectural visualization from line drawings or floor plans
- Creating variations of an image while preserving its spatial structure

---

## Quick Start

### Prerequisites

- Python 3.10+
- CUDA-capable GPU with at least 8GB VRAM (or CPU with 16GB+ RAM, significantly slower)
- An input image to use for conditioning

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-huggingface-diffusers-controlnet-guided-generation.git
cd workflow-huggingface-diffusers-controlnet-guided-generation
pip install -r requirements.txt
```

### Basic Usage

```bash
# Generate an image guided by Canny edge detection
python scripts/generate.py \
    --image path/to/your/image.png \
    --prompt "a beautiful landscape painting" \
    --output-dir outputs/

# Preview the conditioning image first (no GPU needed for Canny)
python scripts/preprocess.py \
    --image path/to/your/image.png \
    --type canny \
    --output conditioning_preview.png
```

---

## Project Structure

```
workflow-huggingface-diffusers-controlnet-guided-generation/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── default.yaml              # Default generation parameters
│   └── multi_controlnet.yaml     # Multi-ControlNet example config
├── src/
│   ├── __init__.py
│   ├── conditioning/             # Conditioning image preparation
│   │   ├── __init__.py
│   │   ├── canny.py              # Canny edge detection
│   │   ├── depth.py              # Monocular depth estimation
│   │   └── preprocessor.py       # Unified preprocessing dispatcher
│   ├── models/                   # Model loading and assembly
│   │   ├── __init__.py
│   │   └── loader.py             # ControlNet + pipeline loading
│   ├── inference/                # Generation orchestration
│   │   ├── __init__.py
│   │   └── generator.py          # High-level generation interface
│   └── utils/                    # Shared utilities
│       ├── __init__.py
│       └── io.py                 # Image I/O and grid visualization
├── scripts/
│   ├── generate.py               # Main text-to-image entry point
│   ├── generate_img2img.py       # Image-to-image with ControlNet
│   └── preprocess.py             # Standalone conditioning extraction
├── config/
│   ├── default.yaml              # Default parameters
│   └── multi_controlnet.yaml     # Multi-ControlNet config
└── examples/                     # Example images (empty, add your own)
```

**Why this structure?** The workflow separates three concerns that change independently: *conditioning preparation* (extracting spatial signals from images), *model management* (loading and assembling pipeline components), and *inference orchestration* (running generation with configured parameters). Each has its own directory under `src/`. Entry points in `scripts/` provide CLI access to the main operations.

---

## Configuration

Generation parameters can be set via command-line arguments or YAML config files in `config/`.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--controlnet-scale` | Strength of ControlNet influence (0.0-2.0). Lower values give more creative freedom. | `1.0` |
| `--guidance-start` | Fraction of denoising steps where ControlNet activates (0.0-1.0). | `0.0` |
| `--guidance-end` | Fraction of denoising steps where ControlNet deactivates (0.0-1.0). | `1.0` |
| `--guidance-scale` | Classifier-free guidance scale. Higher values follow the prompt more strictly. | `7.5` |
| `--steps` | Number of denoising steps. More steps = higher quality but slower. | `30` |
| `--conditioning-type` | Preprocessing method: `canny`, `depth`, or `none`. | `canny` |
| `--guess-mode` | Run ControlNet without text conditioning. | `false` |

### Conditioning Scale Guidelines

- **0.3-0.5**: Light guidance — preserves spatial hints while allowing significant creative freedom
- **0.7-0.8**: Moderate guidance — good balance for most use cases
- **1.0**: Standard guidance — strong adherence to the conditioning image
- **1.2-1.5**: Strong guidance — very strict spatial control, may reduce image quality

### Temporal Guidance (Start/End)

Control *when* during the denoising process the ControlNet is active:

- `--guidance-start 0.0 --guidance-end 1.0` — Full guidance (default)
- `--guidance-start 0.0 --guidance-end 0.5` — Guide early steps only (structure), allow creative freedom in details
- `--guidance-start 0.3 --guidance-end 0.8` — Skip initial noise and final refinement, guide the middle phase

---

## Detailed Usage

### Text-to-Image with Canny Edges

```bash
python scripts/generate.py \
    --image photo.jpg \
    --prompt "a watercolor painting of a cityscape" \
    --conditioning-type canny \
    --controlnet-model lllyasviel/sd-controlnet-canny \
    --controlnet-scale 1.0 \
    --steps 30 \
    --seed 42 \
    --save-conditioning
```

### Text-to-Image with Depth Maps

```bash
python scripts/generate.py \
    --image photo.jpg \
    --prompt "a fantasy landscape with mountains" \
    --conditioning-type depth \
    --controlnet-model lllyasviel/sd-controlnet-depth \
    --controlnet-scale 0.8 \
    --steps 30
```

### Image-to-Image Refinement

```bash
python scripts/generate_img2img.py \
    --input-image base_image.png \
    --control-image edges.png \
    --prompt "oil painting style" \
    --strength 0.7 \
    --controlnet-scale 0.8
```

### Multi-ControlNet (Multiple Conditioning Signals)

Combine Canny edges and depth simultaneously:

```bash
python scripts/generate.py \
    --image photo.jpg \
    --prompt "a detailed architectural rendering" \
    --conditioning-type none \
    --controlnet-model lllyasviel/sd-controlnet-canny lllyasviel/sd-controlnet-depth \
    --controlnet-scale 0.7 0.5 \
    --guidance-end 0.8 1.0
```

Note: When using `--conditioning-type none` with multi-ControlNet, you need to provide pre-processed conditioning images yourself, or use the single-ControlNet mode with automatic preprocessing.

### Using Pre-processed Conditioning Images

If you already have a conditioning image (e.g., from an external pose estimator):

```bash
python scripts/generate.py \
    --image my_edge_map.png \
    --prompt "a photorealistic portrait" \
    --conditioning-type none \
    --controlnet-model lllyasviel/sd-controlnet-canny
```

### Batch Generation with Different Seeds

```bash
python scripts/generate.py \
    --image input.png \
    --prompt "a beautiful garden" \
    --num-images 4 \
    --save-grid
```

---

## Available ControlNet Models

### Stable Diffusion 1.5

| Model ID | Conditioning Type |
|----------|-------------------|
| `lllyasviel/sd-controlnet-canny` | Canny edge maps |
| `lllyasviel/sd-controlnet-depth` | Depth maps |
| `lllyasviel/sd-controlnet-openpose` | Human pose skeletons |
| `lllyasviel/sd-controlnet-scribble` | Scribble/sketch lines |
| `lllyasviel/sd-controlnet-seg` | Segmentation masks |
| `lllyasviel/sd-controlnet-hed` | HED edge maps |
| `lllyasviel/sd-controlnet-mlsd` | Straight line segments |
| `lllyasviel/sd-controlnet-normal` | Normal maps |

### Stable Diffusion XL

| Model ID | Conditioning Type |
|----------|-------------------|
| `diffusers/controlnet-canny-sdxl-1.0` | Canny edge maps |
| `diffusers/controlnet-depth-sdxl-1.0` | Depth maps |

When using SDXL models, set `--base-model stabilityai/stable-diffusion-xl-base-1.0` and `--width 1024 --height 1024`.

---

## References

- [HuggingFace Diffusers ControlNet Guide](https://huggingface.co/docs/diffusers/using-diffusers/controlnet)
- [Adding Conditional Control to Text-to-Image Diffusion Models](https://arxiv.org/abs/2302.05543) (original ControlNet paper)
- [HuggingFace Diffusers Repository](https://github.com/huggingface/diffusers)

---

## License

Apache License 2.0
