# ECE 285 — DDIM Inversion & Image Variation

This project implements DDIM inversion using Stable Diffusion v1.5. Given an input image, the code inverts it to a noise latent via the deterministic DDIM ODE, then reconstructs it (verifying the round-trip) and generates variations by denoising with different text prompts.

## Requirements

- Python 3.10+
- PyTorch with CUDA
- `diffusers`, `transformers`, `torchvision`, `Pillow`

## Usage

**With a real image:**

```bash
python ddim_inversion.py \
  --image photo.jpg \
  --prompt "a portrait photo of a smiling man" \
  --variations \
    "a portrait photo of a smiling man, wearing sunglasses" \
    "an oil painting portrait of a smiling man" \
  --output outputs/my_run
```

**Auto-generate a source image (no `--image`):**

```bash
python ddim_inversion.py \
  --prompt "a photo of a cat sitting on a windowsill" \
  --output outputs/cat
```

## Arguments

| Flag | Description |
|------|-------------|
| `--image` | Path to input image (optional; generates one if omitted) |
| `--prompt` | Text description of the input image |
| `--variations` | List of variation prompts (defaults provided if omitted) |
| `--output` | Output directory (default: `outputs`) |

## Outputs

Each run saves to the output directory:

- `01_source.png` — input image
- `02_reconstruction.png` — round-trip reconstruction from inverted noise
- `03_variation_N.png` — each variation
- `summary_grid.png` — 4-column grid of all results
