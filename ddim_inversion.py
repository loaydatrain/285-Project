"""
ECE 285 Midterm: DDIM Inversion & Image Variation
- Invert a real image to noise via DDIM inversion
- Reconstruct from inverted noise (verify round-trip)
- Generate variations by swapping the text prompt
"""

import torch
from PIL import Image, ImageDraw
from pathlib import Path
from diffusers import StableDiffusionPipeline, DDIMScheduler
from torchvision.transforms.functional import to_tensor, to_pil_image

DEVICE = "cuda"
DTYPE = torch.float16
MODEL_ID = "sd-legacy/stable-diffusion-v1-5"
NUM_STEPS = 50
GUIDANCE_SCALE = 7.5
OUTPUT_DIR = Path("outputs")


# ── helpers ──────────────────────────────────────────────────────────────────

def encode_image(pipe, image: Image.Image) -> torch.Tensor:
    img = to_tensor(image).unsqueeze(0).to(DEVICE, dtype=DTYPE) * 2.0 - 1.0
    with torch.no_grad():
        return pipe.vae.encode(img).latent_dist.mean * pipe.vae.config.scaling_factor


def decode_latent(pipe, latent: torch.Tensor) -> Image.Image:
    with torch.no_grad():
        img = pipe.vae.decode(latent / pipe.vae.config.scaling_factor).sample
    img = (img.clamp(-1, 1)[0] + 1) / 2
    return to_pil_image(img.float().cpu())


def get_text_embeddings(pipe, prompt: str) -> torch.Tensor:
    toks = pipe.tokenizer(
        prompt, padding="max_length",
        max_length=pipe.tokenizer.model_max_length,
        truncation=True, return_tensors="pt",
    )
    with torch.no_grad():
        return pipe.text_encoder(toks.input_ids.to(DEVICE))[0].to(dtype=DTYPE)


# ── DDIM inversion (deterministic ODE forward: z_0 → z_T) ───────────────────
# No CFG during inversion — CFG breaks the ODE assumption and causes
# the trajectory to diverge, making reconstruction impossible.

@torch.no_grad()
def ddim_inversion(pipe, latent, prompt_embeds, num_steps=NUM_STEPS):
    scheduler = pipe.scheduler
    scheduler.set_timesteps(num_steps)
    timesteps = scheduler.timesteps.flip(0)  # ascending: small t → large t
    step_ratio = scheduler.config.num_train_timesteps // num_steps

    z = latent.clone()
    for t in timesteps:
        noise_pred = pipe.unet(z, t, encoder_hidden_states=prompt_embeds).sample

        # alpha where we currently ARE vs where we're GOING
        t_prev = t - step_ratio
        alpha_prev = scheduler.alphas_cumprod[t_prev] if t_prev >= 0 else scheduler.final_alpha_cumprod
        alpha_t = scheduler.alphas_cumprod[t]

        pred_x0 = (z - (1 - alpha_prev).sqrt() * noise_pred) / alpha_prev.sqrt()
        z = alpha_t.sqrt() * pred_x0 + (1 - alpha_t).sqrt() * noise_pred

    return z


# ── DDIM denoising (z_T → z_0) ──────────────────────────────────────────────

@torch.no_grad()
def ddim_denoise(pipe, latent_T, prompt_embeds, num_steps=NUM_STEPS, guidance_scale=1.0):
    scheduler = pipe.scheduler
    scheduler.set_timesteps(num_steps)
    timesteps = scheduler.timesteps  # descending: large t → small t
    step_ratio = scheduler.config.num_train_timesteps // num_steps

    uncond = get_text_embeddings(pipe, "") if guidance_scale > 1.0 else None

    z = latent_T.clone()
    for t in timesteps:
        if guidance_scale > 1.0:
            z_in = torch.cat([z, z])
            cond = torch.cat([uncond, prompt_embeds])
            noise_pred = pipe.unet(z_in, t, encoder_hidden_states=cond).sample
            noise_u, noise_c = noise_pred.chunk(2)
            noise_pred = noise_u + guidance_scale * (noise_c - noise_u)
        else:
            noise_pred = pipe.unet(z, t, encoder_hidden_states=prompt_embeds).sample

        t_prev = t - step_ratio
        alpha_t = scheduler.alphas_cumprod[t]
        alpha_prev = scheduler.alphas_cumprod[t_prev] if t_prev >= 0 else scheduler.final_alpha_cumprod

        pred_x0 = (z - (1 - alpha_t).sqrt() * noise_pred) / alpha_t.sqrt()
        z = alpha_prev.sqrt() * pred_x0 + (1 - alpha_prev).sqrt() * noise_pred

    return z


# ── main ─────────────────────────────────────────────────────────────────────

def make_grid(imgs, labels, out_path, cols=4):
    W, H = imgs[0].size
    rows = -(-len(imgs) // cols)  # ceil division
    row_h = H + 30
    grid = Image.new("RGB", (W * cols, row_h * rows), "white")
    draw = ImageDraw.Draw(grid)
    for idx, (img, lbl) in enumerate(zip(imgs, labels)):
        r, c = divmod(idx, cols)
        grid.paste(img, (c * W, r * row_h + 30))
        draw.text((c * W + 10, r * row_h + 5), lbl, fill="black")
    grid.save(out_path)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, default=None,
                        help="Path to a real input image (skip to generate one)")
    parser.add_argument("--prompt", type=str, default="a photo of a person",
                        help="Text prompt describing the input image")
    parser.add_argument("--variations", type=str, nargs="+", default=None,
                        help="Variation prompts (space-separated, quoted)")
    parser.add_argument("--output", type=str, default="outputs")
    args = parser.parse_args()

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    print("Loading Stable Diffusion v1.5 …")
    pipe = StableDiffusionPipeline.from_pretrained(
        MODEL_ID, torch_dtype=DTYPE,
        scheduler=DDIMScheduler.from_pretrained(MODEL_ID, subfolder="scheduler"),
    ).to(DEVICE)

    # Source image: load from file or generate
    if args.image:
        print(f"Loading image: {args.image}")
        src_img = Image.open(args.image).convert("RGB")
        w, h = src_img.size
        s = min(w, h)
        left, top = (w - s) // 2, (h - s) // 2
        src_img = src_img.crop((left, top, left + s, top + s)).resize((512, 512))
    else:
        print(f"Generating source image: '{args.prompt}'")
        src_img = pipe(args.prompt, num_inference_steps=NUM_STEPS,
                       guidance_scale=GUIDANCE_SCALE).images[0]
    src_img.save(out / "01_source.png")

    # DDIM inversion (no CFG)
    print("Running DDIM inversion …")
    z0 = encode_image(pipe, src_img)
    src_embeds = get_text_embeddings(pipe, args.prompt)
    z_T = ddim_inversion(pipe, z0, src_embeds)

    # Reconstruction (no CFG — matches inversion conditions)
    print("Reconstructing …")
    z0_recon = ddim_denoise(pipe, z_T, src_embeds, guidance_scale=1.0)
    recon_img = decode_latent(pipe, z0_recon)
    recon_img.save(out / "02_reconstruction.png")

    # Variations (CFG + new prompts)
    variation_prompts = args.variations or [
        args.prompt + ", wearing sunglasses",
        args.prompt + ", wearing a black suit and tie",
        args.prompt + ", as an elderly person with white hair",
        args.prompt + ", oil painting style",
        args.prompt + ", in a snowy outdoor background",
        args.prompt + ", pencil sketch on paper",
    ]
    var_imgs = []
    for i, vp in enumerate(variation_prompts):
        print(f"Variation {i+1}: '{vp}'")
        vp_embeds = get_text_embeddings(pipe, vp)
        z0_var = ddim_denoise(pipe, z_T, vp_embeds, guidance_scale=GUIDANCE_SCALE)
        var_img = decode_latent(pipe, z0_var)
        var_img.save(out / f"03_variation_{i+1}.png")
        var_imgs.append(var_img)

    short = [v.replace(args.prompt, "").strip(", ") or v for v in variation_prompts]
    labels = ["Source", "Reconstruction"] + [f"→ {s}" for s in short]
    make_grid([src_img, recon_img] + var_imgs, labels, out / "summary_grid.png")
    print(f"Done – outputs saved to {out}/")


if __name__ == "__main__":
    main()
