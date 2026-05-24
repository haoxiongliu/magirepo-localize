import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from diffusers import StableDiffusionInpaintPipeline


DEFAULT_PROMPT = (
    "clean anime manga panel, remove all Japanese lettering and restore the underlying character, "
    "hair, face, clothing, background, color gradients, and black line art, no text, no letters, "
    "no speech bubble, no watermark"
)
DEFAULT_NEGATIVE = (
    "text, letters, Japanese text, watermark, logo, speech bubble, caption box, blurry, low quality, "
    "deformed, extra face, extra body, wrong character"
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--mask", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model", default="runwayml/stable-diffusion-inpainting")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--negative-prompt", default=DEFAULT_NEGATIVE)
    parser.add_argument("--steps", type=int, default=35)
    parser.add_argument("--guidance-scale", type=float, default=7.5)
    parser.add_argument("--seed", type=int, default=123)
    return parser.parse_args()


def load_rgb(path):
    return Image.open(path).convert("RGB")


def load_mask(path):
    return Image.open(path).convert("L")


def composite(source, raw, mask):
    if raw.size != source.size:
        raw = raw.resize(source.size, Image.Resampling.LANCZOS)
    alpha = (np.array(mask.convert("L"), dtype=np.float32) / 255.0)[:, :, None]
    src = np.array(source.convert("RGB"), dtype=np.float32)
    gen = np.array(raw.convert("RGB"), dtype=np.float32)
    return Image.fromarray(np.clip(np.round(src * (1.0 - alpha) + gen * alpha), 0, 255).astype(np.uint8), "RGB")


def diff_image(left, right):
    diff = np.abs(np.array(left, dtype=np.int16) - np.array(right, dtype=np.int16))
    return Image.fromarray(np.clip(diff, 0, 255).astype(np.uint8), "RGB"), diff


def metrics(diff):
    changed = np.any(diff > 12, axis=2)
    return {
        "mae": float(diff.mean()),
        "rms": float(np.sqrt(np.mean(diff.astype(np.float32) ** 2))),
        "changed_gt_12_pct": float(changed.mean() * 100),
    }


def main():
    args = parse_args()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    image = load_rgb(args.image)
    mask = load_mask(args.mask)
    width, height = image.size
    if width % 8 or height % 8:
        raise SystemExit(f"image size must be divisible by 8, got {width}x{height}")

    pipe = StableDiffusionInpaintPipeline.from_pretrained(
        args.model,
        torch_dtype=torch.float16,
        variant="fp16",
        use_safetensors=True,
        safety_checker=None,
        requires_safety_checker=False,
    )
    pipe.enable_attention_slicing()
    pipe = pipe.to("cuda")
    generator = torch.Generator(device="cuda").manual_seed(args.seed)
    raw = pipe(
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        image=image,
        mask_image=mask,
        width=width,
        height=height,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance_scale,
        generator=generator,
    ).images[0]

    result = composite(image, raw, mask)
    diff, diff_arr = diff_image(result, image)
    raw.save(output_dir / "raw.png")
    result.save(output_dir / "composited.png")
    diff.save(output_dir / "diff_vs_source.png")
    manifest = {
        "image": str(Path(args.image).resolve()),
        "mask": str(Path(args.mask).resolve()),
        "output_dir": str(output_dir),
        "model": args.model,
        "prompt": args.prompt,
        "negative_prompt": args.negative_prompt,
        "size": [width, height],
        "steps": args.steps,
        "guidance_scale": args.guidance_scale,
        "seed": args.seed,
        "vs_source": metrics(diff_arr),
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(json.dumps(manifest, ensure_ascii=False))


if __name__ == "__main__":
    main()
