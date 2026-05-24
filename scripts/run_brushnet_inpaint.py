import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageChops

from diffusers import BrushNetModel, StableDiffusionBrushNetPipeline, UniPCMultistepScheduler


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--mask", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--brushnet-model", required=True)
    parser.add_argument("--prompt", default="anime manga panel with no text, remove all Japanese text and restore the original illustration underneath, same characters, same clothes, same hair, same line art, same background, clean artwork")
    parser.add_argument("--negative-prompt", default="text, letters, words, watermark, logo, speech bubble, caption, subtitle, blurry, deformed, extra character")
    parser.add_argument("--steps", type=int, default=35)
    parser.add_argument("--guidance-scale", type=float, default=7.5)
    parser.add_argument("--condition-scale", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=1234)
    return parser.parse_args()


def diff_image(a, b):
    diff = ImageChops.difference(a.convert("RGB"), b.convert("RGB"))
    arr = np.asarray(diff)
    boosted = np.clip(arr.astype(np.int16) * 4, 0, 255).astype(np.uint8)
    return Image.fromarray(boosted, "RGB"), {
        "mae": float(arr.mean()),
        "rms": float(np.sqrt((arr.astype(np.float32) ** 2).mean())),
        "changed_gt12_pct": float((arr.max(axis=2) > 12).mean() * 100),
    }


def hard_composite(source, generated, mask):
    source = source.convert("RGB")
    generated = generated.convert("RGB").resize(source.size, Image.Resampling.BICUBIC)
    edit = np.asarray(mask.convert("L").resize(source.size, Image.Resampling.NEAREST)) > 127
    src = np.asarray(source)
    gen = np.asarray(generated)
    out = src.copy()
    out[edit] = gen[edit]
    return Image.fromarray(out, "RGB")


def masked_input(source, mask):
    edit = np.asarray(mask.convert("L")) > 127
    src = np.asarray(source.convert("RGB")).copy()
    src[edit] = 0
    return Image.fromarray(src, "RGB")


def main():
    args = parse_args()
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    source = Image.open(args.image).convert("RGB")
    mask = Image.open(args.mask).convert("L").resize(source.size, Image.Resampling.NEAREST)
    init = masked_input(source, mask)
    mask_rgb = Image.merge("RGB", (mask, mask, mask))

    brushnet = BrushNetModel.from_pretrained(
        args.brushnet_model,
        torch_dtype=torch.float16,
        variant="fp16",
        use_safetensors=True,
    )
    pipe = StableDiffusionBrushNetPipeline.from_pretrained(
        args.base_model,
        brushnet=brushnet,
        torch_dtype=torch.float16,
        variant="fp16",
        use_safetensors=True,
        low_cpu_mem_usage=False,
    )
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.safety_checker = None
    pipe.to("cuda")

    generator = torch.Generator("cuda").manual_seed(args.seed)
    raw = pipe(
        args.prompt,
        init,
        mask_rgb,
        negative_prompt=args.negative_prompt,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance_scale,
        brushnet_conditioning_scale=args.condition_scale,
        generator=generator,
    ).images[0].convert("RGB")

    composited = hard_composite(source, raw, mask)
    diff, metrics = diff_image(source, composited)

    source.save(out_dir / "source.png")
    mask.save(out_dir / "mask.png")
    init.save(out_dir / "masked_input.png")
    raw.save(out_dir / "raw.png")
    composited.save(out_dir / "composited.png")
    diff.save(out_dir / "diff_vs_source.png")
    manifest = {
        "image": str(Path(args.image).resolve()),
        "mask": str(Path(args.mask).resolve()),
        "base_model": args.base_model,
        "brushnet_model": args.brushnet_model,
        "prompt": args.prompt,
        "negative_prompt": args.negative_prompt,
        "steps": args.steps,
        "guidance_scale": args.guidance_scale,
        "condition_scale": args.condition_scale,
        "seed": args.seed,
        "metrics_vs_source": metrics,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False))


if __name__ == "__main__":
    main()
