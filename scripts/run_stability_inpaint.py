import argparse
import json
import os
from pathlib import Path

import numpy as np
import requests
from PIL import Image, ImageChops


DEFAULT_PROMPT = (
    "Remove all text, lettering, captions, and white text outlines inside the mask. "
    "Reconstruct the original manga artwork underneath. Do not add any text, symbols, signs, speech bubbles, watermarks, or captions. "
    "Preserve the original line art, colors, clothing, skin, pose, and background continuity."
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--mask", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--negative-prompt", default="text, letters, captions, watermark, speech bubble, sign, logo")
    parser.add_argument("--endpoint", default="https://api.stability.ai/v2beta/stable-image/edit/inpaint")
    parser.add_argument("--api-key-env", default="STABILITY_API_KEY")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--label", default="stability_inpaint")
    parser.add_argument("--source-for-composite")
    parser.add_argument("--mask-for-composite")
    parser.add_argument("--crop")
    return parser.parse_args()


def prepare_inputs(image_path, mask_path, out_dir):
    image = Image.open(image_path).convert("RGB")
    mask = Image.open(mask_path).convert("L")
    if image.size != mask.size:
        raise SystemExit(f"image and mask size mismatch: {image.size} vs {mask.size}")
    request_image = out_dir / "request_image.png"
    request_mask = out_dir / "request_mask.png"
    image.save(request_image)
    Image.fromarray(np.where(np.asarray(mask) > 127, 255, 0).astype(np.uint8), "L").save(request_mask)
    return request_image, request_mask


def diff_image(a, b):
    diff = ImageChops.difference(a.convert("RGB"), b.convert("RGB"))
    arr = np.asarray(diff)
    boosted = np.clip(arr.astype(np.int16) * 4, 0, 255).astype(np.uint8)
    return Image.fromarray(boosted, "RGB"), {
        "mae": float(arr.mean()),
        "rms": float(np.sqrt((arr.astype(np.float32) ** 2).mean())),
        "changed_gt12_pct": float((arr.max(axis=2) > 12).mean() * 100),
    }


def hard_composite(args, raw_api_path, out_dir):
    source_path = Path(args.source_for_composite or args.image).expanduser().resolve()
    mask_path = Path(args.mask_for_composite or args.mask).expanduser().resolve()
    source = Image.open(source_path).convert("RGB")
    mask = Image.open(mask_path).convert("L").resize(source.size, Image.Resampling.NEAREST)
    raw = Image.open(raw_api_path).convert("RGB")
    if args.crop:
        raw = raw.crop(tuple(int(item) for item in args.crop.replace(",", " ").split()))
    raw = raw.resize(source.size, Image.Resampling.BICUBIC)
    edit = np.asarray(mask) > 127
    comp = np.asarray(source).copy()
    comp[edit] = np.asarray(raw)[edit]
    composited = Image.fromarray(comp, "RGB")
    diff, metrics = diff_image(source, composited)
    source.save(out_dir / "source.png")
    mask.save(out_dir / "mask.png")
    raw.save(out_dir / "raw.png")
    composited.save(out_dir / "composited.png")
    diff.save(out_dir / "diff_vs_source.png")
    return metrics, source.size, Image.open(raw_api_path).size


def main():
    args = parse_args()
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    image_path = Path(args.image).expanduser().resolve()
    mask_path = Path(args.mask).expanduser().resolve()
    request_image, request_mask = prepare_inputs(image_path, mask_path, out_dir)
    redacted = {
        "endpoint": args.endpoint,
        "image": f"<multipart png {request_image.stat().st_size} bytes>",
        "mask": f"<multipart png {request_mask.stat().st_size} bytes>",
        "prompt": args.prompt,
        "negative_prompt": args.negative_prompt,
        "seed": args.seed,
        "output_format": "png",
    }
    (out_dir / "request_payload.redacted.json").write_text(json.dumps(redacted, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.dry_run:
        print(json.dumps({"dry_run": True, "request": str(out_dir / "request_payload.redacted.json")}, ensure_ascii=False))
        return

    token = os.environ.get(args.api_key_env)
    if not token:
        raise SystemExit(f"missing API key env: {args.api_key_env}")
    with request_image.open("rb") as image_file, request_mask.open("rb") as mask_file:
        response = requests.post(
            args.endpoint,
            headers={"authorization": f"Bearer {token}", "accept": "image/*"},
            files={"image": image_file, "mask": mask_file},
            data={
                "prompt": args.prompt,
                "negative_prompt": args.negative_prompt,
                "seed": args.seed,
                "output_format": "png",
            },
            timeout=180,
        )
    if response.status_code >= 400:
        raise SystemExit(f"HTTP {response.status_code}: {response.text}")
    raw_api = out_dir / "raw_api.png"
    raw_api.write_bytes(response.content)
    metrics, source_size, raw_api_size = hard_composite(args, raw_api, out_dir)
    manifest = {
        "label": args.label,
        "endpoint": args.endpoint,
        "prompt": args.prompt,
        "negative_prompt": args.negative_prompt,
        "image": str(image_path),
        "mask": str(mask_path),
        "source_for_composite": str(Path(args.source_for_composite or args.image).expanduser().resolve()),
        "mask_for_composite": str(Path(args.mask_for_composite or args.mask).expanduser().resolve()),
        "crop": args.crop,
        "source_size": source_size,
        "raw_api_size": raw_api_size,
        "metrics_vs_source": metrics,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False))


if __name__ == "__main__":
    main()
