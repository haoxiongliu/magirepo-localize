import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageChops


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--mask", required=True)
    parser.add_argument("--model", default="tmp/models/aot-inpainting/aot_folded.onnx")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--label", default="aot_onnx")
    parser.add_argument("--input-range", choices=["minus-one-one", "zero-one"], default="zero-one")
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


def main():
    args = parse_args()
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    image_path = Path(args.image).expanduser().resolve()
    mask_path = Path(args.mask).expanduser().resolve()
    model_path = Path(args.model).expanduser().resolve()

    image = Image.open(image_path).convert("RGB")
    mask = Image.open(mask_path).convert("L")
    if image.size != mask.size:
        raise SystemExit(f"image and mask size mismatch: {image.size} vs {mask.size}")
    arr = np.asarray(image).astype(np.float32)
    if args.input_range == "minus-one-one":
        arr = arr / 127.5 - 1.0
    else:
        arr = arr / 255.0
    mask_arr = (np.asarray(mask).astype(np.float32) > 127).astype(np.float32)

    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    raw = session.run(None, {
        "image": arr.transpose(2, 0, 1)[None],
        "mask": mask_arr[None, None],
    })[0][0].transpose(1, 2, 0)
    if raw.min() < -0.1:
        raw_rgb = ((raw + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
    else:
        raw_rgb = (raw * 255).clip(0, 255).astype(np.uint8)
    src = np.asarray(image)
    comp = src.copy()
    comp[mask_arr > 0.5] = raw_rgb[mask_arr > 0.5]

    raw_img = Image.fromarray(raw_rgb, "RGB")
    comp_img = Image.fromarray(comp, "RGB")
    diff, metrics = diff_image(image, comp_img)
    image.save(out_dir / "source.png")
    mask.save(out_dir / "mask.png")
    raw_img.save(out_dir / "raw.png")
    comp_img.save(out_dir / "composited.png")
    diff.save(out_dir / "diff_vs_source.png")
    manifest = {
        "label": args.label,
        "image": str(image_path),
        "mask": str(mask_path),
        "model": str(model_path),
        "input_range": args.input_range,
        "metrics_vs_source": metrics,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False))


if __name__ == "__main__":
    main()
