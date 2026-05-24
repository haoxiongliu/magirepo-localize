import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--mask", required=True)
    parser.add_argument("--raw", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--crop")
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

    source = Image.open(args.source).convert("RGB")
    raw = Image.open(args.raw).convert("RGB")
    if args.crop:
        crop = [int(item) for item in args.crop.replace(",", " ").split()]
        raw = raw.crop(tuple(crop))
    raw = raw.resize(source.size, Image.Resampling.BICUBIC)
    mask = Image.open(args.mask).convert("L").resize(source.size, Image.Resampling.NEAREST)

    edit = np.asarray(mask) > 127
    src_arr = np.asarray(source)
    raw_arr = np.asarray(raw)
    comp = src_arr.copy()
    comp[edit] = raw_arr[edit]
    composited = Image.fromarray(comp, "RGB")
    diff, metrics = diff_image(source, composited)

    source.save(out_dir / "source.png")
    mask.save(out_dir / "mask.png")
    raw.save(out_dir / "raw.png")
    composited.save(out_dir / "composited.png")
    diff.save(out_dir / "diff_vs_source.png")
    manifest = {
        "label": args.label,
        "source": str(Path(args.source).resolve()),
        "mask": str(Path(args.mask).resolve()),
        "raw": str(Path(args.raw).resolve()),
        "metrics_vs_source": metrics,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False))


if __name__ == "__main__":
    main()
