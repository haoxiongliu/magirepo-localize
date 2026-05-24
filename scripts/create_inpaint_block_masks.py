import argparse
import json
import os
from html import escape
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("--reference")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--bbox")
    parser.add_argument("--panel-manifest")
    parser.add_argument("--panel-index", type=int)
    parser.add_argument(
        "--method",
        choices=["reference-block", "reference-bbox", "dense-text"],
        default="reference-block",
    )
    parser.add_argument("--diff-threshold", type=int, default=32)
    parser.add_argument("--seed-dilate", type=int, default=8)
    parser.add_argument("--block-pad", type=int, default=24)
    parser.add_argument("--inner-margin", type=int, default=4)
    parser.add_argument("--dense-dilate", type=int, default=9)
    return parser.parse_args()


def load_rgb(path):
    return Image.open(path).convert("RGB")


def mask_to_array(mask):
    return np.array(mask.convert("L")) > 0


def parse_bbox(value):
    if not value:
        return None
    parts = [int(item) for item in value.replace(",", " ").split()]
    if len(parts) != 4:
        raise SystemExit("--bbox expects x1,y1,x2,y2")
    return parts


def bbox_from_panel(args):
    if not args.panel_manifest or not args.panel_index:
        return None
    payload = json.loads(Path(args.panel_manifest).read_text(encoding="utf-8"))
    for panel in payload["panels"]:
        if panel["index"] == args.panel_index:
            return panel["detected_bbox"]
    raise SystemExit(f"panel index not found: {args.panel_index}")


def pad_bbox(bbox, pad, size):
    width, height = size
    return [
        max(bbox[0] - pad, 0),
        max(bbox[1] - pad, 0),
        min(bbox[2] + pad, width),
        min(bbox[3] + pad, height),
    ]


def bbox_from_mask(mask):
    arr = mask_to_array(mask)
    ys, xs = np.where(arr)
    if len(xs) == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def dilate(mask, radius):
    result = mask.convert("L")
    for _ in range(max(radius, 0)):
        result = result.filter(ImageFilter.MaxFilter(3))
    return result


def erode(mask, radius):
    result = mask.convert("L")
    for _ in range(max(radius, 0)):
        result = result.filter(ImageFilter.MinFilter(3))
    return result


def close(mask, radius):
    return erode(dilate(mask, radius), radius)


def crop_region(image, bbox):
    return image.crop(tuple(bbox))


def reference_block_mask(source, reference, region_bbox, args):
    source_arr = np.asarray(source).astype(np.int16)
    reference_arr = np.asarray(reference).astype(np.int16)
    diff = np.abs(source_arr - reference_arr).max(axis=2)
    seed = diff >= args.diff_threshold
    region = np.zeros(seed.shape, dtype=bool)
    x1, y1, x2, y2 = region_bbox
    region[y1:y2, x1:x2] = True
    seed &= region

    seed_mask = Image.fromarray(np.where(seed, 255, 0).astype(np.uint8), "L")
    block_mask = close(dilate(seed_mask, args.seed_dilate), max(args.seed_dilate // 2, 1))
    seed_bbox = bbox_from_mask(block_mask)
    if seed_bbox is None:
        return block_mask, None

    block_bbox = pad_bbox(seed_bbox, args.block_pad, source.size)
    block_bbox = [
        max(block_bbox[0], region_bbox[0] + args.inner_margin),
        max(block_bbox[1], region_bbox[1] + args.inner_margin),
        min(block_bbox[2], region_bbox[2] - args.inner_margin),
        min(block_bbox[3], region_bbox[3] - args.inner_margin),
    ]
    arr = np.array(block_mask)
    keep = np.zeros(arr.shape, dtype=bool)
    keep[region_bbox[1]:region_bbox[3], region_bbox[0]:region_bbox[2]] = True
    arr[~keep] = 0
    mask = Image.fromarray(arr.astype(np.uint8), "L")
    return mask, block_bbox


def reference_bbox_mask(source, reference, region_bbox, args):
    mask, block_bbox = reference_block_mask(source, reference, region_bbox, args)
    if block_bbox is None:
        return mask, None
    rect = Image.new("L", source.size, 0)
    draw = ImageDraw.Draw(rect)
    draw.rectangle(block_bbox, fill=255)
    return rect, block_bbox


def dense_text_mask(source, region_bbox, args):
    arr = np.asarray(source.convert("RGB")).astype(np.int16)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    max_rgb = arr.max(axis=2)
    min_rgb = arr.min(axis=2)
    sat = max_rgb - min_rgb
    dark = min_rgb < 105
    near_white_text = (min_rgb > 205) & (sat < 45)
    red = (r > 135) & (r - g > 40) & (r - b > 30)
    purple_or_blue = (sat > 55) & ((b > 105) | (r > 125)) & (min_rgb < 190)
    seed = dark | red | purple_or_blue | near_white_text

    region = np.zeros(seed.shape, dtype=bool)
    x1, y1, x2, y2 = region_bbox
    region[y1:y2, x1:x2] = True
    seed &= region

    # Avoid treating large plain white areas as text. Keep white seeds only near dark/colored glyphs.
    non_white_seed = (dark | red | purple_or_blue) & region
    neighborhood = Image.fromarray(np.where(non_white_seed, 255, 0).astype(np.uint8), "L")
    for _ in range(4):
        neighborhood = neighborhood.filter(ImageFilter.MaxFilter(3))
    neighborhood = np.array(neighborhood) > 0
    seed &= (~near_white_text) | neighborhood

    mask = Image.fromarray(np.where(seed, 255, 0).astype(np.uint8), "L")
    mask = dilate(mask, args.dense_dilate)
    mask = close(mask, args.dense_dilate)
    arr_mask = np.array(mask)
    arr_region = region
    arr_mask[~arr_region] = 0
    mask = Image.fromarray(arr_mask.astype(np.uint8), "L")
    return mask, bbox_from_mask(mask)


def overlay_image(source, mask):
    base = source.convert("RGBA")
    mask_arr = np.array(mask.convert("L"))
    overlay = Image.new("RGBA", source.size, (255, 0, 0, 0))
    overlay.putalpha(Image.fromarray((mask_arr * 0.38).astype(np.uint8), "L"))
    return Image.alpha_composite(base, overlay).convert("RGB")


def write_html(output_dir, rows):
    cells = []
    for label, path in rows:
        rel = os.path.relpath(path.resolve(), output_dir.resolve()).replace(os.sep, "/")
        cells.append(
            f'<td><a href="{escape(rel)}" target="_blank">'
            f'<img src="{escape(rel)}" alt="{escape(label)}"></a>'
            f'<div>{escape(label)}</div></td>'
        )
    html = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Block mask preview</title>
  <style>
    body {{ font-family: sans-serif; margin: 24px; background: #f6f6f2; }}
    table {{ border-spacing: 12px; }}
    td {{ background: white; border: 1px solid #ddd; padding: 8px; vertical-align: top; }}
    img {{ width: 360px; max-height: 620px; object-fit: contain; display: block; }}
    div {{ margin-top: 6px; color: #555; }}
  </style>
</head>
<body>
  <h1>Block mask preview</h1>
  <p>Click any image for full resolution.</p>
  <table><tr>{''.join(cells)}</tr></table>
</body>
</html>
"""
    path = output_dir / "index.html"
    path.write_text(html, encoding="utf-8")
    return path


def main():
    args = parse_args()
    source_path = Path(args.source).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    source = load_rgb(source_path)
    reference = load_rgb(Path(args.reference).expanduser().resolve()) if args.reference else None

    region_bbox = parse_bbox(args.bbox) or bbox_from_panel(args) or [0, 0, source.width, source.height]
    if args.method == "reference-block":
        if reference is None:
            raise SystemExit("--method reference-block requires --reference")
        mask, block_bbox = reference_block_mask(source, reference, region_bbox, args)
    elif args.method == "reference-bbox":
        if reference is None:
            raise SystemExit("--method reference-bbox requires --reference")
        mask, block_bbox = reference_bbox_mask(source, reference, region_bbox, args)
    else:
        mask, block_bbox = dense_text_mask(source, region_bbox, args)

    crop_bbox = pad_bbox(block_bbox or region_bbox, args.block_pad, source.size)
    source_crop = crop_region(source, crop_bbox)
    mask_crop = crop_region(mask, crop_bbox)
    overlay = overlay_image(source, mask)
    overlay_crop = crop_region(overlay, crop_bbox)

    source_path_out = output_dir / "source.png"
    mask_path = output_dir / "mask.png"
    overlay_path = output_dir / "overlay.png"
    crop_path = output_dir / "crop_source.png"
    crop_mask_path = output_dir / "crop_mask.png"
    crop_overlay_path = output_dir / "crop_overlay.png"
    source.save(source_path_out)
    mask.save(mask_path)
    overlay.save(overlay_path)
    source_crop.save(crop_path)
    mask_crop.save(crop_mask_path)
    overlay_crop.save(crop_overlay_path)

    manifest = {
        "source": str(source_path),
        "reference": str(Path(args.reference).expanduser().resolve()) if args.reference else None,
        "method": args.method,
        "region_bbox": region_bbox,
        "block_bbox": block_bbox,
        "crop_bbox": crop_bbox,
        "mask_path": str(mask_path),
        "crop_mask_path": str(crop_mask_path),
        "coverage_pct": float(mask_to_array(mask).mean() * 100),
        "crop_coverage_pct": float(mask_to_array(mask_crop).mean() * 100),
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    report = write_html(
        output_dir,
        [
            ("source", source_path_out),
            ("mask", mask_path),
            ("overlay", overlay_path),
            ("crop source", crop_path),
            ("crop mask", crop_mask_path),
            ("crop overlay", crop_overlay_path),
        ],
    )
    print(json.dumps({**manifest, "report": str(report)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
