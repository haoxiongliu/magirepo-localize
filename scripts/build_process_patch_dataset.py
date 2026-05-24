import argparse
import json
import os
import shutil
from html import escape
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", default="resources/sources")
    parser.add_argument("--blank-dir", default="resources/blanks")
    parser.add_argument("--output-root", default="resources/datasets/process_patches")
    parser.add_argument("--names", nargs="*")
    parser.add_argument("--diff-threshold", type=int, default=28)
    parser.add_argument("--close-radius", type=int, default=5)
    parser.add_argument("--dilate-radius", type=int, default=8)
    parser.add_argument("--group-close-radius", type=int, default=8)
    parser.add_argument("--group-dilate-radius", type=int, default=14)
    parser.add_argument("--min-component-area", type=int, default=600)
    parser.add_argument("--max-component-area-ratio", type=float, default=0.22)
    parser.add_argument("--patch-size", type=int, default=512)
    parser.add_argument("--patch-pad", type=int, default=48)
    parser.add_argument("--tile-stride", type=int, default=384)
    parser.add_argument("--min-tile-mask-area", type=int, default=500)
    parser.add_argument("--max-steps-per-page", type=int, default=64)
    parser.add_argument("--preview-limit", type=int, default=80)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def load_rgb(path):
    return np.array(Image.open(path).convert("RGB"))


def save_rgb(path, image):
    Image.fromarray(image.astype(np.uint8), "RGB").save(path)


def save_mask(path, mask):
    Image.fromarray(np.where(mask, 255, 0).astype(np.uint8), "L").save(path)


def morph(mask, close_radius, dilate_radius):
    arr = np.where(mask, 255, 0).astype(np.uint8)
    if close_radius > 0:
        size = close_radius * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        arr = cv2.morphologyEx(arr, cv2.MORPH_CLOSE, kernel)
    if dilate_radius > 0:
        size = dilate_radius * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        arr = cv2.dilate(arr, kernel)
    return arr > 0


def mask_from_pair(source, blank, args):
    diff = np.abs(source.astype(np.int16) - blank.astype(np.int16)).max(axis=2)
    return morph(diff >= args.diff_threshold, args.close_radius, args.dilate_radius)


def bbox_from_mask(mask):
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def connected_components(mask, group_mask, args):
    labels_count, labels, stats, _ = cv2.connectedComponentsWithStats(
        np.where(group_mask, 255, 0).astype(np.uint8),
        8,
    )
    max_area = mask.shape[0] * mask.shape[1] * args.max_component_area_ratio
    rows = []
    for label in range(1, labels_count):
        x, y, width, height, area = stats[label]
        if area < args.min_component_area or area > max_area:
            continue
        component = labels == label
        change_area = int(np.count_nonzero(mask & component))
        if change_area < args.min_component_area:
            continue
        rows.append(
            {
                "label": int(label),
                "bbox": [int(x), int(y), int(x + width), int(y + height)],
                "area": int(area),
                "change_area": change_area,
                "mask": component,
            }
        )
    rows.sort(key=lambda item: (item["bbox"][1] // 96, -item["bbox"][0]))
    return rows[: args.max_steps_per_page]


def fit_crop(bbox, size, args):
    width, height = size
    x1, y1, x2, y2 = bbox
    x1 = max(x1 - args.patch_pad, 0)
    y1 = max(y1 - args.patch_pad, 0)
    x2 = min(x2 + args.patch_pad, width)
    y2 = min(y2 + args.patch_pad, height)

    if args.patch_size <= 0:
        return [x1, y1, x2, y2]

    crop_width = x2 - x1
    crop_height = y2 - y1
    side = max(args.patch_size, crop_width, crop_height)
    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2
    x1 = cx - side // 2
    y1 = cy - side // 2
    x2 = x1 + side
    y2 = y1 + side

    if x1 < 0:
        x2 -= x1
        x1 = 0
    if y1 < 0:
        y2 -= y1
        y1 = 0
    if x2 > width:
        x1 -= x2 - width
        x2 = width
    if y2 > height:
        y1 -= y2 - height
        y2 = height
    return [max(x1, 0), max(y1, 0), min(x2, width), min(y2, height)]


def tile_starts(start, end, tile_size, stride, limit):
    if end - start <= tile_size:
        center = (start + end) // 2
        x = center - tile_size // 2
        x = min(max(x, 0), max(limit - tile_size, 0))
        return [x]

    first = max(min(start, limit - tile_size), 0)
    last = max(min(end - tile_size, limit - tile_size), 0)
    values = list(range(first, last + 1, max(stride, 1)))
    if not values or values[-1] != last:
        values.append(last)
    return sorted(set(values))


def crop_boxes_for_component(bbox, step_mask, size, args):
    width, height = size
    if args.patch_size <= 0:
        return [fit_crop(bbox, size, args)]

    x1, y1, x2, y2 = bbox
    x1 = max(x1 - args.patch_pad, 0)
    y1 = max(y1 - args.patch_pad, 0)
    x2 = min(x2 + args.patch_pad, width)
    y2 = min(y2 + args.patch_pad, height)
    patch_size = args.patch_size

    xs = tile_starts(x1, x2, patch_size, args.tile_stride, width)
    ys = tile_starts(y1, y2, patch_size, args.tile_stride, height)
    boxes = []
    for y in ys:
        for x in xs:
            crop_bbox = [x, y, min(x + patch_size, width), min(y + patch_size, height)]
            if np.count_nonzero(crop_array(step_mask, crop_bbox)) >= args.min_tile_mask_area:
                boxes.append(crop_bbox)
    return boxes


def crop_array(arr, bbox):
    x1, y1, x2, y2 = bbox
    return arr[y1:y2, x1:x2]


def replace_mask(base, replacement, mask):
    out = base.copy()
    out[mask] = replacement[mask]
    return out


def page_pairs(source_dir, blank_dir, names):
    blanks = {
        path.stem: path
        for path in sorted(blank_dir.iterdir())
        if path.suffix.lower() in IMAGE_EXTENSIONS
    }
    allowed = set(names) if names else None
    for source_path in sorted(source_dir.iterdir()):
        if source_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        if allowed and source_path.stem not in allowed:
            continue
        blank_path = blanks.get(source_path.stem)
        if blank_path:
            yield source_path.stem, source_path, blank_path


def write_sample(sample_dir, source, current, next_image, final, full_mask, step_mask, crop_bbox):
    sample_dir.mkdir(parents=True, exist_ok=True)
    save_rgb(sample_dir / "source.png", crop_array(source, crop_bbox))
    save_rgb(sample_dir / "current.png", crop_array(current, crop_bbox))
    save_rgb(sample_dir / "next.png", crop_array(next_image, crop_bbox))
    save_rgb(sample_dir / "final.png", crop_array(final, crop_bbox))
    save_mask(sample_dir / "full_mask.png", crop_array(full_mask, crop_bbox))
    save_mask(sample_dir / "step_mask.png", crop_array(step_mask, crop_bbox))


def write_preview(output_root, samples, limit):
    rows = []
    for sample in samples[:limit]:
        sample_dir = Path(sample["sample_dir"])
        cells = []
        for key in ["source", "current", "step_mask", "next", "final"]:
            path = sample_dir / f"{key}.png"
            rel = os.path.relpath(path, output_root).replace(os.sep, "/")
            cells.append(
                f'<td><img src="{escape(rel)}" alt="{escape(key)}"><div>{escape(key)}</div></td>'
            )
        rows.append(
            f'<tr><th>{escape(sample["id"])}</th>{"".join(cells)}</tr>'
        )
    html = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Process Patch Dataset</title>
  <style>
    body {{ font-family: sans-serif; margin: 24px; background: #f7f7f4; }}
    table {{ border-collapse: collapse; }}
    th, td {{ border: 1px solid #ddd; background: white; padding: 8px; vertical-align: top; }}
    th {{ min-width: 120px; text-align: left; font-weight: 600; }}
    img {{ width: 180px; height: 180px; object-fit: contain; display: block; background: #eee; }}
    div {{ margin-top: 4px; color: #555; font-size: 12px; }}
  </style>
</head>
<body>
  <h1>Process Patch Dataset</h1>
  <p>Each row is one incremental source-to-blank editing step.</p>
  <table>{''.join(rows)}</table>
</body>
</html>
"""
    path = output_root / "index.html"
    path.write_text(html, encoding="utf-8")
    return path


def main():
    args = parse_args()
    source_dir = Path(args.source_dir).expanduser().resolve()
    blank_dir = Path(args.blank_dir).expanduser().resolve()
    output_root = Path(args.output_root).expanduser().resolve()
    samples_dir = output_root / "samples"

    if output_root.exists():
        if not args.force:
            raise SystemExit(f"output exists, pass --force to replace: {output_root}")
        shutil.rmtree(output_root)
    samples_dir.mkdir(parents=True)

    samples = []
    pages = []
    sample_index = 0
    for name, source_path, blank_path in page_pairs(source_dir, blank_dir, args.names):
        source = load_rgb(source_path)
        blank = load_rgb(blank_path)
        if source.shape != blank.shape:
            raise SystemExit(f"shape mismatch: {source_path} vs {blank_path}")

        full_mask = mask_from_pair(source, blank, args)
        group_mask = morph(full_mask, args.group_close_radius, args.group_dilate_radius)
        components = connected_components(full_mask, group_mask, args)
        current = source.copy()
        page_dir = output_root / "pages" / name
        page_dir.mkdir(parents=True, exist_ok=True)
        save_mask(page_dir / "full_mask.png", full_mask)
        save_mask(page_dir / "group_mask.png", group_mask)

        page_samples = []
        for step_index, component in enumerate(components, start=1):
            step_mask = component["mask"]
            next_image = replace_mask(current, blank, step_mask)
            crop_boxes = crop_boxes_for_component(
                component["bbox"],
                step_mask,
                (source.shape[1], source.shape[0]),
                args,
            )
            for tile_index, crop_bbox in enumerate(crop_boxes, start=1):
                sample_id = f"{sample_index:06d}_{name}_step{step_index:03d}_tile{tile_index:02d}"
                sample_dir = samples_dir / sample_id
                write_sample(sample_dir, source, current, next_image, blank, full_mask, step_mask, crop_bbox)

                row = {
                    "id": sample_id,
                    "page": name,
                    "step": step_index,
                    "tile": tile_index,
                    "sample_dir": str(sample_dir),
                    "source": str(source_path),
                    "blank": str(blank_path),
                    "component_bbox": component["bbox"],
                    "crop_bbox": crop_bbox,
                    "component_area": component["area"],
                    "change_area": component["change_area"],
                    "instruction": "remove the next masked text region and reconstruct the clean manga artwork underneath",
                }
                samples.append(row)
                page_samples.append(row)
                sample_index += 1
            current = next_image

        pages.append(
            {
                "name": name,
                "source": str(source_path),
                "blank": str(blank_path),
                "full_mask_path": str(page_dir / "full_mask.png"),
                "operations": len(components),
                "samples": len(page_samples),
            }
        )

    manifest = {
        "source_dir": str(source_dir),
        "blank_dir": str(blank_dir),
        "output_root": str(output_root),
        "sample_count": len(samples),
        "page_count": len(pages),
        "config": {
            "diff_threshold": args.diff_threshold,
            "close_radius": args.close_radius,
            "dilate_radius": args.dilate_radius,
                "min_component_area": args.min_component_area,
                "max_component_area_ratio": args.max_component_area_ratio,
                "group_close_radius": args.group_close_radius,
                "group_dilate_radius": args.group_dilate_radius,
                "patch_size": args.patch_size,
                "patch_pad": args.patch_pad,
                "tile_stride": args.tile_stride,
                "min_tile_mask_area": args.min_tile_mask_area,
            },
        "pages": pages,
        "samples": samples,
    }
    manifest_path = output_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    preview_path = write_preview(output_root, samples, args.preview_limit)
    print(json.dumps({"manifest": str(manifest_path), "preview": str(preview_path), "samples": len(samples)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
