import argparse
import json
import os
import shutil
from html import escape
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", default="resources/sources")
    parser.add_argument("--blank-dir", default="resources/blanks")
    parser.add_argument("--output-root", default="resources/datasets/outside_text_mask_poc")
    parser.add_argument("--names", nargs="*")
    parser.add_argument("--diff-threshold", type=int, default=28)
    parser.add_argument("--text-close-radius", type=int, default=1)
    parser.add_argument("--text-dilate-radius", type=int, default=4)
    parser.add_argument("--dialogue-white-threshold", type=int, default=242)
    parser.add_argument("--dialogue-dark-threshold", type=int, default=90)
    parser.add_argument("--min-dialogue-area", type=int, default=1800)
    parser.add_argument("--max-dialogue-area-ratio", type=float, default=0.16)
    parser.add_argument("--min-border-ratio", type=float, default=0.035)
    parser.add_argument("--min-dialogue-text-overlap", type=int, default=80)
    parser.add_argument("--min-dialogue-text-overlap-ratio", type=float, default=0.08)
    parser.add_argument("--dialogue-ring-radius", type=int, default=8)
    parser.add_argument("--dialogue-dilate-radius", type=int, default=8)
    parser.add_argument("--min-outside-area", type=int, default=120)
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


def all_text_mask(source, blank, args):
    diff = np.abs(source.astype(np.int16) - blank.astype(np.int16)).max(axis=2)
    source_min = source.min(axis=2)
    source_max = source.max(axis=2)
    blank_min = blank.min(axis=2)
    blank_max = blank.max(axis=2)
    source_sat = source_max - source_min
    blank_sat = blank_max - blank_min

    dark_text = (source_min < 105) & (blank_min > 120)
    light_text = (source_min > 185) & ((blank_min < 170) | (blank_sat > 35))
    colored_text = (source_sat > 55) & (diff > args.diff_threshold * 1.5) & (
        (source[:, :, 0] > source[:, :, 1] + 25)
        | (source[:, :, 2] > source[:, :, 1] + 25)
    )
    seed = (diff >= args.diff_threshold) & (dark_text | light_text | colored_text)
    return morph(seed, args.text_close_radius, args.text_dilate_radius)


def dialogue_mask(blank, text, args):
    white = np.min(blank, axis=2) >= args.dialogue_white_threshold
    labels_count, labels, stats, _ = cv2.connectedComponentsWithStats(
        np.where(white, 255, 0).astype(np.uint8),
        8,
    )
    dark = np.min(blank, axis=2) <= args.dialogue_dark_threshold
    page_area = blank.shape[0] * blank.shape[1]
    mask = np.zeros(white.shape, dtype=bool)
    boxes = []

    for label in range(1, labels_count):
        x, y, width, height, area = stats[label]
        if area < args.min_dialogue_area:
            continue
        if area > page_area * args.max_dialogue_area_ratio:
            continue
        if width < 32 or height < 24:
            continue

        component = labels == label
        ring = morph(component, 0, args.dialogue_ring_radius) & ~component
        ring_area = int(np.count_nonzero(ring))
        if ring_area == 0:
            continue
        border_ratio = float(np.count_nonzero(ring & dark)) / ring_area
        if border_ratio < args.min_border_ratio:
            continue
        text_overlap = int(np.count_nonzero(component & text))
        if text_overlap < args.min_dialogue_text_overlap:
            continue
        if text_overlap / float(area) < args.min_dialogue_text_overlap_ratio:
            continue

        mask |= component
        boxes.append(
            {
                "bbox": [int(x), int(y), int(x + width), int(y + height)],
                "area": int(area),
                "border_ratio": border_ratio,
                "text_overlap": text_overlap,
            }
        )

    return morph(mask, 1, args.dialogue_dilate_radius), boxes


def remove_small_components(mask, min_area):
    labels_count, labels, stats, _ = cv2.connectedComponentsWithStats(
        np.where(mask, 255, 0).astype(np.uint8),
        8,
    )
    cleaned = np.zeros(mask.shape, dtype=bool)
    for label in range(1, labels_count):
        if stats[label, cv2.CC_STAT_AREA] >= min_area:
            cleaned |= labels == label
    return cleaned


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


def overlay(image, mask, color):
    base = image.astype(np.float32)
    tint = np.array(color, dtype=np.float32)
    out = base.copy()
    out[mask] = base[mask] * 0.55 + tint * 0.45
    return out.astype(np.uint8)


def missing_preview(image, mask):
    out = image.copy()
    yy, xx = np.indices(mask.shape)
    pattern = ((xx // 18 + yy // 18) % 2).astype(bool)
    light = np.array([178, 178, 178], dtype=np.uint8)
    dark = np.array([92, 92, 92], dtype=np.uint8)
    out[mask & pattern] = light
    out[mask & ~pattern] = dark
    return out


def write_preview(output_root, pages):
    rows = []
    for page in pages:
        cells = []
        for label, path_key in [
            ("source", "source_preview"),
            ("remove_text_missing", "outside_text_missing"),
        ]:
            path = Path(page[path_key])
            rel = os.path.relpath(path, output_root).replace(os.sep, "/")
            cells.append(
                f'<td><a href="{escape(rel)}" target="_blank"><img src="{escape(rel)}" alt="{escape(label)}"></a><div>{escape(label)}</div></td>'
            )
        rows.append(f'<tr><th>{escape(page["name"])}</th>{"".join(cells)}</tr>')

    html = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Outside Text Mask POC</title>
  <style>
    body {{ font-family: sans-serif; margin: 24px; background: #f7f7f4; }}
    table {{ border-collapse: collapse; }}
    th, td {{ border: 1px solid #ddd; background: white; padding: 8px; vertical-align: top; }}
    th {{ min-width: 110px; text-align: left; font-weight: 600; }}
    img {{ width: 220px; height: 320px; object-fit: contain; display: block; background: #eee; }}
    div {{ margin-top: 4px; color: #555; font-size: 12px; }}
  </style>
</head>
<body>
  <h1>Outside Text Mask POC</h1>
  <p>Review what would be removed by the current candidate mask. Missing regions are rendered as checkerboard, not white. Intermediate masks are saved under each page folder.</p>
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

    if output_root.exists():
        if not args.force:
            raise SystemExit(f"output exists, pass --force to replace: {output_root}")
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True)

    pages = []
    for name, source_path, blank_path in page_pairs(source_dir, blank_dir, args.names):
        source = load_rgb(source_path)
        blank = load_rgb(blank_path)
        if source.shape != blank.shape:
            raise SystemExit(f"shape mismatch: {source_path} vs {blank_path}")

        text = all_text_mask(source, blank, args)
        dialogue, dialogue_boxes = dialogue_mask(blank, text, args)
        outside = remove_small_components(text & ~dialogue, args.min_outside_area)

        page_dir = output_root / "pages" / name
        page_dir.mkdir(parents=True)
        save_rgb(page_dir / "source.png", source)
        save_rgb(page_dir / "blank.png", blank)
        save_mask(page_dir / "all_text_mask.png", text)
        save_mask(page_dir / "dialogue_mask.png", dialogue)
        save_mask(page_dir / "outside_text_mask.png", outside)
        save_rgb(page_dir / "all_text_overlay.png", overlay(source, text, (255, 48, 48)))
        save_rgb(page_dir / "dialogue_overlay.png", overlay(blank, dialogue, (48, 120, 255)))
        save_rgb(page_dir / "outside_text_overlay.png", overlay(source, outside, (255, 180, 0)))
        save_rgb(page_dir / "all_text_missing.png", missing_preview(source, text))
        save_rgb(page_dir / "outside_text_missing.png", missing_preview(source, outside))

        pages.append(
            {
                "name": name,
                "source": str(source_path),
                "blank": str(blank_path),
                "source_preview": str(page_dir / "source.png"),
                "blank_preview": str(page_dir / "blank.png"),
                "all_text_mask": str(page_dir / "all_text_mask.png"),
                "dialogue_mask": str(page_dir / "dialogue_mask.png"),
                "outside_text_mask": str(page_dir / "outside_text_mask.png"),
                "all_text_overlay": str(page_dir / "all_text_overlay.png"),
                "dialogue_overlay": str(page_dir / "dialogue_overlay.png"),
                "outside_text_overlay": str(page_dir / "outside_text_overlay.png"),
                "all_text_missing": str(page_dir / "all_text_missing.png"),
                "outside_text_missing": str(page_dir / "outside_text_missing.png"),
                "all_text_pixels": int(np.count_nonzero(text)),
                "dialogue_pixels": int(np.count_nonzero(dialogue)),
                "outside_text_pixels": int(np.count_nonzero(outside)),
                "dialogue_boxes": dialogue_boxes,
            }
        )

    manifest = {
        "source_dir": str(source_dir),
        "blank_dir": str(blank_dir),
        "output_root": str(output_root),
        "page_count": len(pages),
        "config": vars(args),
        "pages": pages,
    }
    manifest_path = output_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    preview_path = write_preview(output_root, pages)
    print(json.dumps({"manifest": str(manifest_path), "preview": str(preview_path), "pages": len(pages)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
