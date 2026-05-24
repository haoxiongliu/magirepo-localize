import argparse
import json
import os
import shutil
from html import escape
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageChops


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mask-poc-root", default="resources/datasets/outside_text_mask_poc")
    parser.add_argument("--output-root", default="resources/datasets/source_guided_route_poc")
    parser.add_argument("--names", nargs="*")
    parser.add_argument("--mask-close-radius", type=int, default=1)
    parser.add_argument("--mask-dilate-radius", type=int, default=2)
    parser.add_argument("--color-inpaint-radius", type=int, default=5)
    parser.add_argument("--lineart-inpaint-radius", type=int, default=9)
    parser.add_argument("--lineart-threshold", type=int, default=32)
    parser.add_argument("--crop-pad", type=int, default=80)
    parser.add_argument("--group-close-radius", type=int, default=36)
    parser.add_argument("--group-dilate-radius", type=int, default=18)
    parser.add_argument("--max-crops", type=int, default=5)
    parser.add_argument("--min-crop-mask-area", type=int, default=900)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def load_rgb(path):
    return np.array(Image.open(path).convert("RGB"))


def load_mask(path):
    return np.array(Image.open(path).convert("L")) > 127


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


def checkerboard(height, width, tile=18):
    y, x = np.indices((height, width))
    cells = ((x // tile) + (y // tile)) % 2
    light = np.array([245, 245, 241], dtype=np.uint8)
    dark = np.array([188, 190, 192], dtype=np.uint8)
    return np.where(cells[..., None] == 0, light, dark)


def missing_preview(image, mask):
    out = image.copy()
    out[mask] = checkerboard(*mask.shape)[mask]
    return out


def mask_overlay(image, mask):
    out = image.astype(np.float32).copy()
    tint = np.array([255, 176, 38], dtype=np.float32)
    out[mask] = out[mask] * 0.45 + tint * 0.55
    return out.astype(np.uint8)


def edge_map(image):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    gray = cv2.bilateralFilter(gray, 5, 38, 38)
    edges = cv2.Canny(gray, 45, 128)
    edges = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2)))
    return edges > 0


def lineart_image(edges):
    return np.where(edges[..., None], 0, 255).astype(np.uint8).repeat(3, axis=2)


def restore_lineart(source, mask, radius, threshold):
    edges = edge_map(source)
    known = np.where(edges, 255, 0).astype(np.uint8)
    known[mask] = 0
    mask_arr = np.where(mask, 255, 0).astype(np.uint8)
    restored = cv2.inpaint(known, mask_arr, radius, cv2.INPAINT_TELEA)
    restored_edges = restored > threshold
    restored_edges &= morph(edges | mask, 1, 0)
    return edges, restored_edges


def color_inpaint(source, mask, radius):
    bgr = cv2.cvtColor(source, cv2.COLOR_RGB2BGR)
    mask_arr = np.where(mask, 255, 0).astype(np.uint8)
    result = cv2.inpaint(bgr, mask_arr, radius, cv2.INPAINT_TELEA)
    return cv2.cvtColor(result, cv2.COLOR_BGR2RGB)


def inject_lineart(color, mask, restored_edges):
    out = color.copy()
    target = mask & restored_edges
    out[target] = (out[target].astype(np.float32) * 0.22).astype(np.uint8)
    return out


def diff_image(a, b):
    diff = ImageChops.difference(Image.fromarray(a, "RGB"), Image.fromarray(b, "RGB"))
    arr = np.array(diff)
    return np.clip(arr.astype(np.int16) * 4, 0, 255).astype(np.uint8)


def metrics(result, blank, mask):
    diff = np.abs(result.astype(np.int16) - blank.astype(np.int16)).max(axis=2)
    if np.count_nonzero(mask):
        mask_mae = float(diff[mask].mean())
    else:
        mask_mae = 0.0
    return {
        "mae_page": float(diff.mean()),
        "mae_mask": mask_mae,
        "mask_coverage_pct": float(mask.mean() * 100),
    }


def mask_bbox(mask, pad):
    ys, xs = np.where(mask)
    height, width = mask.shape
    if len(xs) == 0:
        return [0, 0, width, height]
    return [
        max(int(xs.min()) - pad, 0),
        max(int(ys.min()) - pad, 0),
        min(int(xs.max()) + pad + 1, width),
        min(int(ys.max()) + pad + 1, height),
    ]


def focus_bboxes(mask, args):
    grouped = morph(mask, args.group_close_radius, args.group_dilate_radius)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        np.where(grouped, 255, 0).astype(np.uint8),
        8,
    )
    boxes = []
    for label in range(1, count):
        component = labels == label
        area = int(np.count_nonzero(mask & component))
        if area < args.min_crop_mask_area:
            continue
        x, y, width, height, _ = stats[label]
        boxes.append(
            {
                "area": area,
                "bbox": [
                    max(int(x) - args.crop_pad, 0),
                    max(int(y) - args.crop_pad, 0),
                    min(int(x + width) + args.crop_pad, mask.shape[1]),
                    min(int(y + height) + args.crop_pad, mask.shape[0]),
                ],
            }
        )
    boxes.sort(key=lambda item: item["area"], reverse=True)
    if not boxes:
        return [{"label": "overview", "bbox": mask_bbox(mask, args.crop_pad)}]
    return [
        {
            "label": f"focus_{index + 1}",
            "bbox": item["bbox"],
            "area": item["area"],
        }
        for index, item in enumerate(boxes[:args.max_crops])
    ]


def crop_image(image, bbox):
    x1, y1, x2, y2 = bbox
    return image[y1:y2, x1:x2]


def page_dirs(root, names):
    allowed = set(names) if names else None
    pages_root = root / "pages"
    for page_dir in sorted(pages_root.iterdir()):
        if not page_dir.is_dir():
            continue
        if allowed and page_dir.name not in allowed:
            continue
        source = page_dir / "source.png"
        blank = page_dir / "blank.png"
        mask = page_dir / "outside_text_mask.png"
        if source.exists() and blank.exists() and mask.exists():
            yield page_dir.name, source, blank, mask


def write_preview(output_root, crops):
    columns = [
        ("source", "source_crop"),
        ("remove_mask", "mask_overlay_crop"),
        ("missing", "missing_crop"),
        ("lineart_missing", "lineart_missing_crop"),
        ("lineart_restored", "lineart_restored_crop"),
        ("color_inpaint", "color_inpaint_crop"),
        ("lineart_colorized", "lineart_colorized_crop"),
        ("blank_ref", "blank_crop"),
    ]
    html_rows = []
    for row in crops:
        cells = []
        for label, key in columns:
            path = Path(row[key])
            rel = os.path.relpath(path, output_root).replace(os.sep, "/")
            cells.append(
                f'<td><a href="{escape(rel)}" target="_blank"><img src="{escape(rel)}" alt="{escape(label)}"></a><div>{escape(label)}</div></td>'
            )
        html_rows.append(f'<tr><th>{escape(row["name"])}</th>{"".join(cells)}</tr>')
    html = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Source-guided Text Removal Route POC</title>
  <style>
    body {{ font-family: sans-serif; margin: 24px; background: #f7f7f4; color: #222; }}
    table {{ border-collapse: collapse; }}
    th, td {{ border: 1px solid #ddd; background: white; padding: 8px; vertical-align: top; }}
    th {{ min-width: 110px; text-align: left; font-weight: 600; }}
    img {{ width: 220px; height: 300px; object-fit: contain; display: block; background: #eee; }}
    div {{ margin-top: 4px; color: #555; font-size: 12px; }}
    p {{ max-width: 980px; }}
  </style>
</head>
<body>
  <h1>Source-guided Text Removal Route POC</h1>
  <p>This isolates the route after precise text masking: remove text region, restore lineart from surrounding source context, then colorize by inpainting and reinjecting restored lineart. blank_ref is shown only as diagnosis.</p>
  <table>{''.join(html_rows)}</table>
</body>
</html>
"""
    path = output_root / "index.html"
    path.write_text(html, encoding="utf-8")
    return path


def main():
    args = parse_args()
    mask_poc_root = Path(args.mask_poc_root).expanduser().resolve()
    output_root = Path(args.output_root).expanduser().resolve()
    if output_root.exists():
        if not args.force:
            raise SystemExit(f"output exists, pass --force to replace: {output_root}")
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True)

    pages = []
    crops = []
    for name, source_path, blank_path, mask_path in page_dirs(mask_poc_root, args.names):
        source = load_rgb(source_path)
        blank = load_rgb(blank_path)
        mask = morph(load_mask(mask_path), args.mask_close_radius, args.mask_dilate_radius)
        source_edges, restored_edges = restore_lineart(
            source,
            mask,
            args.lineart_inpaint_radius,
            args.lineart_threshold,
        )
        color = color_inpaint(source, mask, args.color_inpaint_radius)
        colorized = inject_lineart(color, mask, restored_edges)
        lineart_missing = missing_preview(lineart_image(source_edges), mask)
        lineart_restored = lineart_image(restored_edges)
        bboxes = focus_bboxes(mask, args)

        page_dir = output_root / "pages" / name
        page_dir.mkdir(parents=True)
        outputs = {
            "source": source,
            "blank": blank,
            "mask_overlay": mask_overlay(source, mask),
            "missing": missing_preview(source, mask),
            "lineart_missing": lineart_missing,
            "lineart_restored": lineart_restored,
            "color_inpaint": color,
            "lineart_colorized": colorized,
            "diff_colorized_vs_blank": diff_image(colorized, blank),
        }
        page_row = {
            "name": name,
            "mask": str(page_dir / "remove_text_mask.png"),
            "color_inpaint_metrics_vs_blank": metrics(color, blank, mask),
            "lineart_colorized_metrics_vs_blank": metrics(colorized, blank, mask),
        }
        save_mask(page_dir / "remove_text_mask.png", mask)
        for key, image in outputs.items():
            full_path = page_dir / f"{key}.png"
            save_rgb(full_path, image)
            page_row[key] = str(full_path)
        for focus in bboxes:
            crop_row = {
                "name": f'{name} {focus["label"]}',
                "page": name,
                **focus,
            }
            for key, image in outputs.items():
                crop_path = page_dir / f'{key}_{focus["label"]}.png'
                save_rgb(crop_path, crop_image(image, focus["bbox"]))
                crop_row[f"{key}_crop"] = str(crop_path)
            crops.append(crop_row)
        pages.append(page_row)

    manifest = {
        "mask_poc_root": str(mask_poc_root),
        "output_root": str(output_root),
        "page_count": len(pages),
        "config": vars(args),
        "pages": pages,
        "crops": crops,
    }
    manifest_path = output_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    preview_path = write_preview(output_root, crops)
    print(json.dumps({"manifest": str(manifest_path), "preview": str(preview_path), "pages": len(pages), "crops": len(crops)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
