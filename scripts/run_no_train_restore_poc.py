import argparse
import json
import os
import shutil
from html import escape
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageChops


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mask-poc-root", default="resources/datasets/outside_text_mask_poc")
    parser.add_argument("--output-root", default="resources/datasets/no_train_restore_poc")
    parser.add_argument("--names", nargs="*")
    parser.add_argument("--mask-dilate-radius", type=int, default=2)
    parser.add_argument("--mask-close-radius", type=int, default=1)
    parser.add_argument("--inpaint-radius", type=int, default=5)
    parser.add_argument("--aot-model", default="tmp/models/aot-inpainting/aot_folded.onnx")
    parser.add_argument("--skip-aot", action="store_true")
    parser.add_argument("--aot-pad", type=int, default=96)
    parser.add_argument("--aot-max-side", type=int, default=768)
    parser.add_argument("--aot-group-close-radius", type=int, default=24)
    parser.add_argument("--aot-group-dilate-radius", type=int, default=12)
    parser.add_argument("--aot-min-mask-area", type=int, default=500)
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


def inpaint(image, mask, radius, method):
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    mask_arr = np.where(mask, 255, 0).astype(np.uint8)
    result = cv2.inpaint(bgr, mask_arr, radius, method)
    return cv2.cvtColor(result, cv2.COLOR_BGR2RGB)


def fit_bbox(bbox, width, height, pad):
    x1, y1, x2, y2 = bbox
    return [
        max(int(x1) - pad, 0),
        max(int(y1) - pad, 0),
        min(int(x2) + pad, width),
        min(int(y2) + pad, height),
    ]


def pad_to_multiple(image, mask, multiple):
    height, width = mask.shape
    pad_h = (multiple - height % multiple) % multiple
    pad_w = (multiple - width % multiple) % multiple
    if pad_h == 0 and pad_w == 0:
        return image, mask
    image = np.pad(image, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
    mask = np.pad(mask, ((0, pad_h), (0, pad_w)), mode="constant")
    return image, mask


def run_aot_crop(session, image, mask):
    height, width = mask.shape
    padded_image, padded_mask = pad_to_multiple(image, mask, 8)
    arr = padded_image.astype(np.float32) / 255.0
    mask_arr = padded_mask.astype(np.float32)
    raw = session.run(
        None,
        {
            "image": arr.transpose(2, 0, 1)[None],
            "mask": mask_arr[None, None],
        },
    )[0][0].transpose(1, 2, 0)
    if raw.min() < -0.1:
        raw = ((raw + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
    else:
        raw = (raw * 255).clip(0, 255).astype(np.uint8)
    return raw[:height, :width]


def resize_for_aot(image, mask, max_side):
    height, width = mask.shape
    side = max(height, width)
    if side <= max_side:
        return image, mask, (width, height)
    scale = max_side / side
    new_width = max(32, int(round(width * scale)))
    new_height = max(32, int(round(height * scale)))
    resized_image = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)
    resized_mask = cv2.resize(
        np.where(mask, 255, 0).astype(np.uint8),
        (new_width, new_height),
        interpolation=cv2.INTER_NEAREST,
    ) > 127
    return resized_image, resized_mask, (width, height)


def grouped_components(mask, args):
    grouped = morph(mask, args.aot_group_close_radius, args.aot_group_dilate_radius)
    labels_count, labels, stats, _ = cv2.connectedComponentsWithStats(
        np.where(grouped, 255, 0).astype(np.uint8),
        8,
    )
    rows = []
    for label in range(1, labels_count):
        component = labels == label
        masked = mask & component
        area = int(np.count_nonzero(masked))
        if area < args.aot_min_mask_area:
            continue
        x, y, width, height, _ = stats[label]
        rows.append(
            {
                "bbox": [int(x), int(y), int(x + width), int(y + height)],
                "mask": masked,
                "area": area,
            }
        )
    rows.sort(key=lambda item: item["area"], reverse=True)
    return rows


def aot_inpaint(image, mask, session, args):
    result = image.copy()
    height, width = mask.shape
    component_count = 0
    for component in grouped_components(mask, args):
        x1, y1, x2, y2 = fit_bbox(component["bbox"], width, height, args.aot_pad)
        crop_image = result[y1:y2, x1:x2]
        crop_mask = component["mask"][y1:y2, x1:x2]
        if not np.count_nonzero(crop_mask):
            continue
        run_image, run_mask, original_size = resize_for_aot(crop_image, crop_mask, args.aot_max_side)
        raw = run_aot_crop(session, run_image, run_mask)
        if raw.shape[:2] != crop_mask.shape:
            raw = cv2.resize(raw, original_size, interpolation=cv2.INTER_CUBIC)
        target = result[y1:y2, x1:x2]
        target[crop_mask] = raw[crop_mask]
        result[y1:y2, x1:x2] = target
        component_count += 1
    return result, component_count


def lineart_preview(image):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(gray, 45, 120)
    edges = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2)))
    return np.where(edges[..., None] > 0, 0, 255).astype(np.uint8).repeat(3, axis=2)


def overlay(image, mask, color):
    base = image.astype(np.float32)
    tint = np.array(color, dtype=np.float32)
    out = base.copy()
    out[mask] = base[mask] * 0.55 + tint * 0.45
    return out.astype(np.uint8)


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


def write_preview(output_root, rows):
    html_rows = []
    columns = [
        ("source", "source"),
        ("remove_mask", "mask_overlay"),
        ("aot", "aot"),
        ("telea", "telea"),
        ("ns", "ns"),
        ("aot_lineart", "aot_lineart"),
        ("blank_ref", "blank"),
    ]
    for row in rows:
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
  <title>No-train Restore POC</title>
  <style>
    body {{ font-family: sans-serif; margin: 24px; background: #f7f7f4; }}
    table {{ border-collapse: collapse; }}
    th, td {{ border: 1px solid #ddd; background: white; padding: 8px; vertical-align: top; }}
    th {{ min-width: 110px; text-align: left; font-weight: 600; }}
    img {{ width: 210px; height: 300px; object-fit: contain; display: block; background: #eee; }}
    div {{ margin-top: 4px; color: #555; font-size: 12px; }}
  </style>
</head>
<body>
  <h1>No-train Restore POC</h1>
  <p>Results are generated from source + remove_text_candidate mask only. blank_ref is shown for diagnosis.</p>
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
    aot_model = Path(args.aot_model).expanduser().resolve()
    if output_root.exists():
        if not args.force:
            raise SystemExit(f"output exists, pass --force to replace: {output_root}")
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True)
    aot_session = None
    if not args.skip_aot and aot_model.exists():
        aot_session = ort.InferenceSession(str(aot_model), providers=["CPUExecutionProvider"])

    rows = []
    for name, source_path, blank_path, mask_path in page_dirs(mask_poc_root, args.names):
        source = load_rgb(source_path)
        blank = load_rgb(blank_path)
        mask = load_mask(mask_path)
        edit_mask = morph(mask, args.mask_close_radius, args.mask_dilate_radius)

        telea = inpaint(source, edit_mask, args.inpaint_radius, cv2.INPAINT_TELEA)
        ns = inpaint(source, edit_mask, args.inpaint_radius, cv2.INPAINT_NS)
        if aot_session:
            aot, aot_components = aot_inpaint(source, edit_mask, aot_session, args)
        else:
            aot = telea.copy()
            aot_components = 0
        telea_lineart = lineart_preview(telea)
        ns_lineart = lineart_preview(ns)
        aot_lineart = lineart_preview(aot)

        page_dir = output_root / "pages" / name
        page_dir.mkdir(parents=True)
        save_rgb(page_dir / "source.png", source)
        save_rgb(page_dir / "blank.png", blank)
        save_mask(page_dir / "remove_text_mask.png", edit_mask)
        save_rgb(page_dir / "mask_overlay.png", overlay(source, edit_mask, (255, 180, 0)))
        save_rgb(page_dir / "telea.png", telea)
        save_rgb(page_dir / "ns.png", ns)
        save_rgb(page_dir / "aot.png", aot)
        save_rgb(page_dir / "telea_lineart.png", telea_lineart)
        save_rgb(page_dir / "ns_lineart.png", ns_lineart)
        save_rgb(page_dir / "aot_lineart.png", aot_lineart)
        save_rgb(page_dir / "telea_diff_vs_blank.png", diff_image(telea, blank))
        save_rgb(page_dir / "ns_diff_vs_blank.png", diff_image(ns, blank))
        save_rgb(page_dir / "aot_diff_vs_blank.png", diff_image(aot, blank))

        row = {
            "name": name,
            "source": str(page_dir / "source.png"),
            "blank": str(page_dir / "blank.png"),
            "mask": str(page_dir / "remove_text_mask.png"),
            "mask_overlay": str(page_dir / "mask_overlay.png"),
            "telea": str(page_dir / "telea.png"),
            "ns": str(page_dir / "ns.png"),
            "aot": str(page_dir / "aot.png"),
            "telea_lineart": str(page_dir / "telea_lineart.png"),
            "ns_lineart": str(page_dir / "ns_lineart.png"),
            "aot_lineart": str(page_dir / "aot_lineart.png"),
            "telea_diff_vs_blank": str(page_dir / "telea_diff_vs_blank.png"),
            "ns_diff_vs_blank": str(page_dir / "ns_diff_vs_blank.png"),
            "aot_diff_vs_blank": str(page_dir / "aot_diff_vs_blank.png"),
            "telea_metrics_vs_blank": metrics(telea, blank, edit_mask),
            "ns_metrics_vs_blank": metrics(ns, blank, edit_mask),
            "aot_metrics_vs_blank": metrics(aot, blank, edit_mask),
            "aot_components": aot_components,
        }
        rows.append(row)

    manifest = {
        "mask_poc_root": str(mask_poc_root),
        "output_root": str(output_root),
        "aot_model": str(aot_model) if aot_session else None,
        "page_count": len(rows),
        "config": vars(args),
        "pages": rows,
    }
    manifest_path = output_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    preview_path = write_preview(output_root, rows)
    print(json.dumps({"manifest": str(manifest_path), "preview": str(preview_path), "pages": len(rows)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
