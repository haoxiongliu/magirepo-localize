import argparse
import json
import os
import shutil
from html import escape
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mask-poc-root", default="resources/datasets/outside_text_mask_poc")
    parser.add_argument("--output-root", default="resources/datasets/ctd_outside_text_mask_poc")
    parser.add_argument("--model", default="tmp/models/lemon-manga-translator/onnx/comic-text-detector/ctd.onnx")
    parser.add_argument("--names", nargs="*")
    parser.add_argument("--threshold", type=float, default=0.25)
    parser.add_argument("--mask-close-radius", type=int, default=1)
    parser.add_argument("--mask-dilate-radius", type=int, default=1)
    parser.add_argument("--dialogue-dilate-radius", type=int, default=4)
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


def letterbox(image, size=1024):
    height, width = image.shape[:2]
    ratio = min(size / height, size / width)
    new_width = int(round(width * ratio))
    new_height = int(round(height * ratio))
    resized = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
    pad_w = size - new_width
    pad_h = size - new_height
    padded = cv2.copyMakeBorder(resized, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    return padded, pad_w, pad_h


def run_ctd(session, image, threshold):
    padded, pad_w, pad_h = letterbox(image)
    tensor = padded.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    raw_mask = session.run(["mask"], {"image": tensor})[0][0, 0]
    raw_mask = raw_mask[: raw_mask.shape[0] - pad_h, : raw_mask.shape[1] - pad_w]
    raw_mask = cv2.resize(raw_mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)
    return raw_mask, raw_mask > threshold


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


def overlay(image, mask, color=(255, 176, 38)):
    out = image.astype(np.float32).copy()
    tint = np.array(color, dtype=np.float32)
    out[mask] = out[mask] * 0.45 + tint * 0.55
    return out.astype(np.uint8)


def iou(a, b):
    union = np.count_nonzero(a | b)
    if union == 0:
        return 1.0
    return float(np.count_nonzero(a & b) / union)


def page_dirs(root, names):
    allowed = set(names) if names else None
    pages_root = root / "pages"
    for page_dir in sorted(pages_root.iterdir()):
        if not page_dir.is_dir():
            continue
        if allowed and page_dir.name not in allowed:
            continue
        required = [
            page_dir / "source.png",
            page_dir / "blank.png",
            page_dir / "dialogue_mask.png",
            page_dir / "outside_text_mask.png",
            page_dir / "outside_text_missing.png",
        ]
        if all(path.exists() for path in required):
            yield page_dir.name, required


def write_preview(output_root, rows):
    columns = [
        ("source", "source"),
        ("ctd_all_missing", "ctd_all_missing"),
        ("ctd_outside_missing", "ctd_outside_missing"),
        ("diff_outside_missing", "diff_outside_missing"),
        ("blank_ref", "blank"),
    ]
    html_rows = []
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
  <title>CTD Outside Text Mask POC</title>
  <style>
    body {{ font-family: sans-serif; margin: 24px; background: #f7f7f4; color: #222; }}
    table {{ border-collapse: collapse; }}
    th, td {{ border: 1px solid #ddd; background: white; padding: 8px; vertical-align: top; }}
    th {{ min-width: 110px; text-align: left; font-weight: 600; }}
    img {{ width: 210px; height: 300px; object-fit: contain; display: block; background: #eee; }}
    div {{ margin-top: 4px; color: #555; font-size: 12px; }}
  </style>
</head>
<body>
  <h1>CTD Outside Text Mask POC</h1>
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
    model_path = Path(args.model).expanduser().resolve()
    if output_root.exists():
        if not args.force:
            raise SystemExit(f"output exists, pass --force to replace: {output_root}")
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True)
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])

    rows = []
    for name, paths in page_dirs(mask_poc_root, args.names):
        source_path, blank_path, dialogue_path, diff_mask_path, diff_missing_path = paths
        source = load_rgb(source_path)
        blank = load_rgb(blank_path)
        dialogue = morph(load_mask(dialogue_path), 0, args.dialogue_dilate_radius)
        diff_outside = load_mask(diff_mask_path)
        raw, ctd_mask = run_ctd(session, source, args.threshold)
        ctd_mask = morph(ctd_mask, args.mask_close_radius, args.mask_dilate_radius)
        ctd_outside = ctd_mask & ~dialogue

        page_dir = output_root / "pages" / name
        page_dir.mkdir(parents=True)
        save_rgb(page_dir / "source.png", source)
        save_rgb(page_dir / "blank.png", blank)
        Image.fromarray(np.clip(raw * 255, 0, 255).astype(np.uint8), "L").save(page_dir / "ctd_raw.png")
        save_mask(page_dir / "ctd_all_mask.png", ctd_mask)
        save_mask(page_dir / "ctd_outside_mask.png", ctd_outside)
        save_rgb(page_dir / "ctd_all_overlay.png", overlay(source, ctd_mask))
        save_rgb(page_dir / "ctd_outside_overlay.png", overlay(source, ctd_outside))
        save_rgb(page_dir / "ctd_all_missing.png", missing_preview(source, ctd_mask))
        save_rgb(page_dir / "ctd_outside_missing.png", missing_preview(source, ctd_outside))
        save_rgb(page_dir / "diff_outside_missing.png", np.array(Image.open(diff_missing_path).convert("RGB")))

        row = {
            "name": name,
            "source": str(page_dir / "source.png"),
            "blank": str(page_dir / "blank.png"),
            "ctd_all_mask": str(page_dir / "ctd_all_mask.png"),
            "ctd_outside_mask": str(page_dir / "ctd_outside_mask.png"),
            "ctd_all_missing": str(page_dir / "ctd_all_missing.png"),
            "ctd_outside_missing": str(page_dir / "ctd_outside_missing.png"),
            "diff_outside_missing": str(page_dir / "diff_outside_missing.png"),
            "stats": {
                "ctd_all_coverage_pct": float(ctd_mask.mean() * 100),
                "ctd_outside_coverage_pct": float(ctd_outside.mean() * 100),
                "diff_outside_coverage_pct": float(diff_outside.mean() * 100),
                "ctd_diff_outside_iou": iou(ctd_outside, diff_outside),
            },
        }
        rows.append(row)

    manifest = {
        "mask_poc_root": str(mask_poc_root),
        "model": str(model_path),
        "output_root": str(output_root),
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
