import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+")
    parser.add_argument("--output-root", default="tmp/panel_segments")
    parser.add_argument("--white-threshold", type=int, default=245)
    parser.add_argument("--gutter-white-ratio", type=float, default=0.92)
    parser.add_argument("--vertical-gutter-white-ratio", type=float, default=0.8)
    parser.add_argument("--min-gutter-size", type=int, default=5)
    parser.add_argument("--min-panel-width", type=int, default=80)
    parser.add_argument("--min-panel-height", type=int, default=80)
    parser.add_argument("--panel-pad", type=int, default=20)
    parser.add_argument("--reading-order", choices=["rtl", "ltr"], default="rtl")
    return parser.parse_args()


def load_rgb(path):
    return np.array(Image.open(path).convert("RGB"))


def content_bbox(image, white_threshold):
    mask = np.any(image < white_threshold, axis=2)
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return [0, 0, image.shape[1], image.shape[0]]
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def true_runs(mask, min_size):
    runs = []
    start = None
    for index, value in enumerate(mask):
        if value and start is None:
            start = index
        elif not value and start is not None:
            if index - start >= min_size:
                runs.append([start, index])
            start = None
    if start is not None and len(mask) - start >= min_size:
        runs.append([start, len(mask)])
    return runs


def split_intervals(length, gutters):
    intervals = []
    start = 0
    for gutter_start, gutter_end in gutters:
        if gutter_start > start:
            intervals.append([start, gutter_start])
        start = gutter_end
    if start < length:
        intervals.append([start, length])
    return intervals


def trim_interval(non_white_ratio, start, end, min_ratio=0.01):
    usable = np.where(non_white_ratio[start:end] >= min_ratio)[0]
    if len(usable) == 0:
        return None
    return [start + int(usable.min()), start + int(usable.max()) + 1]


def merge_small_intervals(intervals, min_size):
    intervals = [item[:] for item in sorted(intervals)]
    while len(intervals) > 1:
        small_index = next(
            (index for index, (start, end) in enumerate(intervals) if end - start < min_size),
            None,
        )
        if small_index is None:
            break

        start, end = intervals[small_index]
        if small_index == 0:
            neighbor_index = 1
        elif small_index == len(intervals) - 1:
            neighbor_index = small_index - 1
        else:
            previous_gap = start - intervals[small_index - 1][1]
            next_gap = intervals[small_index + 1][0] - end
            neighbor_index = small_index - 1 if previous_gap <= next_gap else small_index + 1

        neighbor = intervals[neighbor_index]
        merged = [min(start, neighbor[0]), max(end, neighbor[1])]
        for index in sorted([small_index, neighbor_index], reverse=True):
            intervals.pop(index)
        intervals.append(merged)
        intervals.sort()

    return intervals


def find_axis_intervals(region, axis, args):
    white = np.all(region >= args.white_threshold, axis=2)
    white_ratio = white.mean(axis=1 if axis == "y" else 0)
    threshold = args.gutter_white_ratio if axis == "y" else args.vertical_gutter_white_ratio
    gutters = true_runs(white_ratio >= threshold, args.min_gutter_size)
    return split_intervals(len(white_ratio), gutters)


def split_panels(image, args):
    x0, y0, x1, y1 = content_bbox(image, args.white_threshold)
    page = image[y0:y1, x0:x1]
    page_non_white = np.any(page < args.white_threshold, axis=2)

    row_non_white_ratio = page_non_white.mean(axis=1)
    row_intervals = []
    for start, end in find_axis_intervals(page, "y", args):
        trimmed = trim_interval(row_non_white_ratio, start, end)
        if trimmed:
            row_intervals.append(trimmed)
    row_intervals = [
        item
        for item in merge_small_intervals(row_intervals, args.min_panel_height)
        if item[1] - item[0] >= args.min_panel_height
    ]

    panels = []
    for row_index, (row_start, row_end) in enumerate(row_intervals):
        row = page[row_start:row_end]
        row_non_white = page_non_white[row_start:row_end]
        col_non_white_ratio = row_non_white.mean(axis=0)
        col_intervals = []
        for start, end in find_axis_intervals(row, "x", args):
            trimmed = trim_interval(col_non_white_ratio, start, end)
            if trimmed:
                col_intervals.append(trimmed)
        col_intervals = [
            item
            for item in merge_small_intervals(col_intervals, args.min_panel_width)
            if item[1] - item[0] >= args.min_panel_width
        ]

        ordered_cols = sorted(col_intervals, key=lambda item: item[0], reverse=args.reading_order == "rtl")
        for read_col_index, (col_start, col_end) in enumerate(ordered_cols):
            panels.append(
                {
                    "physical_row": row_index,
                    "physical_col": col_intervals.index([col_start, col_end]),
                    "read_col": read_col_index,
                    "bbox": [x0 + col_start, y0 + row_start, x0 + col_end, y0 + row_end],
                }
            )

    return panels


def save_outputs(image_path, image, panels, output_root, args):
    output_dir = output_root / image_path.stem
    crops_dir = output_dir / "panels"
    crops_dir.mkdir(parents=True, exist_ok=True)

    preview = Image.fromarray(image).convert("RGB")
    draw = ImageDraw.Draw(preview)

    rows = []
    for index, panel in enumerate(panels, start=1):
        detected_bbox = panel["bbox"]
        x1, y1, x2, y2 = detected_bbox
        x1 = max(x1 - args.panel_pad, 0)
        y1 = max(y1 - args.panel_pad, 0)
        x2 = min(x2 + args.panel_pad, image.shape[1])
        y2 = min(y2 + args.panel_pad, image.shape[0])
        crop_path = crops_dir / f"panel_{index:02d}.png"
        Image.fromarray(image[y1:y2, x1:x2]).save(crop_path)
        draw.rectangle([x1, y1, x2 - 1, y2 - 1], outline=(255, 48, 48), width=4)
        draw.rectangle([x1, y1, x1 + 30, y1 + 24], fill=(255, 48, 48))
        draw.text((x1 + 7, y1 + 4), str(index), fill=(255, 255, 255))
        rows.append(
            {
                "index": index,
                **panel,
                "detected_bbox": detected_bbox,
                "bbox": [x1, y1, x2, y2],
                "crop_path": str(crop_path),
            }
        )

    preview_path = output_dir / "preview.png"
    manifest_path = output_dir / "manifest.json"
    preview.save(preview_path)
    manifest = {
        "source": str(image_path),
        "width": int(image.shape[1]),
        "height": int(image.shape[0]),
        "reading_order": args.reading_order,
        "panels": rows,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "source": str(image_path),
        "output_dir": str(output_dir),
        "preview": str(preview_path),
        "manifest": str(manifest_path),
        "panels": len(rows),
    }


def iter_inputs(paths):
    for raw_path in paths:
        path = Path(raw_path).expanduser().resolve()
        if path.is_dir():
            for child in sorted(path.iterdir()):
                if child.suffix.lower() in IMAGE_EXTENSIONS:
                    yield child
        elif path.suffix.lower() in IMAGE_EXTENSIONS:
            yield path


def main():
    args = parse_args()
    output_root = Path(args.output_root).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    rows = []
    for image_path in iter_inputs(args.inputs):
        image = load_rgb(image_path)
        panels = split_panels(image, args)
        row = save_outputs(image_path, image, panels, output_root, args)
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False))

    if not rows:
        raise SystemExit("no input images found")


if __name__ == "__main__":
    main()
