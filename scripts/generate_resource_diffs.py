import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources-dir", default="resources/sources")
    parser.add_argument("--blanks-dir", default="resources/blanks")
    parser.add_argument("--output-dir", default="resources/diffs")
    parser.add_argument("--threshold", type=int, default=12)
    parser.add_argument("--amplify", type=float, default=1.0)
    parser.add_argument("--contact-sheet")
    return parser.parse_args()


def load_rgb(path):
    return np.array(Image.open(path).convert("RGB"))


def image_pairs(sources_dir, blanks_dir):
    for source_path in sorted(sources_dir.iterdir()):
        if source_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        blank_path = blanks_dir / source_path.name
        if blank_path.exists():
            yield source_path, blank_path


def diff_metrics(diff, threshold):
    changed = np.any(diff > threshold, axis=2)
    return {
        "mae": float(diff.mean()),
        "rms": float(np.sqrt(np.mean(diff.astype(np.float32) ** 2))),
        "changed_gt_threshold_pct": float(changed.mean() * 100),
    }


def save_contact_sheet(rows, output_path):
    thumbs = []
    labels = []
    for row in rows:
        image = Image.open(row["diff_path"]).convert("RGB")
        image.thumbnail((360, 520), Image.Resampling.LANCZOS)
        thumbs.append(image.copy())
        labels.append(
            f'{row["name"]}  changed>{row["threshold"]}: '
            f'{row["metrics"]["changed_gt_threshold_pct"]:.2f}%'
        )

    if not thumbs:
        return

    label_height = 28
    columns = min(3, len(thumbs))
    rows_count = (len(thumbs) + columns - 1) // columns
    cell_width = max(image.width for image in thumbs)
    cell_height = max(image.height for image in thumbs) + label_height
    sheet = Image.new("RGB", (cell_width * columns, cell_height * rows_count), "white")
    draw = ImageDraw.Draw(sheet)

    for index, image in enumerate(thumbs):
        column = index % columns
        row = index // columns
        x = column * cell_width
        y = row * cell_height
        sheet.paste(image, (x, y + label_height))
        draw.text((x + 6, y + 6), labels[index], fill=(0, 0, 0))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path)


def main():
    args = parse_args()
    sources_dir = Path(args.sources_dir).expanduser().resolve()
    blanks_dir = Path(args.blanks_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for source_path, blank_path in image_pairs(sources_dir, blanks_dir):
        source = load_rgb(source_path)
        blank = load_rgb(blank_path)
        if source.shape != blank.shape:
            raise SystemExit(f"size mismatch: {source_path.name}: {source.shape[:2]} vs {blank.shape[:2]}")

        diff = np.abs(source.astype(np.int16) - blank.astype(np.int16)).astype(np.float32)
        metrics = diff_metrics(diff, args.threshold)
        if args.amplify != 1.0:
            diff = np.clip(diff * args.amplify, 0, 255)
        diff_image = diff.astype(np.uint8)
        diff_path = output_dir / f"{source_path.stem}.png"
        Image.fromarray(diff_image).save(diff_path)
        row = {
            "name": source_path.name,
            "diff_path": str(diff_path),
            "threshold": args.threshold,
            "metrics": metrics,
        }
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False))

    if args.contact_sheet:
        save_contact_sheet(rows, Path(args.contact_sheet).expanduser().resolve())

    if not rows:
        raise SystemExit("no matching source/blank pairs found")


if __name__ == "__main__":
    main()
