import argparse
import asyncio
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+")
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--mit-root", default="/tmp/manga-image-translator")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--bubble-backend", choices=["white", "yolo"], default="white")
    parser.add_argument("--bubble-model")
    parser.add_argument("--bubble-conf", type=float, default=0.2)
    parser.add_argument("--bubble-imgsz", type=int, default=2048)
    parser.add_argument("--detection-size", type=int, default=2048)
    parser.add_argument("--text-threshold", type=float, default=0.5)
    parser.add_argument("--box-threshold", type=float, default=0.7)
    parser.add_argument("--unclip-ratio", type=float, default=2.3)
    parser.add_argument("--white-threshold", type=int, default=245)
    parser.add_argument("--bubble-open-kernel", type=int, default=3)
    parser.add_argument("--min-bubble-area", type=int, default=2500)
    parser.add_argument("--edge-margin", type=int, default=8)
    parser.add_argument("--min-fill-ratio", type=float, default=0.4)
    parser.add_argument("--max-page-area-ratio", type=float, default=0.35)
    parser.add_argument("--min-bubble-overlap", type=float, default=0.15)
    parser.add_argument("--dilation-offset", type=int, default=0)
    parser.add_argument("--kernel-size", type=int, default=1)
    return parser.parse_args()


def ensure_mit_importable(mit_root):
    mit_root = str(Path(mit_root).expanduser().resolve())
    if mit_root not in sys.path:
        sys.path.insert(0, mit_root)


def load_mit():
    from manga_translator.config import Detector, Ocr, OcrConfig
    from manga_translator.detection import dispatch as dispatch_detection
    from manga_translator.mask_refinement.text_mask_utils import complete_mask
    from manga_translator.ocr import dispatch as dispatch_ocr

    return Detector, Ocr, OcrConfig, dispatch_detection, dispatch_ocr, complete_mask


def load_bubble_backend(args):
    if args.bubble_backend != "yolo":
        return None
    if not args.bubble_model:
        raise SystemExit("--bubble-model is required when --bubble-backend=yolo")
    from ultralytics import YOLO

    return YOLO(args.bubble_model)


def to_builtin(value):
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): to_builtin(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_builtin(v) for v in value]
    return value


def build_bubble_components(img, args):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    _, thresh = cv2.threshold(gray, args.white_threshold, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (args.bubble_open_kernel, args.bubble_open_kernel),
    )
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(thresh)
    height, width = gray.shape
    keep = np.zeros(num_labels, dtype=bool)
    bubble_mask = np.zeros_like(gray)
    components = []
    page_area = float(width * height)

    for label in range(1, num_labels):
        x, y, w, h, area = stats[label]
        touches_edge = (
            x <= args.edge_margin
            or y <= args.edge_margin
            or x + w >= width - args.edge_margin
            or y + h >= height - args.edge_margin
        )
        fill_ratio = area / max(w * h, 1)
        area_ratio = area / page_area
        accept = (
            area >= args.min_bubble_area
            and not touches_edge
            and fill_ratio >= args.min_fill_ratio
            and area_ratio <= args.max_page_area_ratio
        )
        components.append(
            {
                "label": label,
                "bbox": [x, y, w, h],
                "area": area,
                "fill_ratio": fill_ratio,
                "page_area_ratio": area_ratio,
                "touches_edge": touches_edge,
                "accepted": accept,
            }
        )
        if accept:
            keep[label] = True
            bubble_mask[labels == label] = 255

    return labels, keep, bubble_mask, components


def build_bubble_components_yolo(image_path, image, args, bubble_model):
    yolo_device = 0 if args.device.startswith("cuda") else args.device
    result = bubble_model.predict(
        source=str(image_path),
        imgsz=args.bubble_imgsz,
        conf=args.bubble_conf,
        device=yolo_device,
        verbose=False,
    )[0]
    bubble_mask = np.zeros(image.shape[:2], dtype=np.uint8)
    components = []

    if result.masks is not None:
        for index, segment in enumerate(result.masks.xy):
            points = np.round(segment).astype(np.int32)
            cv2.fillPoly(bubble_mask, [points], 255)
            box = result.boxes.xyxy[index].cpu().numpy().tolist()
            conf = float(result.boxes.conf[index].cpu().item())
            cls = int(result.boxes.cls[index].cpu().item())
            components.append(
                {
                    "label": index + 1,
                    "bbox": [round(v, 3) for v in box],
                    "confidence": conf,
                    "class_id": cls,
                    "accepted": True,
                }
            )

    return None, None, bubble_mask, components


def polygon_overlap_ratio(textline, bubble_mask):
    x1, y1, x2, y2 = [int(v) for v in textline.xyxy]
    x1 = max(x1, 0)
    y1 = max(y1, 0)
    x2 = min(x2, bubble_mask.shape[1])
    y2 = min(y2, bubble_mask.shape[0])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    poly = np.round(textline.pts.copy()).astype(np.int32)
    poly[:, 0] -= x1
    poly[:, 1] -= y1
    poly_mask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
    cv2.fillPoly(poly_mask, [poly], 255)
    poly_area = int(np.count_nonzero(poly_mask))
    if poly_area == 0:
        return 0.0
    bubble_crop = bubble_mask[y1:y2, x1:x2]
    overlap = int(np.count_nonzero((poly_mask > 0) & (bubble_crop > 0)))
    return overlap / poly_area


def classify_textlines(textlines, labels, bubble_mask, keep, args):
    rows = []
    outside = []
    bubble = []

    for index, textline in enumerate(textlines):
        center_x = int(np.clip(np.round(textline.pts[:, 0].mean()), 0, bubble_mask.shape[1] - 1))
        center_y = int(np.clip(np.round(textline.pts[:, 1].mean()), 0, bubble_mask.shape[0] - 1))
        center_label = int(labels[center_y, center_x]) if labels is not None else 0
        overlap_ratio = polygon_overlap_ratio(textline, bubble_mask)
        if labels is not None:
            center_in_bubble = bool(center_label and keep[center_label])
        else:
            center_in_bubble = bool(bubble_mask[center_y, center_x] > 0)
        is_bubble = bool(center_in_bubble or overlap_ratio >= args.min_bubble_overlap)
        if is_bubble and center_in_bubble and overlap_ratio >= args.min_bubble_overlap:
            bubble_reason = "center+overlap"
        elif is_bubble and center_in_bubble:
            bubble_reason = "center"
        elif is_bubble:
            bubble_reason = "overlap_only"
        else:
            bubble_reason = "outside"

        row = {
            "index": index,
            "text": textline.text,
            "prob": float(textline.prob),
            "direction": textline.direction,
            "font_size": float(textline.font_size),
            "center": [center_x, center_y],
            "bbox": [int(v) for v in textline.xyxy],
            "polygon": np.round(textline.pts).astype(int).tolist(),
            "center_label": center_label,
            "center_in_bubble": center_in_bubble,
            "bubble_overlap_ratio": overlap_ratio,
            "bubble_reason": bubble_reason,
            "class": "bubble" if is_bubble else "outside",
            "fg_rgb": [int(textline.fg_r), int(textline.fg_g), int(textline.fg_b)],
            "bg_rgb": [int(textline.bg_r), int(textline.bg_g), int(textline.bg_b)],
        }
        rows.append(row)
        if is_bubble:
            bubble.append(textline)
        else:
            outside.append(textline)

    return rows, outside, bubble


def save_mask(path, mask, shape):
    if mask is None:
        mask = np.zeros(shape[:2], dtype=np.uint8)
    cv2.imwrite(str(path), mask)


def save_overlay(path, img, rows, bubble_mask):
    overlay = img.copy()
    bubble_layer = np.zeros_like(overlay)
    bubble_layer[:, :, 1] = bubble_mask
    overlay = cv2.addWeighted(overlay, 1.0, bubble_layer, 0.2, 0)

    for row in rows:
        pts = np.array(row["polygon"], dtype=np.int32)
        color = (64, 220, 64) if row["class"] == "bubble" else (255, 64, 64)
        cv2.polylines(overlay, [pts], True, color, 3, cv2.LINE_AA)
        x1, y1, _, _ = row["bbox"]
        label = f'{row["index"]}:{row["class"][0]}'
        cv2.putText(
            overlay,
            label,
            (x1, max(y1 - 4, 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2,
            cv2.LINE_AA,
        )

    cv2.imwrite(str(path), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))


def save_manifest(path, args, rows, components):
    summary = {
        "bubble_count": sum(1 for row in rows if row["class"] == "bubble"),
        "outside_count": sum(1 for row in rows if row["class"] == "outside"),
        "accepted_bubble_components": sum(1 for component in components if component["accepted"]),
    }
    payload = {
        "parameters": {
            "bubble_backend": args.bubble_backend,
            "bubble_model": args.bubble_model,
            "bubble_conf": args.bubble_conf,
            "bubble_imgsz": args.bubble_imgsz,
            "detection_size": args.detection_size,
            "text_threshold": args.text_threshold,
            "box_threshold": args.box_threshold,
            "unclip_ratio": args.unclip_ratio,
            "white_threshold": args.white_threshold,
            "bubble_open_kernel": args.bubble_open_kernel,
            "min_bubble_area": args.min_bubble_area,
            "edge_margin": args.edge_margin,
            "min_fill_ratio": args.min_fill_ratio,
            "max_page_area_ratio": args.max_page_area_ratio,
            "min_bubble_overlap": args.min_bubble_overlap,
            "dilation_offset": args.dilation_offset,
            "kernel_size": args.kernel_size,
        },
        "summary": summary,
        "textlines": rows,
        "bubble_components": components,
    }
    path.write_text(json.dumps(to_builtin(payload), ensure_ascii=False, indent=2), encoding="utf-8")


async def process_one(image_path, output_root, args, mit):
    Detector, Ocr, OcrConfig, dispatch_detection, dispatch_ocr, complete_mask = mit
    image_path = Path(image_path).expanduser().resolve()
    output_dir = output_root / image_path.stem
    output_dir.mkdir(parents=True, exist_ok=True)

    image = np.array(Image.open(image_path).convert("RGB"))
    textlines, raw_mask, _ = await dispatch_detection(
        Detector.ctd,
        image,
        args.detection_size,
        args.text_threshold,
        args.box_threshold,
        args.unclip_ratio,
        False,
        False,
        False,
        False,
        device=args.device,
        verbose=False,
    )
    textlines = await dispatch_ocr(
        Ocr.ocr48px,
        image,
        textlines,
        OcrConfig(
            ocr=Ocr.ocr48px,
            min_text_length=0,
            ignore_bubble=0,
            use_mocr_merge=False,
        ),
        device=args.device,
        verbose=False,
    )
    textlines = [textline for textline in textlines if textline.text.strip()]

    if args.bubble_backend == "yolo":
        labels, keep, bubble_component_mask, components = build_bubble_components_yolo(
            image_path, image, args, args._bubble_model
        )
    else:
        labels, keep, bubble_component_mask, components = build_bubble_components(image, args)
    rows, outside_textlines, bubble_textlines = classify_textlines(
        textlines, labels, bubble_component_mask, keep, args
    )

    outside_mask = None
    bubble_mask = None
    if outside_textlines:
        outside_mask = complete_mask(
            image.copy(),
            raw_mask.copy(),
            outside_textlines,
            dilation_offset=args.dilation_offset,
            kernel_size=args.kernel_size,
        )
    if bubble_textlines:
        bubble_mask = complete_mask(
            image.copy(),
            raw_mask.copy(),
            bubble_textlines,
            dilation_offset=args.dilation_offset,
            kernel_size=args.kernel_size,
        )

    save_mask(output_dir / "raw_mask.png", raw_mask, image.shape)
    save_mask(output_dir / "bubble_components.png", bubble_component_mask, image.shape)
    save_mask(output_dir / "outside_mask.png", outside_mask, image.shape)
    save_mask(output_dir / "bubble_mask.png", bubble_mask, image.shape)
    save_overlay(output_dir / "overlay.png", image, rows, bubble_component_mask)
    save_manifest(output_dir / "manifest.json", args, rows, components)

    print(
        json.dumps(
            {
                "image": str(image_path),
                "output_dir": str(output_dir),
                "textlines": len(rows),
                "outside_count": sum(1 for row in rows if row["class"] == "outside"),
                "bubble_count": sum(1 for row in rows if row["class"] == "bubble"),
            },
            ensure_ascii=False,
        )
    )


async def main():
    args = parse_args()
    ensure_mit_importable(args.mit_root)
    mit = load_mit()
    args._bubble_model = load_bubble_backend(args)
    output_root = Path(args.output_root).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    for image_path in args.inputs:
        await process_one(image_path, output_root, args, mit)


if __name__ == "__main__":
    asyncio.run(main())
