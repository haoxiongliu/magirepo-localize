import argparse
import asyncio
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

PRIMARY_PROMPT_TEXT = (
    "The red outline marks the target text. "
    "Is the marked text inside a speech bubble or narration bubble? "
    'Return JSON like {"inside_bubble": true, "confidence": 0.93, "reason": "short"}.'
)

CONTAINER_PROMPT_TEXT = (
    "The red outline marks the target text in a manga crop. "
    "Decide whether the marked text is inside a dialogue bubble. "
    "A dialogue bubble means speech, thought, or narration balloon content intended as spoken or thought text. "
    "Rectangular title boxes, sidebars, labels, posters, signs, UI panels, device screens, sound effects, and panel-edge captions are not dialogue bubbles even if they have borders. "
    'Return compact JSON only: {"inside_bubble": true|false, "category": "dialogue_bubble"|"caption_box"|"label_or_sign"|"sfx"|"other", "confidence": 0.0-1.0, "reason": "..."}.' 
)

CONTAINER_OVERRIDE_CATEGORIES = {"caption_box", "label_or_sign", "sfx"}
CONTAINER_OVERRIDE_MIN_FONT_SIZE = 60.0
CONTAINER_OVERRIDE_MAX_BUBBLE_OVERLAP = 0.4


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--stage1-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--mit-root", default="/tmp/manga-image-translator")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--crop-pad-scale", type=float, default=1.5)
    parser.add_argument("--crop-pad-min", type=int, default=48)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--candidate-reason", default="overlap_only")
    parser.add_argument("--confidence-threshold", type=float, default=0.75)
    parser.add_argument("--container-confidence-threshold", type=float, default=0.9)
    return parser.parse_args()


def ensure_mit_importable(mit_root):
    mit_root = str(Path(mit_root).expanduser().resolve())
    if mit_root not in sys.path:
        sys.path.insert(0, mit_root)


def load_mit():
    from manga_translator.mask_refinement.text_mask_utils import complete_mask
    from manga_translator.utils import Quadrilateral

    return Quadrilateral, complete_mask


def load_vlm(model_id):
    from transformers import pipeline

    return pipeline(
        "image-text-to-text",
        model=model_id,
        device_map="auto",
        dtype="auto",
    )


def extract_json(text):
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def build_crop(image, row, output_path, pad_scale, pad_min):
    x1, y1, x2, y2 = row["bbox"]
    pad = max(int(row["font_size"] * pad_scale), pad_min)
    xa = max(x1 - pad, 0)
    ya = max(y1 - pad, 0)
    xb = min(x2 + pad, image.shape[1])
    yb = min(y2 + pad, image.shape[0])
    crop = image[ya:yb, xa:xb].copy()
    polygon = np.array(row["polygon"], dtype=np.int32)
    polygon[:, 0] -= xa
    polygon[:, 1] -= ya
    cv2.polylines(crop, [polygon], True, (255, 0, 0), 4, cv2.LINE_AA)
    Image.fromarray(crop).save(output_path)
    return output_path


def build_messages(crop_path, prompt_text):
    image = Image.open(crop_path).convert("RGB")
    return [
        {
            "role": "system",
            "content": [
                {
                    "type": "text",
                    "text": "You classify one marked Japanese manga text region. Answer with compact JSON only.",
                }
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {
                    "type": "text",
                    "text": prompt_text,
                },
            ],
        },
    ]


def parse_review_answer(answer):
    parsed = extract_json(answer)
    if parsed is None:
        return {
            "raw_answer": answer,
            "inside_bubble": None,
            "confidence": 0.0,
            "reason": "unparsed",
        }
    return {
        "raw_answer": answer,
        "inside_bubble": parsed.get("inside_bubble"),
        "category": str(parsed.get("category", "")),
        "confidence": float(parsed.get("confidence", 0.0) or 0.0),
        "reason": str(parsed.get("reason", "")),
    }


def ask_vlm_batch(pipe, crop_paths, args, prompt_text=PRIMARY_PROMPT_TEXT):
    outputs = pipe(
        text=[build_messages(crop_path, prompt_text) for crop_path in crop_paths],
        max_new_tokens=args.max_new_tokens,
    )
    reviews = []
    for output in outputs:
        answer = output[-1]["generated_text"][-1]["content"]
        reviews.append(parse_review_answer(answer))
    return reviews


def ask_vlm(pipe, crop_path, args, prompt_text=PRIMARY_PROMPT_TEXT):
    return ask_vlm_batch(pipe, [crop_path], args, prompt_text)[0]


def row_to_textline(row, Quadrilateral):
    polygon = np.array(row["polygon"], dtype=np.float32)
    return Quadrilateral(
        polygon,
        row["text"],
        float(row["prob"]),
        int(row["fg_rgb"][0]),
        int(row["fg_rgb"][1]),
        int(row["fg_rgb"][2]),
        int(row["bg_rgb"][0]),
        int(row["bg_rgb"][1]),
        int(row["bg_rgb"][2]),
    )


def save_mask(path, mask, shape):
    if mask is None:
        mask = np.zeros(shape[:2], dtype=np.uint8)
    cv2.imwrite(str(path), mask)


def save_overlay(path, image, rows):
    overlay = image.copy()
    for row in rows:
        polygon = np.array(row["polygon"], dtype=np.int32)
        color = (64, 220, 64) if row["final_class"] == "bubble" else (255, 64, 64)
        cv2.polylines(overlay, [polygon], True, color, 3, cv2.LINE_AA)
        x1, y1, _, _ = row["bbox"]
        label = f'{row["index"]}:{row["final_class"][0]}'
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


async def main():
    args = parse_args()
    ensure_mit_importable(args.mit_root)
    Quadrilateral, complete_mask = load_mit()

    source_path = Path(args.source).expanduser().resolve()
    stage1_dir = Path(args.stage1_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    crops_dir = output_dir / "crops"
    output_dir.mkdir(parents=True, exist_ok=True)
    crops_dir.mkdir(parents=True, exist_ok=True)

    image = np.array(Image.open(source_path).convert("RGB"))
    raw_mask = np.array(Image.open(stage1_dir / "raw_mask.png").convert("L"))
    manifest = json.loads((stage1_dir / "manifest.json").read_text(encoding="utf-8"))
    rows = manifest["textlines"]

    candidates = [row for row in rows if row["bubble_reason"] == args.candidate_reason]
    pipe = load_vlm(args.model_id) if candidates else None

    review_inputs = []
    for row in candidates:
        crop_path = build_crop(
            image,
            row,
            crops_dir / f'{row["index"]:03d}.png',
            args.crop_pad_scale,
            args.crop_pad_min,
        )
        review_inputs.append((row, crop_path))

    reviews = []
    for start in range(0, len(review_inputs), args.batch_size):
        batch = review_inputs[start:start + args.batch_size]
        batch_reviews = ask_vlm_batch(pipe, [crop_path for _, crop_path in batch], args)
        for (row, crop_path), review in zip(batch, batch_reviews):
            reviews.append(
                {
                    "index": row["index"],
                    "text": row["text"],
                    "crop_path": str(crop_path),
                    **review,
                }
            )

    container_inputs = [
        (row, crop_path)
        for (row, crop_path), review in zip(review_inputs, reviews)
        if review["inside_bubble"] is True and review["confidence"] >= args.confidence_threshold
    ]
    container_reviews = []
    for start in range(0, len(container_inputs), args.batch_size):
        batch = container_inputs[start:start + args.batch_size]
        batch_reviews = ask_vlm_batch(
            pipe,
            [crop_path for _, crop_path in batch],
            args,
            CONTAINER_PROMPT_TEXT,
        )
        for (row, crop_path), review in zip(batch, batch_reviews):
            container_reviews.append(
                {
                    "index": row["index"],
                    "text": row["text"],
                    "crop_path": str(crop_path),
                    **review,
                }
            )

    review_map = {review["index"]: review for review in reviews}
    container_review_map = {review["index"]: review for review in container_reviews}
    for row in rows:
        review = review_map.get(row["index"])
        container_review = container_review_map.get(row["index"])
        row["stage2_review"] = review
        row["stage2_container_review"] = container_review
        if not review:
            row["final_class"] = row["class"]
            continue
        inside = review["inside_bubble"]
        confidence = review["confidence"]
        if inside is False and confidence >= args.confidence_threshold:
            row["final_class"] = "outside"
        elif inside is True and confidence >= args.confidence_threshold:
            if (
                container_review
                and container_review["inside_bubble"] is False
                and container_review["confidence"] >= args.container_confidence_threshold
                and container_review["category"] in CONTAINER_OVERRIDE_CATEGORIES
                and row["font_size"] >= CONTAINER_OVERRIDE_MIN_FONT_SIZE
                and row["bubble_overlap_ratio"] <= CONTAINER_OVERRIDE_MAX_BUBBLE_OVERLAP
            ):
                row["final_class"] = "outside"
            else:
                row["final_class"] = "bubble"
        else:
            row["final_class"] = row["class"]

    outside_lines = [row_to_textline(row, Quadrilateral) for row in rows if row["final_class"] == "outside"]
    bubble_lines = [row_to_textline(row, Quadrilateral) for row in rows if row["final_class"] == "bubble"]

    outside_mask = None
    bubble_mask = None
    if outside_lines:
        outside_mask = complete_mask(image.copy(), raw_mask.copy(), outside_lines, dilation_offset=0, kernel_size=1)
    if bubble_lines:
        bubble_mask = complete_mask(image.copy(), raw_mask.copy(), bubble_lines, dilation_offset=0, kernel_size=1)

    save_mask(output_dir / "outside_mask_vlm.png", outside_mask, image.shape)
    save_mask(output_dir / "bubble_mask_vlm.png", bubble_mask, image.shape)
    save_overlay(output_dir / "overlay_vlm.png", image, rows)

    payload = {
        "source": str(source_path),
        "stage1_dir": str(stage1_dir),
        "model_id": args.model_id,
        "candidate_reason": args.candidate_reason,
        "confidence_threshold": args.confidence_threshold,
        "container_confidence_threshold": args.container_confidence_threshold,
        "summary": {
            "candidate_count": len(candidates),
            "bubble_positive_rechecks": len(container_reviews),
            "reclassified_to_outside": sum(
                1
                for row in rows
                if row.get("stage2_review")
                and row["class"] == "bubble"
                and row["final_class"] == "outside"
            ),
            "overridden_by_container_check": sum(
                1
                for row in rows
                if row.get("stage2_container_review")
                and row["stage2_review"]["inside_bubble"] is True
                and row["stage2_container_review"]["inside_bubble"] is False
                and row["final_class"] == "outside"
            ),
            "final_outside_count": sum(1 for row in rows if row["final_class"] == "outside"),
            "final_bubble_count": sum(1 for row in rows if row["final_class"] == "bubble"),
        },
        "reviews": reviews,
        "container_reviews": container_reviews,
        "textlines": rows,
    }
    (output_dir / "manifest_vlm.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(payload["summary"], ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())
