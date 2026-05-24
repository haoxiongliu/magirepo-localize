import argparse
import asyncio
import json
from pathlib import Path
import sys

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.refine_outside_text_mask import (
    ensure_mit_importable,
    load_mit,
    load_bubble_backend,
    parse_args as _unused_parse_args,
    process_one as stage1_process_one,
)
from scripts.review_overlap_only_with_vlm import (
    CONTAINER_OVERRIDE_CATEGORIES,
    CONTAINER_OVERRIDE_MAX_BUBBLE_OVERLAP,
    CONTAINER_OVERRIDE_MIN_FONT_SIZE,
    CONTAINER_PROMPT_TEXT,
    ask_vlm_batch,
    build_crop,
    load_vlm,
    row_to_textline,
)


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
    parser.add_argument("--enable-stage2-vlm", action="store_true")
    parser.add_argument("--vlm-model-id", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--vlm-max-new-tokens", type=int, default=96)
    parser.add_argument("--vlm-crop-pad-scale", type=float, default=1.5)
    parser.add_argument("--vlm-crop-pad-min", type=int, default=48)
    parser.add_argument("--vlm-batch-size", type=int, default=8)
    parser.add_argument("--vlm-candidate-reason", default="overlap_only")
    parser.add_argument("--vlm-confidence-threshold", type=float, default=0.75)
    parser.add_argument("--vlm-container-confidence-threshold", type=float, default=0.9)
    parser.add_argument("--skip-existing-stage1", action="store_true")
    parser.add_argument("--skip-existing-stage2", action="store_true")
    return parser.parse_args()


def save_mask(path, mask, shape):
    import cv2
    import numpy as np

    if mask is None:
        mask = np.zeros(shape[:2], dtype=np.uint8)
    cv2.imwrite(str(path), mask)


def save_overlay(path, image, rows):
    import cv2
    import numpy as np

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


async def run_stage2_for_page(image_path, stage1_dir, stage2_dir, args, complete_mask, Quadrilateral, pipe):
    import numpy as np
    from PIL import Image

    image_path = Path(image_path).expanduser().resolve()
    stage1_dir = Path(stage1_dir).expanduser().resolve()
    stage2_dir = Path(stage2_dir).expanduser().resolve()
    crops_dir = stage2_dir / "crops"
    stage2_dir.mkdir(parents=True, exist_ok=True)
    crops_dir.mkdir(parents=True, exist_ok=True)

    image = np.array(Image.open(image_path).convert("RGB"))
    raw_mask = np.array(Image.open(stage1_dir / "raw_mask.png").convert("L"))
    manifest = json.loads((stage1_dir / "manifest.json").read_text(encoding="utf-8"))
    rows = manifest["textlines"]
    candidates = [row for row in rows if row["bubble_reason"] == args.vlm_candidate_reason]

    review_inputs = []
    for row in candidates:
        crop_path = build_crop(
            image,
            row,
            crops_dir / f'{row["index"]:03d}.png',
            args.vlm_crop_pad_scale,
            args.vlm_crop_pad_min,
        )
        review_inputs.append((row, crop_path))

    reviews = []
    for start in range(0, len(review_inputs), args.vlm_batch_size):
        batch = review_inputs[start:start + args.vlm_batch_size]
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
        if review["inside_bubble"] is True and review["confidence"] >= args.vlm_confidence_threshold
    ]
    container_reviews = []
    for start in range(0, len(container_inputs), args.vlm_batch_size):
        batch = container_inputs[start:start + args.vlm_batch_size]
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
        if inside is False and confidence >= args.vlm_confidence_threshold:
            row["final_class"] = "outside"
        elif inside is True and confidence >= args.vlm_confidence_threshold:
            if (
                container_review
                and container_review["inside_bubble"] is False
                and container_review["confidence"] >= args.vlm_container_confidence_threshold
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

    save_mask(stage2_dir / "outside_mask_vlm.png", outside_mask, image.shape)
    save_mask(stage2_dir / "bubble_mask_vlm.png", bubble_mask, image.shape)
    save_overlay(stage2_dir / "overlay_vlm.png", image, rows)

    payload = {
        "source": str(image_path),
        "stage1_dir": str(stage1_dir),
        "model_id": args.vlm_model_id,
        "candidate_reason": args.vlm_candidate_reason,
        "confidence_threshold": args.vlm_confidence_threshold,
        "container_confidence_threshold": args.vlm_container_confidence_threshold,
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
    (stage2_dir / "manifest_vlm.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return payload["summary"]


async def main():
    args = parse_args()
    args.max_new_tokens = args.vlm_max_new_tokens
    ensure_mit_importable(args.mit_root)
    mit = load_mit()
    args._bubble_model = load_bubble_backend(args)
    output_root = Path(args.output_root).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    stage2_mit = None
    vlm_pipe = None
    if args.enable_stage2_vlm:
        from manga_translator.mask_refinement.text_mask_utils import complete_mask
        from manga_translator.utils import Quadrilateral

        stage2_mit = (Quadrilateral, complete_mask)
        vlm_pipe = load_vlm(args.vlm_model_id)

    summaries = []
    for image_path in args.inputs:
        image_path = Path(image_path).expanduser().resolve()
        page_dir = output_root / image_path.stem
        stage1_dir = page_dir / "stage1"
        stage2_dir = page_dir / "stage2_vlm"

        if args.skip_existing_stage1 and (stage1_dir / "manifest.json").exists():
            stage1_summary = {"skipped": True}
        else:
            stage1_dir.mkdir(parents=True, exist_ok=True)
            await stage1_process_one(image_path, stage1_dir.parent, args, mit)
            # stage1_process_one writes into output_root/<stem>; move it under stage1 for consistency
            if not stage1_dir.exists():
                stage1_dir.mkdir(parents=True, exist_ok=True)
            generated_dir = stage1_dir.parent / image_path.stem
            if generated_dir != stage1_dir and generated_dir.exists():
                for item in generated_dir.iterdir():
                    target = stage1_dir / item.name
                    item.replace(target)
                generated_dir.rmdir()
            stage1_manifest = json.loads((stage1_dir / "manifest.json").read_text(encoding="utf-8"))
            stage1_summary = stage1_manifest["summary"]

        page_summary = {"image": str(image_path), "stage1": stage1_summary}

        if args.enable_stage2_vlm:
            if args.skip_existing_stage2 and (stage2_dir / "manifest_vlm.json").exists():
                stage2_summary = json.loads((stage2_dir / "manifest_vlm.json").read_text(encoding="utf-8"))["summary"]
            else:
                Quadrilateral, complete_mask = stage2_mit
                stage2_summary = await run_stage2_for_page(
                    image_path,
                    stage1_dir,
                    stage2_dir,
                    args,
                    complete_mask,
                    Quadrilateral,
                    vlm_pipe,
                )
            page_summary["stage2_vlm"] = stage2_summary

        summaries.append(page_summary)
        print(json.dumps(page_summary, ensure_ascii=False))

    (output_root / "pipeline_summary.json").write_text(
        json.dumps(summaries, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    asyncio.run(main())
