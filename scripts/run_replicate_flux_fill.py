import argparse
import base64
import json
import os
import time
from pathlib import Path

import numpy as np
import requests
from PIL import Image, ImageChops


DEFAULT_PROMPT = (
    "Remove all text, lettering, captions, and white text outlines inside the mask. "
    "Reconstruct the original manga artwork underneath. Do not add any text, symbols, signs, speech bubbles, watermarks, or captions. "
    "Preserve the original line art, colors, clothing, skin, pose, and background continuity."
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--mask", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--model", default="black-forest-labs/flux-fill-pro")
    parser.add_argument("--api-key-env", default="REPLICATE_API_TOKEN")
    parser.add_argument("--poll-interval", type=float, default=3.0)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--label", default="replicate_flux_fill")
    parser.add_argument("--source-for-composite")
    parser.add_argument("--mask-for-composite")
    parser.add_argument("--crop")
    return parser.parse_args()


def data_uri(path):
    payload = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{payload}"


def prepare_inputs(image_path, mask_path, out_dir):
    image = Image.open(image_path).convert("RGB")
    mask = Image.open(mask_path).convert("L")
    if image.size != mask.size:
        raise SystemExit(f"image and mask size mismatch: {image.size} vs {mask.size}")
    request_image = out_dir / "request_image.png"
    request_mask = out_dir / "request_mask.png"
    image.save(request_image)
    Image.fromarray(np.where(np.asarray(mask) > 127, 255, 0).astype(np.uint8), "L").save(request_mask)
    return request_image, request_mask


def diff_image(a, b):
    diff = ImageChops.difference(a.convert("RGB"), b.convert("RGB"))
    arr = np.asarray(diff)
    boosted = np.clip(arr.astype(np.int16) * 4, 0, 255).astype(np.uint8)
    return Image.fromarray(boosted, "RGB"), {
        "mae": float(arr.mean()),
        "rms": float(np.sqrt((arr.astype(np.float32) ** 2).mean())),
        "changed_gt12_pct": float((arr.max(axis=2) > 12).mean() * 100),
    }


def hard_composite(args, raw_api_path, out_dir):
    source_path = Path(args.source_for_composite or args.image).expanduser().resolve()
    mask_path = Path(args.mask_for_composite or args.mask).expanduser().resolve()
    source = Image.open(source_path).convert("RGB")
    mask = Image.open(mask_path).convert("L").resize(source.size, Image.Resampling.NEAREST)
    raw = Image.open(raw_api_path).convert("RGB")
    if args.crop:
        raw = raw.crop(tuple(int(item) for item in args.crop.replace(",", " ").split()))
    raw = raw.resize(source.size, Image.Resampling.BICUBIC)
    edit = np.asarray(mask) > 127
    comp = np.asarray(source).copy()
    comp[edit] = np.asarray(raw)[edit]
    composited = Image.fromarray(comp, "RGB")
    diff, metrics = diff_image(source, composited)
    source.save(out_dir / "source.png")
    mask.save(out_dir / "mask.png")
    raw.save(out_dir / "raw.png")
    composited.save(out_dir / "composited.png")
    diff.save(out_dir / "diff_vs_source.png")
    return metrics, source.size, Image.open(raw_api_path).size


def main():
    args = parse_args()
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    image_path = Path(args.image).expanduser().resolve()
    mask_path = Path(args.mask).expanduser().resolve()
    request_image, request_mask = prepare_inputs(image_path, mask_path, out_dir)

    payload = {
        "input": {
            "image": data_uri(request_image),
            "mask": data_uri(request_mask),
            "prompt": args.prompt,
        }
    }
    if args.seed is not None:
        payload["input"]["seed"] = args.seed

    redacted = json.loads(json.dumps(payload))
    redacted["input"]["image"] = f"<data:image/png;base64,{request_image.stat().st_size} bytes>"
    redacted["input"]["mask"] = f"<data:image/png;base64,{request_mask.stat().st_size} bytes>"
    (out_dir / "request_payload.redacted.json").write_text(json.dumps(redacted, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.dry_run:
        print(json.dumps({"dry_run": True, "request": str(out_dir / "request_payload.redacted.json")}, ensure_ascii=False))
        return

    token = os.environ.get(args.api_key_env)
    if not token:
        raise SystemExit(f"missing API key env: {args.api_key_env}")
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
        "Prefer": "wait",
    }
    create_url = f"https://api.replicate.com/v1/models/{args.model}/predictions"
    response = requests.post(create_url, headers=headers, json=payload, timeout=60)
    if response.status_code >= 400:
        raise SystemExit(f"HTTP {response.status_code}: {response.text}")
    prediction = response.json()
    (out_dir / "submit_response.json").write_text(json.dumps(prediction, ensure_ascii=False, indent=2), encoding="utf-8")

    deadline = time.time() + args.timeout
    while prediction.get("status") not in {"succeeded", "failed", "canceled"}:
        if time.time() > deadline:
            raise SystemExit(f"timed out waiting for prediction {prediction.get('id')}")
        time.sleep(args.poll_interval)
        response = requests.get(prediction["urls"]["get"], headers={"Authorization": f"Bearer {token}"}, timeout=60)
        if response.status_code >= 400:
            raise SystemExit(f"HTTP {response.status_code}: {response.text}")
        prediction = response.json()
        (out_dir / "prediction_response.json").write_text(json.dumps(prediction, ensure_ascii=False, indent=2), encoding="utf-8")

    if prediction.get("status") != "succeeded":
        raise SystemExit(f"prediction ended with {prediction.get('status')}: {json.dumps(prediction, ensure_ascii=False)}")
    output = prediction.get("output")
    result_url = output[0] if isinstance(output, list) else output
    if not result_url:
        raise SystemExit(f"missing output url: {json.dumps(prediction, ensure_ascii=False)}")
    raw_api = out_dir / "raw_api.png"
    r = requests.get(result_url, timeout=120)
    if r.status_code >= 400:
        raise SystemExit(f"HTTP {r.status_code} downloading result: {r.text}")
    raw_api.write_bytes(r.content)
    metrics, source_size, raw_api_size = hard_composite(args, raw_api, out_dir)
    manifest = {
        "label": args.label,
        "model": args.model,
        "prompt": args.prompt,
        "prediction_id": prediction.get("id"),
        "image": str(image_path),
        "mask": str(mask_path),
        "source_for_composite": str(Path(args.source_for_composite or args.image).expanduser().resolve()),
        "mask_for_composite": str(Path(args.mask_for_composite or args.mask).expanduser().resolve()),
        "crop": args.crop,
        "result_url": result_url,
        "source_size": source_size,
        "raw_api_size": raw_api_size,
        "metrics_vs_source": metrics,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False))


if __name__ == "__main__":
    main()
