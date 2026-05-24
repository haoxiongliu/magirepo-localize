import argparse
import base64
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops


DEFAULT_PROMPT = (
    "Remove only the text covered by the mask. Reconstruct the original manga artwork under the text. "
    "Do not add speech bubbles, captions, symbols, letters, watermarks, new props, or new characters. "
    "Keep the same line art, tones, colors, lighting, clothing, hair, pose, and background continuity."
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--mask", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--model", default="wanx2.1-imageedit")
    parser.add_argument("--function", default="description_edit_with_mask")
    parser.add_argument("--api-key-env", default="DASHSCOPE_API_KEY")
    parser.add_argument(
        "--endpoint",
        default="https://dashscope.aliyuncs.com/api/v1/services/aigc/image2image/image-synthesis",
    )
    parser.add_argument("--task-endpoint", default="https://dashscope.aliyuncs.com/api/v1/tasks")
    parser.add_argument("--poll-interval", type=float, default=3.0)
    parser.add_argument("--timeout", type=float, default=240.0)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--label", default="dashscope_wan")
    parser.add_argument("--source-for-composite")
    parser.add_argument("--mask-for-composite")
    parser.add_argument("--crop", help="Crop API raw before compositing: left,top,right,bottom")
    return parser.parse_args()


def data_uri(path):
    payload = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{payload}"


def redacted_payload(payload, image_path, mask_path):
    copy = json.loads(json.dumps(payload))
    copy["input"]["base_image_url"] = f"<data:image/png;base64,{image_path.stat().st_size} bytes>"
    copy["input"]["mask_image_url"] = f"<data:image/png;base64,{mask_path.stat().st_size} bytes>"
    return copy


def prepare_inputs(image_path, mask_path, out_dir):
    image = Image.open(image_path).convert("RGB")
    mask = Image.open(mask_path).convert("L")
    if image.size != mask.size:
        raise SystemExit(f"image and mask size mismatch: {image.size} vs {mask.size}")

    mask_arr = np.where(np.asarray(mask) > 127, 255, 0).astype(np.uint8)
    request_image = out_dir / "request_image.png"
    request_mask = out_dir / "request_mask.png"
    image.save(request_image)
    Image.fromarray(mask_arr, "L").save(request_mask)
    return request_image, request_mask


def http_json(url, method, api_key, payload=None, timeout=30):
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    if method == "POST":
        headers["X-DashScope-Async"] = "enable"
    request = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", "replace")
        raise SystemExit(f"HTTP {error.code} from {url}: {detail}") from error


def download(url, path, timeout=120):
    request = urllib.request.Request(url)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            path.write_bytes(response.read())
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", "replace")
        raise SystemExit(f"HTTP {error.code} downloading result: {detail}") from error


def submit_and_wait(args, payload, out_dir):
    api_key = os.environ.get(args.api_key_env)
    if not api_key:
        raise SystemExit(f"missing API key env: {args.api_key_env}")

    submit_response = http_json(args.endpoint, "POST", api_key, payload)
    (out_dir / "submit_response.json").write_text(
        json.dumps(submit_response, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    task_id = submit_response.get("output", {}).get("task_id")
    if not task_id:
        raise SystemExit(f"missing task_id in response: {json.dumps(submit_response, ensure_ascii=False)}")

    deadline = time.time() + args.timeout
    task_url = f"{args.task_endpoint.rstrip('/')}/{task_id}"
    while time.time() < deadline:
        task_response = http_json(task_url, "GET", api_key)
        (out_dir / "task_response.json").write_text(
            json.dumps(task_response, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        output = task_response.get("output", {})
        status = output.get("task_status")
        if status == "SUCCEEDED":
            results = output.get("results") or []
            if not results:
                raise SystemExit(f"task succeeded but returned no results: {json.dumps(task_response, ensure_ascii=False)}")
            url = results[0].get("url")
            if not url:
                raise SystemExit(f"task result has no url: {json.dumps(task_response, ensure_ascii=False)}")
            return task_id, url
        if status in {"FAILED", "CANCELED", "UNKNOWN"}:
            raise SystemExit(f"task {task_id} ended with {status}: {json.dumps(task_response, ensure_ascii=False)}")
        time.sleep(args.poll_interval)

    raise SystemExit(f"timed out waiting for task {task_id}")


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
        crop = [int(item) for item in args.crop.replace(",", " ").split()]
        raw = raw.crop(tuple(crop))
    raw = raw.resize(source.size, Image.Resampling.BICUBIC)

    edit = np.asarray(mask) > 127
    src_arr = np.asarray(source)
    raw_arr = np.asarray(raw)
    comp = src_arr.copy()
    comp[edit] = raw_arr[edit]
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
        "model": args.model,
        "input": {
            "function": args.function,
            "prompt": args.prompt,
            "base_image_url": data_uri(request_image),
            "mask_image_url": data_uri(request_mask),
        },
        "parameters": {
            "n": 1,
            "watermark": False,
        },
    }
    if args.seed is not None:
        payload["parameters"]["seed"] = args.seed

    redacted = redacted_payload(payload, request_image, request_mask)
    (out_dir / "request_payload.redacted.json").write_text(
        json.dumps(redacted, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if args.dry_run:
        print(json.dumps({"dry_run": True, "request": str(out_dir / "request_payload.redacted.json")}, ensure_ascii=False))
        return

    task_id, result_url = submit_and_wait(args, payload, out_dir)
    raw_api = out_dir / "raw_api.png"
    download(result_url, raw_api)
    metrics, source_size, raw_api_size = hard_composite(args, raw_api, out_dir)

    manifest = {
        "label": args.label,
        "model": args.model,
        "function": args.function,
        "prompt": args.prompt,
        "task_id": task_id,
        "result_url": result_url,
        "image": str(image_path),
        "mask": str(mask_path),
        "source_for_composite": str(Path(args.source_for_composite or args.image).expanduser().resolve()),
        "mask_for_composite": str(Path(args.mask_for_composite or args.mask).expanduser().resolve()),
        "crop": args.crop,
        "source_size": source_size,
        "raw_api_size": raw_api_size,
        "metrics_vs_source": metrics,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False))


if __name__ == "__main__":
    main()
