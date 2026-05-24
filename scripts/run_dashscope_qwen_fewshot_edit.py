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
    "Image 1 is an example source manga panel with Japanese text. Image 2 is the matching clean blank version of Image 1. "
    "Learn the edit from Image 1 to Image 2: remove Japanese text strokes, white text outlines, captions, sound-effect lettering, and text decorations, "
    "then reconstruct the original manga artwork underneath while preserving the same line art, colors, character design, clothing, pose, background, and panel border. "
    "Apply the same transformation to Image 3. Output only the clean blank version of Image 3. "
    "Do not add any new text, letters, symbols, captions, speech bubbles, watermarks, signs, or new objects."
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--example-source", required=True)
    parser.add_argument("--example-blank", required=True)
    parser.add_argument("--target-source", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--model", default="qwen-image-2.0-pro")
    parser.add_argument("--size", default="896*608")
    parser.add_argument("--api-key-env", default="DASHSCOPE_API_KEY")
    parser.add_argument(
        "--endpoint",
        default="https://dashscope.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation",
    )
    parser.add_argument("--timeout", type=float, default=240.0)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--label", default="dashscope_qwen_fewshot")
    parser.add_argument("--source-for-composite", required=True)
    parser.add_argument("--mask-for-composite", required=True)
    parser.add_argument("--crop")
    return parser.parse_args()


def data_uri(path):
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def save_request_image(path, out_path, size):
    image = Image.open(path).convert("RGB")
    if image.size != size:
        image = image.resize(size, Image.Resampling.LANCZOS)
    image.save(out_path)


def redacted_payload(payload, paths):
    copy = json.loads(json.dumps(payload))
    i = 0
    for item in copy["input"]["messages"][0]["content"]:
        if "image" in item:
            path = paths[i]
            item["image"] = f"<data:image/png;base64,{path.stat().st_size} bytes>"
            i += 1
    return copy


def http_json(url, api_key, payload, timeout):
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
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


def output_url(response):
    for choice in response.get("output", {}).get("choices") or []:
        for item in choice.get("message", {}).get("content") or []:
            if item.get("image"):
                return item["image"]
    raise SystemExit(f"missing image url in response: {json.dumps(response, ensure_ascii=False)}")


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
    source = Image.open(args.source_for_composite).convert("RGB")
    mask = Image.open(args.mask_for_composite).convert("L").resize(source.size, Image.Resampling.NEAREST)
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
    request_size = tuple(int(part) for part in args.size.replace("x", "*").split("*"))
    paths = []
    for name, source in [
        ("request_example_source.png", args.example_source),
        ("request_example_blank.png", args.example_blank),
        ("request_target_source.png", args.target_source),
    ]:
        out_path = out_dir / name
        save_request_image(Path(source).expanduser().resolve(), out_path, request_size)
        paths.append(out_path)

    payload = {
        "model": args.model,
        "input": {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"image": data_uri(paths[0])},
                        {"image": data_uri(paths[1])},
                        {"image": data_uri(paths[2])},
                        {"text": args.prompt},
                    ],
                }
            ]
        },
        "parameters": {
            "n": 1,
            "negative_prompt": "text, letters, Japanese text, captions, speech bubble, watermark, sign, logo",
            "prompt_extend": False,
            "watermark": False,
            "size": args.size,
        },
    }
    if args.seed is not None:
        payload["parameters"]["seed"] = args.seed

    redacted = redacted_payload(payload, paths)
    (out_dir / "request_payload.redacted.json").write_text(
        json.dumps(redacted, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if args.dry_run:
        print(json.dumps({"dry_run": True, "request": str(out_dir / "request_payload.redacted.json")}, ensure_ascii=False))
        return

    api_key = os.environ.get(args.api_key_env)
    if not api_key:
        raise SystemExit(f"missing API key env: {args.api_key_env}")
    start = time.time()
    response = http_json(args.endpoint, api_key, payload, args.timeout)
    (out_dir / "response.json").write_text(json.dumps(response, ensure_ascii=False, indent=2), encoding="utf-8")
    url = output_url(response)
    raw_api = out_dir / "raw_api.png"
    download(url, raw_api)
    metrics, source_size, raw_api_size = hard_composite(args, raw_api, out_dir)
    manifest = {
        "label": args.label,
        "model": args.model,
        "prompt": args.prompt,
        "example_source": str(Path(args.example_source).expanduser().resolve()),
        "example_blank": str(Path(args.example_blank).expanduser().resolve()),
        "target_source": str(Path(args.target_source).expanduser().resolve()),
        "source_for_composite": str(Path(args.source_for_composite).expanduser().resolve()),
        "mask_for_composite": str(Path(args.mask_for_composite).expanduser().resolve()),
        "crop": args.crop,
        "size": args.size,
        "elapsed_sec": round(time.time() - start, 3),
        "result_url": url,
        "source_size": source_size,
        "raw_api_size": raw_api_size,
        "metrics_vs_source": metrics,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False))


if __name__ == "__main__":
    main()
