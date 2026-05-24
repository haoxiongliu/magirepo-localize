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
    "图1是原始漫画画面。图2是遮罩参考图，白色区域表示需要编辑，黑色区域表示保持不变。"
    "请生成一张与图1同尺寸、同构图的修复图：只在图2白色区域内删除所有日文文字、白色描边和文字特效，"
    "补全被文字遮挡的原始漫画线稿、颜色、衣服、皮肤和背景。不要生成任何文字、符号、标题框、水印、对话框或说明牌。"
    "遮罩外内容应保持与图1一致。"
)

DEFAULT_GUIDE_PROMPT = (
    "图1是原始漫画画面。图2是一个粗糙的无字参考图，它已经大致去掉文字但局部很模糊，只能作为无字目标参考，"
    "不要照抄其中的模糊和变形。图3是遮罩参考图，白色区域表示需要编辑，黑色区域表示保持不变。"
    "请生成一张与图1同尺寸、同构图的修复图：只在图3白色区域内删除所有日文文字、白色描边和文字特效，"
    "补全被文字遮挡的原始漫画线稿、颜色、衣服、皮肤和背景。不要生成任何文字、符号、标题框、水印、对话框或说明牌。"
    "遮罩外内容应保持与图1一致。"
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--mask", required=True)
    parser.add_argument("--guide-image")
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
    parser.add_argument("--label", default="dashscope_qwen")
    parser.add_argument("--source-for-composite")
    parser.add_argument("--mask-for-composite")
    parser.add_argument("--crop", help="Crop API raw before compositing: left,top,right,bottom")
    return parser.parse_args()


def data_uri(path):
    payload = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{payload}"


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


def redacted_payload(payload, image_paths):
    copy = json.loads(json.dumps(payload))
    image_index = 0
    for item in copy["input"]["messages"][0]["content"]:
        if "image" in item:
            path = image_paths[image_index]
            item["image"] = f"<data:image/png;base64,{path.stat().st_size} bytes>"
            image_index += 1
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
    choices = response.get("output", {}).get("choices") or []
    for choice in choices:
        content = choice.get("message", {}).get("content") or []
        for item in content:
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
    prompt = args.prompt
    content = [{"image": data_uri(request_image)}]
    image_paths = [request_image]
    if args.guide_image:
        guide_path = Path(args.guide_image).expanduser().resolve()
        request_guide = out_dir / "request_guide.png"
        Image.open(guide_path).convert("RGB").resize(Image.open(request_image).size, Image.Resampling.BICUBIC).save(request_guide)
        content.append({"image": data_uri(request_guide)})
        image_paths.append(request_guide)
        if args.prompt == DEFAULT_PROMPT:
            prompt = DEFAULT_GUIDE_PROMPT
    content.append({"image": data_uri(request_mask)})
    image_paths.append(request_mask)
    content.append({"text": prompt})
    payload = {
        "model": args.model,
        "input": {
            "messages": [
                {
                    "role": "user",
                    "content": content,
                }
            ]
        },
        "parameters": {
            "n": 1,
            "negative_prompt": "文字, 字幕, 标题, 水印, 对话框, speech bubble, caption, text, watermark",
            "prompt_extend": False,
            "watermark": False,
            "size": args.size,
        },
    }
    if args.seed is not None:
        payload["parameters"]["seed"] = args.seed

    redacted = redacted_payload(payload, image_paths)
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
        "prompt": prompt,
        "image": str(image_path),
        "mask": str(mask_path),
        "guide_image": args.guide_image,
        "source_for_composite": str(Path(args.source_for_composite or args.image).expanduser().resolve()),
        "mask_for_composite": str(Path(args.mask_for_composite or args.mask).expanduser().resolve()),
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
