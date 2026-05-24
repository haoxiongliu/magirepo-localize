import argparse
import base64
import hashlib
from html import escape
from io import BytesIO
import json
import os
from pathlib import Path
import sys
import time
import urllib.error
import urllib.request
import uuid

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
DEFAULT_DEMOS = ["demo_43.png", "demo_45.png", "demo_47.png", "demo_53.png", "demo_62.png"]
DEFAULT_CROP_DEMOS = {"demo_43", "demo_62"}
DEFAULT_PROMPT = (
    "Edit the masked area of this manga panel. The mask marks overlaid Japanese text and its "
    "glow, outline, shadow, or printed effects. Remove that lettering and restore the artwork "
    "that should be underneath it, continuing the surrounding hair, face, clothing, background, "
    "screentone, color gradients, and black line art. If an existing speech balloon or caption "
    "box outline is already visible, preserve it and clean only its interior. Do not create new "
    "speech balloons, caption boxes, white rectangles, panel borders, text, symbols, logos, "
    "watermarks, characters, props, or decorative marks."
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="*")
    parser.add_argument("--sources-dir", default="resources/sources")
    parser.add_argument("--reference-blanks", default="resources/blanks")
    parser.add_argument("--output-root", default="tmp/inpaint_runs")
    parser.add_argument("--mode", choices=["whole-page", "crop", "both"], default="both")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--provider", choices=["bfl", "openai"], default="bfl")
    parser.add_argument("--model", default="flux-pro-1.0-fill")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--openai-base-url", default="https://api.openai.com/v1")
    parser.add_argument("--bfl-api-key-env", default="BFL_API_KEY")
    parser.add_argument("--bfl-endpoint", default="https://api.bfl.ai/v1/flux-pro-1.0-fill")
    parser.add_argument("--bfl-steps", type=int, default=50)
    parser.add_argument("--bfl-guidance", type=float, default=30)
    parser.add_argument("--bfl-safety-tolerance", type=int, default=2)
    parser.add_argument("--bfl-prompt-upsampling", action="store_true")
    parser.add_argument("--poll-interval", type=float, default=1.0)
    parser.add_argument("--poll-timeout", type=float, default=600)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--size", default="match-input")
    parser.add_argument("--quality", default="high")
    parser.add_argument("--output-format", default="png", choices=["png", "jpeg", "webp"])
    parser.add_argument(
        "--request-canvas",
        choices=["crop", "pad-supported", "fit-supported", "1024x1024", "1536x1024", "1024x1536"],
        default="pad-supported",
    )
    parser.add_argument("--canvas-fill", default="white")
    parser.add_argument("--mask-source", choices=["production", "oracle"], default="production")
    parser.add_argument("--mask-file")
    parser.add_argument("--mit-root", default="/tmp/manga-image-translator")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--detection-size", type=int, default=2048)
    parser.add_argument("--text-threshold", type=float, default=0.5)
    parser.add_argument("--box-threshold", type=float, default=0.7)
    parser.add_argument("--unclip-ratio", type=float, default=2.3)
    parser.add_argument("--oracle-threshold", type=int, default=35)
    parser.add_argument("--mask-dilate", type=int, default=5)
    parser.add_argument("--min-mask-area", type=int, default=16)
    parser.add_argument("--crop-pages", nargs="*", default=sorted(DEFAULT_CROP_DEMOS))
    parser.add_argument("--crop-panel-indexes", nargs="*", type=int)
    parser.add_argument("--crop-scope", choices=["panel", "mask"], default="panel")
    parser.add_argument("--crop-pad", type=int, default=160)
    parser.add_argument("--panel-pad", type=int, default=24)
    parser.add_argument("--feather-radius", type=float, default=3.0)
    parser.add_argument("--max-pages", type=int)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--write-blanks", action="store_true")
    return parser.parse_args()


def load_rgb(path):
    return Image.open(path).convert("RGB")


def save_rgb(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    image.convert("RGB").save(path)


def image_to_array(image):
    return np.array(image.convert("RGB"))


def mask_to_array(mask):
    return np.array(mask.convert("L")) > 0


def find_inputs(args):
    if args.inputs:
        paths = [Path(item).expanduser().resolve() for item in args.inputs]
    else:
        sources_dir = Path(args.sources_dir).expanduser().resolve()
        paths = [sources_dir / name for name in DEFAULT_DEMOS]

    rows = []
    for path in paths:
        if path.is_dir():
            rows.extend(
                sorted(
                    child.resolve()
                    for child in path.iterdir()
                    if child.suffix.lower() in IMAGE_EXTENSIONS
                )
            )
        elif path.suffix.lower() in IMAGE_EXTENSIONS:
            rows.append(path)
    if args.max_pages:
        rows = rows[: args.max_pages]
    return rows


def reference_path_for(source_path, args):
    reference_dir = Path(args.reference_blanks).expanduser().resolve()
    candidate = reference_dir / source_path.name
    return candidate if candidate.exists() else None


def dilate_mask(mask, radius):
    result = mask.convert("L")
    for _ in range(max(radius, 0)):
        result = result.filter(ImageFilter.MaxFilter(3))
    return result


def clean_mask(mask):
    result = mask.convert("L")
    result = result.filter(ImageFilter.MinFilter(3))
    result = result.filter(ImageFilter.MaxFilter(3))
    return result


def oracle_mask(source_image, reference_image, args):
    source = image_to_array(source_image).astype(np.int16)
    reference = image_to_array(reference_image).astype(np.int16)
    diff = np.abs(source - reference).max(axis=2)
    mask = Image.fromarray(np.where(diff >= args.oracle_threshold, 255, 0).astype(np.uint8), mode="L")
    mask = clean_mask(mask)
    mask = dilate_mask(mask, args.mask_dilate)
    return mask


async def detect_text_mask_async(source_path, args):
    mit_root = Path(args.mit_root).expanduser().resolve()
    if str(mit_root) not in sys.path:
        sys.path.insert(0, str(mit_root))

    from manga_translator.config import Detector
    from manga_translator.detection import dispatch as dispatch_detection

    image = image_to_array(load_rgb(source_path))
    _, raw_mask, _ = await dispatch_detection(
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
    return Image.fromarray(raw_mask.astype(np.uint8), mode="L")


def production_mask(source_path, args):
    import asyncio

    try:
        mask = asyncio.run(detect_text_mask_async(source_path, args))
    except Exception as exc:
        raise RuntimeError(
            "production mask generation failed. Install/import manga-image-translator dependencies "
            "or rerun with --mask-source oracle for reference-based demo comparison."
        ) from exc
    return dilate_mask(mask, args.mask_dilate)


def build_mask(source_path, source_image, reference_image, page_dir, args):
    if args.mask_file:
        mask = Image.open(Path(args.mask_file).expanduser().resolve()).convert("L")
        if mask.size != source_image.size:
            raise RuntimeError(
                f"{source_path.name}: --mask-file size {mask.size} does not match source size {source_image.size}"
            )
        source = "mask_file"
    elif args.mask_source == "production":
        mask = production_mask(source_path, args)
        source = "production_ctd"
    else:
        if reference_image is None:
            raise RuntimeError(f"{source_path.name}: --mask-source oracle requires a reference blank")
        mask = oracle_mask(source_image, reference_image, args)
        source = "oracle_diff"

    mask_path = page_dir / "mask.png"
    page_dir.mkdir(parents=True, exist_ok=True)
    mask.save(mask_path)
    return mask, source, mask_path


def to_openai_mask(mask):
    gray = mask.convert("L")
    rgba = Image.new("RGBA", gray.size, (255, 255, 255, 0))
    alpha = Image.fromarray(255 - np.array(gray, dtype=np.uint8), mode="L")
    rgba.putalpha(alpha)
    return rgba


def write_png_bytes(image):
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def load_image_bytes(data):
    return Image.open(BytesIO(data)).convert("RGB")


def parse_canvas_color(value):
    named = {
        "white": (255, 255, 255),
        "black": (0, 0, 0),
        "transparent": (255, 255, 255),
    }
    if value in named:
        return named[value]
    value = value.strip().lstrip("#")
    if len(value) != 6:
        raise ValueError(f"invalid --canvas-fill color: {value}")
    return tuple(int(value[index:index + 2], 16) for index in (0, 2, 4))


SUPPORTED_CANVASES = [(1024, 1024), (1536, 1024), (1024, 1536)]


def supported_canvas_for(size):
    width, height = size
    ratio = width / max(height, 1)

    def score(candidate):
        cw, ch = candidate
        if width > cw or height > ch:
            scale = max(width / cw, height / ch)
        else:
            scale = 1.0
        ratio_penalty = abs((cw / ch) - ratio)
        area_penalty = (cw * ch) / max(width * height, 1)
        return scale * 1000 + ratio_penalty * 10 + area_penalty

    return min(SUPPORTED_CANVASES, key=score)


def containing_supported_canvas_for(size):
    width, height = size
    candidates = [(cw, ch) for cw, ch in SUPPORTED_CANVASES if width <= cw and height <= ch]
    if not candidates:
        raise ValueError(
            f"{width}x{height} cannot be padded into a supported canvas; "
            "use a smaller crop or --request-canvas fit-supported"
        )
    ratio = width / max(height, 1)
    return min(candidates, key=lambda item: ((item[0] * item[1]), abs((item[0] / item[1]) - ratio)))


def resolve_request_canvas(size, args):
    if args.request_canvas == "crop":
        return size, "crop"
    if args.request_canvas == "pad-supported":
        return containing_supported_canvas_for(size), "pad"
    if args.request_canvas == "fit-supported":
        return supported_canvas_for(size), "fit"
    width, height = args.request_canvas.split("x")
    canvas_size = (int(width), int(height))
    mode = "pad" if size[0] <= canvas_size[0] and size[1] <= canvas_size[1] else "fit"
    return canvas_size, mode


def fit_image_to_canvas(image, mask, args):
    crop_size = image.size
    canvas_size, mode = resolve_request_canvas(crop_size, args)
    if canvas_size == crop_size:
        return image, mask, {"mode": "crop", "crop_size": list(crop_size), "canvas_size": list(canvas_size)}

    cw, ch = canvas_size
    iw, ih = crop_size
    if mode == "pad":
        offset = ((cw - iw) // 2, (ch - ih) // 2)
        canvas = Image.new("RGB", canvas_size, parse_canvas_color(args.canvas_fill))
        mask_canvas = Image.new("L", canvas_size, 0)
        canvas.paste(image, offset)
        mask_canvas.paste(mask, offset)
        return canvas, mask_canvas, {
            "mode": "pad-supported",
            "crop_size": list(crop_size),
            "canvas_size": list(canvas_size),
            "fitted_size": list(crop_size),
            "offset": list(offset),
            "scale": 1.0,
        }

    scale = min(cw / iw, ch / ih)
    fitted_size = (max(1, round(iw * scale)), max(1, round(ih * scale)))
    offset = ((cw - fitted_size[0]) // 2, (ch - fitted_size[1]) // 2)
    canvas = Image.new("RGB", canvas_size, parse_canvas_color(args.canvas_fill))
    mask_canvas = Image.new("L", canvas_size, 0)
    fitted_image = image.resize(fitted_size, Image.Resampling.LANCZOS)
    fitted_mask = mask.resize(fitted_size, Image.Resampling.NEAREST)
    canvas.paste(fitted_image, offset)
    mask_canvas.paste(fitted_mask, offset)
    return canvas, mask_canvas, {
        "mode": "fit-supported",
        "crop_size": list(crop_size),
        "canvas_size": list(canvas_size),
        "fitted_size": list(fitted_size),
        "offset": list(offset),
        "scale": scale,
    }


def recover_canvas_crop(output, fit_info):
    if fit_info["mode"] == "crop":
        return output
    output = output.resize(tuple(fit_info["canvas_size"]), Image.Resampling.LANCZOS)
    x, y = fit_info["offset"]
    w, h = fit_info["fitted_size"]
    restored = output.crop((x, y, x + w, y + h))
    if fit_info["mode"] == "pad-supported":
        return restored
    return restored.resize(tuple(fit_info["crop_size"]), Image.Resampling.LANCZOS)


def image_to_base64(image):
    return base64.b64encode(write_png_bytes(image.convert("RGB"))).decode("ascii")


def mask_to_bfl_base64(mask):
    return base64.b64encode(write_png_bytes(mask.convert("L"))).decode("ascii")


def stable_seed(base_seed, label):
    digest = hashlib.sha256(f"{base_seed}:{label}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % 2_147_483_647


def json_request(url, payload, headers, timeout=600):
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {body}") from exc


def get_json(url, headers, timeout=600):
    request = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {body}") from exc


def download_image(url):
    request = urllib.request.Request(url, headers={"User-Agent": "magirepo-localize/1.0"})
    with urllib.request.urlopen(request, timeout=600) as response:
        return load_image_bytes(response.read())


def multipart_body(fields, files):
    boundary = f"----codex-openai-edit-{uuid.uuid4().hex}"
    chunks = []
    for key, value in fields.items():
        chunks.append(f"--{boundary}\r\n".encode())
        chunks.append(f'Content-Disposition: form-data; name="{key}"\r\n\r\n'.encode())
        chunks.append(str(value).encode())
        chunks.append(b"\r\n")
    for key, filename, data, content_type in files:
        chunks.append(f"--{boundary}\r\n".encode())
        chunks.append(
            f'Content-Disposition: form-data; name="{key}"; filename="{filename}"\r\n'.encode()
        )
        chunks.append(f"Content-Type: {content_type}\r\n\r\n".encode())
        chunks.append(data)
        chunks.append(b"\r\n")
    chunks.append(f"--{boundary}--\r\n".encode())
    return boundary, b"".join(chunks)


def call_openai_edit(input_image, mask_image, prompt, args):
    api_key = os.environ.get(args.api_key_env)
    if not api_key:
        raise RuntimeError(f"missing ${args.api_key_env}; set it before running without --dry-run")

    size = args.size
    if size == "match-input":
        size = f"{input_image.width}x{input_image.height}"

    fields = {
        "model": args.model,
        "prompt": prompt,
        "size": size,
        "quality": args.quality,
        "output_format": args.output_format,
        "n": "1",
    }
    files = [
        ("image[]", "image.png", write_png_bytes(input_image.convert("RGB")), "image/png"),
        ("mask", "mask.png", write_png_bytes(to_openai_mask(mask_image)), "image/png"),
    ]
    boundary, body = multipart_body(fields, files)
    request = urllib.request.Request(
        f"{args.openai_base_url.rstrip('/')}/images/edits",
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": f"multipart/form-data; boundary={boundary}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=600) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"OpenAI edit failed: HTTP {exc.code}: {body}") from exc

    encoded = payload["data"][0]["b64_json"]
    raw = load_image_bytes(base64.b64decode(encoded))
    return raw, {
        "provider": "openai",
        "created": payload.get("created"),
        "model": args.model,
        "size": size,
        "quality": args.quality,
        "output_format": args.output_format,
    }


def call_bfl_fill(input_image, mask_image, prompt, args, run_label):
    api_key = os.environ.get(args.bfl_api_key_env)
    if not api_key:
        raise RuntimeError(f"missing ${args.bfl_api_key_env}; set it before running without --dry-run")

    seed = stable_seed(args.seed, run_label)
    payload = {
        "prompt": prompt,
        "image": image_to_base64(input_image),
        "mask": mask_to_bfl_base64(mask_image),
        "steps": args.bfl_steps,
        "prompt_upsampling": args.bfl_prompt_upsampling,
        "seed": seed,
        "guidance": args.bfl_guidance,
        "output_format": args.output_format,
        "safety_tolerance": args.bfl_safety_tolerance,
    }
    headers = {"x-key": api_key}
    try:
        created = json_request(args.bfl_endpoint, payload, headers)
    except RuntimeError as exc:
        raise RuntimeError(f"BFL fill request failed: {exc}") from exc

    polling_url = created.get("polling_url")
    if not polling_url:
        raise RuntimeError(f"BFL response did not include polling_url: {created}")

    started = time.time()
    polls = []
    while True:
        if time.time() - started > args.poll_timeout:
            raise RuntimeError(f"BFL polling timed out after {args.poll_timeout}s: {created}")
        time.sleep(args.poll_interval)
        try:
            status_payload = get_json(polling_url, {"accept": "application/json", "x-key": api_key})
        except RuntimeError as exc:
            raise RuntimeError(f"BFL polling failed: {exc}") from exc
        status = status_payload.get("status")
        polls.append({"status": status, "elapsed_s": round(time.time() - started, 3)})
        if status == "Ready":
            result = status_payload.get("result") or {}
            sample_url = result.get("sample")
            if not sample_url:
                raise RuntimeError(f"BFL ready response did not include result.sample: {status_payload}")
            raw = download_image(sample_url)
            return raw, {
                "provider": "bfl",
                "model": args.model,
                "endpoint": args.bfl_endpoint,
                "request_id": created.get("id"),
                "polling_url": polling_url,
                "seed": seed,
                "steps": args.bfl_steps,
                "guidance": args.bfl_guidance,
                "prompt_upsampling": args.bfl_prompt_upsampling,
                "safety_tolerance": args.bfl_safety_tolerance,
                "output_format": args.output_format,
                "polls": polls,
            }
        if status in {"Error", "Failed"}:
            raise RuntimeError(f"BFL generation failed: {status_payload}")


def call_provider_edit(input_image, mask_image, prompt, args, run_label):
    if args.provider == "openai":
        return call_openai_edit(input_image, mask_image, prompt, args)
    return call_bfl_fill(input_image, mask_image, prompt, args, run_label)


def alpha_from_mask(mask, radius):
    binary = np.array(mask.convert("L"), dtype=np.float32) / 255.0
    if radius <= 0:
        return binary
    blurred = np.array(mask.convert("L").filter(ImageFilter.GaussianBlur(radius)), dtype=np.float32) / 255.0
    return np.minimum(blurred, binary)


def composite_edit(source_image, edit_image, mask, feather_radius):
    if edit_image.size != source_image.size:
        edit_image = edit_image.resize(source_image.size, Image.Resampling.LANCZOS)
    source = image_to_array(source_image).astype(np.float32)
    edited = image_to_array(edit_image).astype(np.float32)
    alpha = alpha_from_mask(mask, feather_radius)[:, :, None]
    composited = source * (1.0 - alpha) + edited * alpha
    result = Image.fromarray(np.clip(np.round(composited), 0, 255).astype(np.uint8), mode="RGB")
    return result


def save_diff(path, left, right):
    diff = np.abs(image_to_array(left).astype(np.int16) - image_to_array(right).astype(np.int16))
    Image.fromarray(np.clip(diff, 0, 255).astype(np.uint8), mode="RGB").save(path)
    return diff


def diff_metrics(left, right, mask=None):
    diff = np.abs(image_to_array(left).astype(np.int16) - image_to_array(right).astype(np.int16))
    if mask is not None:
        selected = mask_to_array(mask)
        if selected.any():
            diff = diff[selected]
        else:
            diff = diff.reshape((-1, 3))[:0]
    if diff.size == 0:
        return {"mae": 0.0, "rms": 0.0, "changed_gt_12_pct": 0.0}
    changed = np.any(diff > 12, axis=-1)
    return {
        "mae": float(diff.mean()),
        "rms": float(np.sqrt(np.mean(diff.astype(np.float32) ** 2))),
        "changed_gt_12_pct": float(changed.mean() * 100),
    }


def mask_outside_diff(source_image, result_image, mask):
    source = image_to_array(source_image).astype(np.int16)
    result = image_to_array(result_image).astype(np.int16)
    outside = ~mask_to_array(mask)
    if not outside.any():
        return {"max_abs": 0, "changed_pixels": 0}
    diff = np.abs(source - result).max(axis=2)
    outside_diff = diff[outside]
    return {
        "max_abs": int(outside_diff.max()),
        "changed_pixels": int(np.count_nonzero(outside_diff)),
    }


def mask_bbox(mask):
    arr = mask_to_array(mask)
    ys, xs = np.where(arr)
    if len(xs) == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def bbox_intersection(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def pad_bbox(bbox, pad, size):
    width, height = size
    return [
        max(bbox[0] - pad, 0),
        max(bbox[1] - pad, 0),
        min(bbox[2] + pad, width),
        min(bbox[3] + pad, height),
    ]


def crop_image(image, bbox):
    return image.crop(tuple(bbox))


def panel_boxes(source_image, args):
    try:
        from scripts.segment_manga_panels import parse_args as _unused_parse_args
        from scripts.segment_manga_panels import split_panels
    except Exception:
        return [{"index": 1, "bbox": [0, 0, source_image.width, source_image.height]}]

    class PanelArgs:
        white_threshold = 245
        gutter_white_ratio = 0.92
        vertical_gutter_white_ratio = 0.8
        min_gutter_size = 5
        min_panel_width = 80
        min_panel_height = 80
        panel_pad = args.panel_pad
        reading_order = "rtl"

    panels = split_panels(image_to_array(source_image), PanelArgs)
    rows = []
    for index, panel in enumerate(panels, start=1):
        bbox = pad_bbox(panel["bbox"], args.panel_pad, source_image.size)
        rows.append({"index": index, "bbox": bbox, "detected_bbox": panel["bbox"]})
    return rows or [{"index": 1, "bbox": [0, 0, source_image.width, source_image.height]}]


def render_placeholder(path, size, label):
    image = Image.new("RGB", size, (245, 245, 245))
    draw = ImageDraw.Draw(image)
    draw.rectangle([0, 0, size[0] - 1, size[1] - 1], outline=(170, 170, 170), width=2)
    draw.text((12, 12), label, fill=(40, 40, 40))
    image.save(path)
    return image


def run_whole_page(source_image, mask, page_dir, args):
    whole_dir = page_dir / "whole_page"
    whole_dir.mkdir(parents=True, exist_ok=True)
    save_rgb(whole_dir / "input.png", source_image)
    mask.save(whole_dir / "mask.png")
    to_openai_mask(mask).save(whole_dir / "mask_alpha.png")
    request_image, request_mask, fit_info = fit_image_to_canvas(source_image, mask, args)
    save_rgb(whole_dir / "request_image.png", request_image)
    request_mask.save(whole_dir / "request_mask.png")
    to_openai_mask(request_mask).save(whole_dir / "request_mask_alpha.png")

    if args.dry_run:
        raw = render_placeholder(
            whole_dir / "raw_edit.png",
            request_image.size,
            f"dry-run: no {args.provider} API call",
        )
        response = {"dry_run": True}
    else:
        try:
            raw, response = call_provider_edit(request_image, request_mask, args.prompt, args, str(whole_dir))
            save_rgb(whole_dir / "raw_edit.png", raw)
        except Exception as exc:
            raw = render_placeholder(
                whole_dir / "raw_edit.png",
                request_image.size,
                f"{args.provider} error: {str(exc)[:180]}",
            )
            response = {"provider": args.provider, "error": str(exc)}

    recovered = recover_canvas_crop(raw, fit_info)
    save_rgb(whole_dir / "raw_recovered.png", recovered)
    composited = composite_edit(source_image, recovered, mask, args.feather_radius)
    save_rgb(whole_dir / "composited.png", composited)
    return composited, {
        "dir": str(whole_dir),
        "raw_size": list(raw.size),
        "fit": fit_info,
        "response": response,
    }


def run_crop_mode(source_image, mask, source_name, page_dir, args):
    crop_dir = page_dir / "crop"
    crops_dir = crop_dir / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)

    result = source_image.copy()
    rows = []
    panels = panel_boxes(source_image, args)
    full_mask_bbox = mask_bbox(mask)
    if full_mask_bbox is None:
        save_rgb(crop_dir / "composited.png", result)
        return result, {"dir": str(crop_dir), "crops": rows}

    for panel in panels:
        if args.crop_panel_indexes and panel["index"] not in args.crop_panel_indexes:
            continue
        intersection = bbox_intersection(panel["bbox"], full_mask_bbox)
        if intersection is None:
            continue
        panel_mask = mask.crop(tuple(panel["bbox"]))
        local_bbox = mask_bbox(panel_mask)
        if local_bbox is None:
            continue
        if args.crop_scope == "panel":
            crop_bbox = panel["bbox"]
        else:
            crop_bbox = [
                local_bbox[0] + panel["bbox"][0],
                local_bbox[1] + panel["bbox"][1],
                local_bbox[2] + panel["bbox"][0],
                local_bbox[3] + panel["bbox"][1],
            ]
            crop_bbox = pad_bbox(crop_bbox, args.crop_pad, source_image.size)
            clipped = bbox_intersection(crop_bbox, panel["bbox"])
            if clipped is None:
                continue
            crop_bbox = clipped
        crop_mask = crop_image(mask, crop_bbox)
        if np.count_nonzero(mask_to_array(crop_mask)) < args.min_mask_area:
            continue

        crop_input = crop_image(source_image, crop_bbox)
        item_dir = crops_dir / f"crop_{panel['index']:02d}"
        item_dir.mkdir(parents=True, exist_ok=True)
        save_rgb(item_dir / "input.png", crop_input)
        crop_mask.save(item_dir / "mask.png")
        to_openai_mask(crop_mask).save(item_dir / "mask_alpha.png")
        request_image, request_mask, fit_info = fit_image_to_canvas(crop_input, crop_mask, args)
        save_rgb(item_dir / "request_image.png", request_image)
        request_mask.save(item_dir / "request_mask.png")
        to_openai_mask(request_mask).save(item_dir / "request_mask_alpha.png")

        if args.dry_run:
            raw = render_placeholder(
                item_dir / "raw_edit.png",
                request_image.size,
                f"dry-run: no {args.provider} API call",
            )
            response = {"dry_run": True}
        else:
            try:
                raw, response = call_provider_edit(request_image, request_mask, args.prompt, args, str(item_dir))
                save_rgb(item_dir / "raw_edit.png", raw)
            except Exception as exc:
                raw = render_placeholder(
                    item_dir / "raw_edit.png",
                    request_image.size,
                    f"{args.provider} error: {str(exc)[:180]}",
                )
                response = {"provider": args.provider, "error": str(exc)}

        recovered = recover_canvas_crop(raw, fit_info)
        save_rgb(item_dir / "raw_recovered.png", recovered)
        crop_result = composite_edit(crop_input, recovered, crop_mask, args.feather_radius)
        save_rgb(item_dir / "composited.png", crop_result)
        result.paste(crop_result, tuple(crop_bbox[:2]))
        rows.append(
            {
                "panel_index": panel["index"],
                "bbox": crop_bbox,
                "crop_scope": args.crop_scope,
                "input_size": list(crop_input.size),
                "raw_size": list(raw.size),
                "fit": fit_info,
                "response": response,
            }
        )

    save_rgb(crop_dir / "composited.png", result)
    return result, {"dir": str(crop_dir), "crops": rows}


def write_page_metrics(page_dir, source_image, reference_image, mask, results, args):
    metrics = {}
    for name, result in results.items():
        item = {
            "outside_source_diff": mask_outside_diff(source_image, result, mask),
            "vs_source_all": diff_metrics(source_image, result),
        }
        save_diff(page_dir / name / "diff_vs_source.png", result, source_image)
        if reference_image is not None:
            diff_path = page_dir / name / "diff_vs_reference.png"
            save_diff(diff_path, result, reference_image)
            item["vs_reference_all"] = diff_metrics(reference_image, result)
            item["vs_reference_masked"] = diff_metrics(reference_image, result, mask)
        metrics[name] = item
    return metrics


def write_contact_sheet(rows, output_root):
    columns = ["source", "reference", "whole_page", "crop", "source_diff"]
    thumb_w = 220
    label_h = 24
    cell_h = 340
    sheet = Image.new("RGB", (thumb_w * len(columns), cell_h * (len(rows) + 1)), "white")
    draw = ImageDraw.Draw(sheet)
    for column, label in enumerate(columns):
        draw.text((column * thumb_w + 8, 6), label, fill=(0, 0, 0))

    for row_index, row in enumerate(rows, start=1):
        y0 = row_index * cell_h
        draw.text((8, y0 + 4), row["name"], fill=(0, 0, 0))
        paths = {
            "source": row.get("source"),
            "reference": row.get("reference"),
            "whole_page": row.get("whole_page"),
            "crop": row.get("crop"),
            "source_diff": row.get("source_diff"),
        }
        for column, key in enumerate(columns):
            path = paths[key]
            if not path or not Path(path).exists():
                continue
            image = Image.open(path).convert("RGB")
            image.thumbnail((thumb_w - 12, cell_h - label_h - 12), Image.Resampling.LANCZOS)
            x = column * thumb_w + (thumb_w - image.width) // 2
            sheet.paste(image, (x, y0 + label_h + 6))

    contact_path = output_root / "contact_sheet.png"
    output_root.mkdir(parents=True, exist_ok=True)
    sheet.save(contact_path)
    return contact_path


def relative_path(path, root):
    if not path:
        return None
    return os.path.relpath(Path(path).resolve(), root.resolve()).replace(os.sep, "/")


def metric_text(metrics):
    if not metrics:
        return ""
    outside = metrics.get("outside_source_diff") or {}
    source = metrics.get("vs_source_all") or {}
    ref = metrics.get("vs_reference_masked") or metrics.get("vs_reference_all") or {}
    return (
        f"outside max {outside.get('max_abs', 'n/a')}, "
        f"outside changed {outside.get('changed_pixels', 'n/a')}, "
        f"source MAE {source.get('mae', 0):.2f}, "
        f"source changed {source.get('changed_gt_12_pct', 0):.2f}%, "
        f"masked MAE {ref.get('mae', 0):.2f}, "
        f"masked changed {ref.get('changed_gt_12_pct', 0):.2f}%"
    )


def image_cell(path, label, output_root):
    if not path or not Path(path).exists():
        return '<td class="missing">missing</td>'
    rel = relative_path(path, output_root)
    return (
        f'<td><a href="{escape(rel)}" target="_blank">'
        f'<img src="{escape(rel)}" alt="{escape(label)}"></a>'
        f'<div class="caption">{escape(label)}</div></td>'
    )


def write_html_report(rows, output_root):
    sections = []
    for row in rows:
        manifest_path = Path(row["manifest"])
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        page_dir = manifest_path.parent
        columns = [
            ("source", row.get("source"), "source"),
            ("reference", row.get("reference"), "reference blank"),
            ("mask", str(page_dir / "mask.png"), "mask"),
            ("whole_page_raw", str(page_dir / "whole_page" / "raw_edit.png"), "whole raw"),
            ("whole_page", row.get("whole_page"), "whole composite"),
            ("whole_source_diff", str(page_dir / "whole_page" / "diff_vs_source.png"), "whole diff vs source"),
            ("whole_ref_diff", str(page_dir / "whole_page" / "diff_vs_reference.png"), "whole diff vs blank"),
        ]
        if "crop" in row.get("modes", []):
            columns.extend(
                [
                    ("crop", row.get("crop"), "crop composite"),
                    ("crop_source_diff", str(page_dir / "crop" / "diff_vs_source.png"), "crop diff vs source"),
                    ("crop_ref_diff", str(page_dir / "crop" / "diff_vs_reference.png"), "crop diff vs blank"),
                ]
            )
        cells = "\n".join(image_cell(path, label, output_root) for _, path, label in columns)
        metrics = []
        for run_name, run_metrics in manifest.get("metrics", {}).items():
            metrics.append(f"<li><strong>{escape(run_name)}</strong>: {escape(metric_text(run_metrics))}</li>")
        errors = []
        for run_name, run_info in manifest.get("runs", {}).items():
            response = run_info.get("response") or {}
            if "error" in response:
                errors.append(
                    f"<li><strong>{escape(run_name)}</strong>: "
                    f"{escape(response['error'])}</li>"
                )
            for crop in run_info.get("crops", []):
                crop_response = crop.get("response") or {}
                if "error" in crop_response:
                    errors.append(
                        f"<li><strong>{escape(run_name)} crop {crop.get('panel_index')}</strong>: "
                        f"{escape(crop_response['error'])}</li>"
                    )
        error_block = f"<ul class=\"errors\">{''.join(errors)}</ul>" if errors else ""
        sections.append(
            f"""
            <section>
              <h2>{escape(row['name'])}</h2>
              <p>
                provider: <strong>{escape(manifest.get('provider', ''))}</strong>,
                mask: <strong>{escape(manifest.get('mask_source', ''))}</strong>,
                coverage: <strong>{manifest.get('mask_coverage_pct', 0):.2f}%</strong>,
                dry-run: <strong>{str(manifest.get('dry_run'))}</strong>
              </p>
              {error_block}
              <ul class="metrics">{''.join(metrics)}</ul>
              <table><tr>{cells}</tr></table>
            </section>
            """
        )

    html = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Inpaint comparison report</title>
  <style>
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      margin: 24px;
      color: #1b1b1b;
      background: #f7f7f4;
    }}
    h1 {{ margin-bottom: 4px; }}
    section {{
      margin: 28px 0 40px;
      padding-top: 12px;
      border-top: 1px solid #ccc;
    }}
    table {{
      border-collapse: separate;
      border-spacing: 12px;
      width: max-content;
      max-width: 100%;
      overflow-x: auto;
      display: block;
    }}
    td {{
      vertical-align: top;
      background: #fff;
      border: 1px solid #ddd;
      padding: 8px;
      min-width: 260px;
    }}
    img {{
      width: 260px;
      max-height: 520px;
      object-fit: contain;
      display: block;
      background: #fff;
    }}
    .caption {{
      margin-top: 6px;
      font-size: 13px;
      color: #555;
    }}
    .metrics {{
      margin: 8px 0 12px;
      padding-left: 20px;
      font-size: 14px;
    }}
    .errors {{
      margin: 8px 0 12px;
      padding: 8px 8px 8px 28px;
      background: #fff0f0;
      border: 1px solid #e0a0a0;
      font-size: 14px;
      color: #7a1111;
    }}
    .missing {{
      color: #888;
      font-style: italic;
    }}
  </style>
</head>
<body>
  <h1>Inpaint comparison report</h1>
  <p>Click any image to open the full-resolution file.</p>
  {''.join(sections)}
</body>
</html>
"""
    report_path = output_root / "report.html"
    report_path.write_text(html, encoding="utf-8")
    return report_path


def process_page(source_path, args):
    output_root = Path(args.output_root).expanduser().resolve()
    page_dir = output_root / source_path.stem
    page_dir.mkdir(parents=True, exist_ok=True)

    source_image = load_rgb(source_path)
    reference_path = reference_path_for(source_path, args)
    reference_image = load_rgb(reference_path) if reference_path else None
    mask, mask_source, mask_path = build_mask(source_path, source_image, reference_image, page_dir, args)
    mask_area = int(np.count_nonzero(mask_to_array(mask)))

    modes = []
    if args.mode in {"whole-page", "both"}:
        modes.append("whole_page")
    if args.mode in {"crop", "both"} and source_path.stem in {Path(item).stem for item in args.crop_pages}:
        modes.append("crop")

    results = {}
    run_info = {}
    if "whole_page" in modes:
        result, info = run_whole_page(source_image, mask, page_dir, args)
        results["whole_page"] = result
        run_info["whole_page"] = info
    if "crop" in modes:
        result, info = run_crop_mode(source_image, mask, source_path.name, page_dir, args)
        results["crop"] = result
        run_info["crop"] = info

    metrics = write_page_metrics(page_dir, source_image, reference_image, mask, results, args)
    if args.write_blanks and not args.dry_run and "whole_page" in results:
        target = Path("resources/blanks").resolve() / source_path.name
        save_rgb(target, results["whole_page"])

    manifest = {
        "source": str(source_path),
        "reference_blank": str(reference_path) if reference_path else None,
        "output_dir": str(page_dir),
        "dry_run": args.dry_run,
        "provider": args.provider,
        "model": args.model,
        "mask_source": mask_source,
        "mask_path": str(mask_path),
        "mask_area": mask_area,
        "mask_coverage_pct": mask_area / (source_image.width * source_image.height) * 100,
        "prompt": args.prompt,
        "request": {
            "provider": args.provider,
            "model": args.model,
            "size": args.size,
            "quality": args.quality,
            "output_format": args.output_format,
            "request_canvas": args.request_canvas,
            "canvas_fill": args.canvas_fill,
            "crop_scope": args.crop_scope,
            "bfl_endpoint": args.bfl_endpoint,
            "bfl_steps": args.bfl_steps,
            "bfl_guidance": args.bfl_guidance,
            "bfl_safety_tolerance": args.bfl_safety_tolerance,
            "bfl_prompt_upsampling": args.bfl_prompt_upsampling,
        },
        "runs": run_info,
        "metrics": metrics,
        "text_residual_check": {"status": "not_run"},
        "created_at": int(time.time()),
    }
    (page_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return {
        "name": source_path.name,
        "source": str(source_path),
        "reference": str(reference_path) if reference_path else None,
        "whole_page": str(page_dir / "whole_page" / "composited.png"),
        "crop": str(page_dir / "crop" / "composited.png"),
        "source_diff": str(page_dir / "whole_page" / "diff_vs_source.png"),
        "reference_diff": str(page_dir / "whole_page" / "diff_vs_reference.png"),
        "manifest": str(page_dir / "manifest.json"),
        "mask_coverage_pct": manifest["mask_coverage_pct"],
        "modes": modes,
    }


def main():
    args = parse_args()
    output_root = Path(args.output_root).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for source_path in find_inputs(args):
        row = process_page(source_path, args)
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False))

    if not rows:
        raise SystemExit("no input images found")

    contact_path = write_contact_sheet(rows, output_root)
    report_path = write_html_report(rows, output_root)
    summary = {
        "rows": rows,
        "contact_sheet": str(contact_path),
        "html_report": str(report_path),
        "dry_run": args.dry_run,
        "provider": args.provider,
        "mode": args.mode,
        "mask_source": args.mask_source,
    }
    (output_root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
