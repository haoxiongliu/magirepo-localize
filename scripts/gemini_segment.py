import argparse
import base64
import io
import json
import os
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model", default="gemini-3-flash-preview")
    parser.add_argument("--api-key-env", default="GEMINI_API_KEY")
    parser.add_argument("--max-side", type=int, default=1024)
    parser.add_argument("--threshold", type=int, default=127)
    return parser.parse_args()


def parse_json_text(text):
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        while lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return json.loads(text)


def resize_for_model(image, max_side):
    from PIL import Image

    pil = Image.fromarray(image)
    pil.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return pil


def request_masks(image, prompt, model, api_key):
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    config = types.GenerateContentConfig(
        thinking_config=types.ThinkingConfig(thinking_budget=0),
        response_mime_type="application/json",
    )
    response = client.models.generate_content(
        model=model,
        contents=[prompt, image],
        config=config,
    )
    return response.text


def decode_item_mask(item, image_shape, threshold):
    import numpy as np
    from PIL import Image

    box = item["box_2d"]
    y0, x0, y1, x1 = [int(round(v)) for v in box]
    height, width = image_shape[:2]
    xa = max(int(round(x0 / 1000 * width)), 0)
    ya = max(int(round(y0 / 1000 * height)), 0)
    xb = min(int(round(x1 / 1000 * width)), width)
    yb = min(int(round(y1 / 1000 * height)), height)
    if xb <= xa or yb <= ya:
        return None, [xa, ya, xb, yb]

    raw = base64.b64decode(item["mask"])
    mask = Image.open(io.BytesIO(raw)).convert("L")
    mask = mask.resize((xb - xa, yb - ya), Image.Resampling.BILINEAR)
    mask = np.array(mask)
    binary = np.zeros((height, width), dtype=np.uint8)
    binary[ya:yb, xa:xb] = np.where(mask >= threshold, 255, 0).astype(np.uint8)
    return binary, [xa, ya, xb, yb]


def save_overlay(path, image, items):
    import cv2
    import numpy as np

    overlay = image.copy()
    for item in items:
        mask = item["binary_mask"]
        box = item["pixel_box"]
        if mask is not None:
            color = np.zeros_like(overlay)
            color[:, :, 2] = mask
            overlay = cv2.addWeighted(overlay, 1.0, color, 0.2, 0)
        xa, ya, xb, yb = box
        cv2.rectangle(overlay, (xa, ya), (xb, yb), (255, 64, 64), 2, cv2.LINE_AA)
        cv2.putText(
            overlay,
            item.get("label", "item"),
            (xa, max(ya - 4, 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 64, 64),
            2,
            cv2.LINE_AA,
        )
    cv2.imwrite(str(path), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))


def main():
    args = parse_args()
    import cv2
    import numpy as np
    from PIL import Image

    image_path = Path(args.image).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    api_key = os.environ.get(args.api_key_env)
    if not api_key:
        raise SystemExit(f"missing API key in ${args.api_key_env}")

    image = np.array(Image.open(image_path).convert("RGB"))
    resized = resize_for_model(image, args.max_side)
    text = request_masks(resized, args.prompt, args.model, api_key)
    items = parse_json_text(text)

    rendered = []
    serializable_items = []
    combined = np.zeros(image.shape[:2], dtype=np.uint8)
    for index, item in enumerate(items):
        binary_mask, pixel_box = decode_item_mask(item, image.shape, args.threshold)
        mask_path = None
        if binary_mask is not None:
            combined = np.maximum(combined, binary_mask)
            mask_path = output_dir / f"mask_{index:03d}.png"
            cv2.imwrite(str(mask_path), binary_mask)
        rendered.append(
            {
                **item,
                "pixel_box": pixel_box,
                "binary_mask": binary_mask,
            }
        )
        serializable_items.append(
            {
                **item,
                "pixel_box": pixel_box,
                "mask_path": str(mask_path) if mask_path else None,
            }
        )

    cv2.imwrite(str(output_dir / "combined_mask.png"), combined)
    save_overlay(output_dir / "overlay.png", image, rendered)
    (output_dir / "response.txt").write_text(text, encoding="utf-8")
    (output_dir / "response.json").write_text(
        json.dumps(serializable_items, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    summary = {
        "image": str(image_path),
        "model": args.model,
        "items": len(rendered),
        "threshold": args.threshold,
    }
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
