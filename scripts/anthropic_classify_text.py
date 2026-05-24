import argparse
import base64
import json
import os
import urllib.request
from pathlib import Path


DEFAULT_PROMPT = (
    'The red outline marks the target Japanese manga text. '
    'Return JSON only: {"inside_bubble": true|false, "category": "dialogue_bubble"|"caption_box"|"label_or_sign"|"sfx"|"other", "confidence": 0.0-1.0, "reason": "..."}. '
    'If the red outline is only one text column inside a larger rounded or tailed speech bubble, then inside_bubble must be true. '
    'Only answer false when the marked text itself belongs to a separate title box, caption strip, label, sign, UI panel, device screen, or sound effect container.'
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("images", nargs="+")
    parser.add_argument("--model", default="claude-sonnet-4-6")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--api-base-env", default="ANTHROPIC_BASE_URL")
    parser.add_argument("--api-key-env", default="ANTHROPIC_AUTH_TOKEN")
    parser.add_argument("--max-tokens", type=int, default=200)
    parser.add_argument("--output")
    return parser.parse_args()


def classify_image(image_path, prompt, model, max_tokens, api_base, api_key):
    payload = {
        "model": model,
        "max_tokens": max_tokens,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": base64.b64encode(Path(image_path).read_bytes()).decode(),
                        },
                    },
                    {"type": "text", "text": prompt},
                ],
            }
        ],
    }
    req = urllib.request.Request(
        api_base.rstrip("/") + "/v1/messages",
        data=json.dumps(payload).encode(),
        headers={
            "content-type": "application/json",
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
        },
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        body = json.loads(resp.read().decode())
    text = "".join(part.get("text", "") for part in body.get("content", []) if part.get("type") == "text")
    return {
        "image": str(Path(image_path).expanduser().resolve()),
        "model": model,
        "raw_text": text,
        "response": body,
    }


def main():
    args = parse_args()
    api_base = os.environ.get(args.api_base_env)
    api_key = os.environ.get(args.api_key_env)
    if not api_base:
        raise SystemExit(f"missing API base in ${args.api_base_env}")
    if not api_key:
        raise SystemExit(f"missing API key in ${args.api_key_env}")

    results = [
        classify_image(image, args.prompt, args.model, args.max_tokens, api_base, api_key)
        for image in args.images
    ]
    text = json.dumps(results, ensure_ascii=False, indent=2)
    if args.output:
        Path(args.output).expanduser().resolve().write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
