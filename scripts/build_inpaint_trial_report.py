import argparse
import json
import os
from html import escape
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--title", default="Inpaint trials")
    parser.add_argument("--trial", action="append", default=[], help="label=directory")
    return parser.parse_args()


def rel(path, base):
    return os.path.relpath(path.resolve(), base.resolve()).replace(os.sep, "/")


def image_cell(label, path, report_dir):
    if not path.exists():
        return f"<td class=\"missing\"><div>{escape(label)}</div><p>missing</p></td>"
    href = escape(rel(path, report_dir))
    return (
        f"<td><a href=\"{href}\" target=\"_blank\">"
        f"<img src=\"{href}\" alt=\"{escape(label)}\"></a>"
        f"<div>{escape(label)}</div></td>"
    )


def main():
    args = parse_args()
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for item in args.trial:
        label, raw_dir = item.split("=", 1)
        trial_dir = Path(raw_dir).expanduser().resolve()
        manifest_path = trial_dir / "manifest.json"
        metrics = ""
        if manifest_path.exists():
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
            m = payload.get("metrics_vs_source", {})
            if m:
                metrics = (
                    f"MAE {m.get('mae', 0):.2f} / RMS {m.get('rms', 0):.2f} / "
                    f"changed&gt;12 {m.get('changed_gt12_pct', 0):.2f}%"
                )
        cells = [
            image_cell("source", trial_dir / "source.png", output.parent),
            image_cell("mask", trial_dir / "mask.png", output.parent),
            image_cell("raw", trial_dir / "raw.png", output.parent),
            image_cell("hard composite", trial_dir / "composited.png", output.parent),
            image_cell("diff vs source x4", trial_dir / "diff_vs_source.png", output.parent),
        ]
        rows.append(
            f"<section><h2>{escape(label)}</h2><p>{metrics}</p>"
            f"<table><tr>{''.join(cells)}</tr></table></section>"
        )

    html = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>{escape(args.title)}</title>
  <style>
    body {{ margin: 24px; font-family: system-ui, sans-serif; background: #f5f5f1; color: #222; }}
    h1 {{ margin: 0 0 18px; font-size: 24px; }}
    h2 {{ margin: 28px 0 6px; font-size: 18px; }}
    p {{ margin: 0 0 10px; color: #555; }}
    table {{ border-spacing: 10px; }}
    td {{ width: 360px; vertical-align: top; background: white; border: 1px solid #d8d8d8; padding: 8px; }}
    img {{ display: block; width: 360px; height: 250px; object-fit: contain; background: #eee; }}
    td div {{ margin-top: 6px; font-size: 13px; color: #555; }}
    .missing {{ color: #999; }}
  </style>
</head>
<body>
  <h1>{escape(args.title)}</h1>
  {''.join(rows)}
</body>
</html>
"""
    output.write_text(html, encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
