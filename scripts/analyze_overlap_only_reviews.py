import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("roots", nargs="+")
    parser.add_argument("--output-jsonl")
    parser.add_argument("--fit-tree", action="store_true")
    parser.add_argument("--tree-depth", type=int, default=3)
    return parser.parse_args()


def luminance(rgb):
    return float(0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2])


def ring_stats(img, row):
    x1, y1, x2, y2 = row["bbox"]
    pad = max(int(row["font_size"] * 0.6), 6)
    xa = max(x1 - pad, 0)
    ya = max(y1 - pad, 0)
    xb = min(x2 + pad, img.shape[1])
    yb = min(y2 + pad, img.shape[0])
    crop = img[ya:yb, xa:xb]
    ring = np.ones(crop.shape[:2], dtype=bool)
    ring[(y1 - ya):(y2 - ya), (x1 - xa):(x2 - xa)] = False
    pixels = crop[ring]
    if pixels.size == 0:
        return {
            "ring_bright_ratio": 0.0,
            "ring_dark_ratio": 0.0,
            "ring_gray_std": 0.0,
            "ring_sat_mean": 0.0,
        }
    gray = np.dot(pixels, [0.299, 0.587, 0.114])
    sat = pixels.max(axis=1) - pixels.min(axis=1)
    return {
        "ring_bright_ratio": float((gray >= 245).mean()),
        "ring_dark_ratio": float((gray <= 30).mean()),
        "ring_gray_std": float(gray.std()),
        "ring_sat_mean": float(sat.mean()),
    }


def iter_manifests(roots):
    for root in roots:
        for path in Path(root).expanduser().resolve().rglob("manifest_vlm.json"):
            yield path


def collect_rows(roots):
    rows = []
    for manifest_path in iter_manifests(roots):
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        source_path = Path(payload["source"])
        image = np.array(Image.open(source_path).convert("RGB"))
        for row in payload["textlines"]:
            review = row.get("stage2_review")
            if not review:
                continue
            sample = {
                "manifest_path": str(manifest_path),
                "source": str(source_path),
                "index": row["index"],
                "text": row["text"],
                "text_len": len(row["text"]),
                "prob": float(row["prob"]),
                "font_size": float(row["font_size"]),
                "bbox_w": int(row["bbox"][2] - row["bbox"][0]),
                "bbox_h": int(row["bbox"][3] - row["bbox"][1]),
                "bbox_area": int((row["bbox"][2] - row["bbox"][0]) * (row["bbox"][3] - row["bbox"][1])),
                "aspect_ratio": float((row["bbox"][2] - row["bbox"][0]) / max((row["bbox"][3] - row["bbox"][1]), 1)),
                "bubble_overlap_ratio": float(row["bubble_overlap_ratio"]),
                "center_in_bubble": int(bool(row["center_in_bubble"])),
                "center_label_nonzero": int(bool(row["center_label"])),
                "stage1_class": row["class"],
                "final_class": row["final_class"],
                "review_inside_bubble": review["inside_bubble"],
                "review_confidence": float(review["confidence"]),
                "fg_luma": luminance(row["fg_rgb"]),
                "bg_luma": luminance(row["bg_rgb"]),
            }
            sample.update(ring_stats(image, row))
            rows.append(sample)
    return rows


def fit_tree(rows, depth):
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.metrics import classification_report
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.tree import DecisionTreeClassifier, export_text

    feature_names = [
        "text_len",
        "prob",
        "font_size",
        "bbox_w",
        "bbox_h",
        "bbox_area",
        "aspect_ratio",
        "bubble_overlap_ratio",
        "center_in_bubble",
        "center_label_nonzero",
        "fg_luma",
        "bg_luma",
        "ring_bright_ratio",
        "ring_dark_ratio",
        "ring_gray_std",
        "ring_sat_mean",
        "stage1_class",
    ]
    X = [{name: row[name] for name in feature_names} for row in rows]
    y = [1 if row["final_class"] == "outside" else 0 for row in rows]

    model = Pipeline(
        [
            ("prep", DictVectorizer(sparse=False)),
            ("tree", DecisionTreeClassifier(max_depth=depth, random_state=0, class_weight="balanced")),
        ]
    )
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    tree = model.named_steps["tree"]
    names = list(model.named_steps["prep"].get_feature_names_out())
    print(classification_report(y_test, preds, target_names=["bubble", "outside"], digits=3))
    print(export_text(tree, feature_names=names))


def main():
    args = parse_args()
    rows = collect_rows(args.roots)
    print(json.dumps({"samples": len(rows), "outside": sum(row["final_class"] == "outside" for row in rows)}, ensure_ascii=False))

    if args.output_jsonl:
        output_path = Path(args.output_jsonl).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    if args.fit_tree and rows:
        fit_tree(rows, args.tree_depth)


if __name__ == "__main__":
    main()
