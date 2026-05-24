import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources-dir", default="resources/sources")
    parser.add_argument("--blanks-dir", default="resources/blanks")
    parser.add_argument("--output-dir")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--max-side", type=int, default=1800)
    parser.add_argument("--min-matches", type=int, default=40)
    parser.add_argument("--ransac-threshold", type=float, default=4.0)
    return parser.parse_args()


def load_rgb(path):
    return np.array(Image.open(path).convert("RGB"))


def resize_for_match(image, max_side):
    height, width = image.shape[:2]
    scale = min(max_side / max(width, height), 1.0)
    if scale == 1.0:
        return image, 1.0
    size = (round(width * scale), round(height * scale))
    resized = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    return resized, scale


def edge_image(image):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    return cv2.Canny(gray, 80, 180)


def content_bbox(image):
    mask = np.any(image < 250, axis=2)
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    return np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], dtype=np.float64)


def bbox_transform(source, blank):
    source_box = content_bbox(source)
    blank_box = content_bbox(blank)
    if source_box is None or blank_box is None:
        return None, "no_content_bbox"
    sx = (source_box[2] - source_box[0]) / max(blank_box[2] - blank_box[0], 1)
    sy = (source_box[3] - source_box[1]) / max(blank_box[3] - blank_box[1], 1)
    tx = source_box[0] - sx * blank_box[0]
    ty = source_box[1] - sy * blank_box[1]
    matrix = np.array([[sx, 0.0, tx], [0.0, sy, ty]], dtype=np.float64)
    return matrix, "content_bbox"


def feature_transform(source, blank, args):
    source_small, source_scale = resize_for_match(source, args.max_side)
    blank_small, blank_scale = resize_for_match(blank, args.max_side)
    source_edges = edge_image(source_small)
    blank_edges = edge_image(blank_small)

    orb = cv2.ORB_create(
        nfeatures=12000,
        scaleFactor=1.08,
        nlevels=12,
        edgeThreshold=8,
        patchSize=31,
        fastThreshold=6,
    )
    source_kp, source_des = orb.detectAndCompute(source_edges, None)
    blank_kp, blank_des = orb.detectAndCompute(blank_edges, None)
    if source_des is None or blank_des is None:
        return None, {"method": "feature", "reason": "no_descriptors"}

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    matches = matcher.knnMatch(blank_des, source_des, k=2)
    good = []
    for pair in matches:
        if len(pair) < 2:
            continue
        match, next_match = pair
        if match.distance < 0.75 * next_match.distance:
            good.append(match)

    if len(good) < args.min_matches:
        return None, {"method": "feature", "reason": "few_matches", "matches": len(good)}

    blank_points = np.float32([blank_kp[match.queryIdx].pt for match in good])
    source_points = np.float32([source_kp[match.trainIdx].pt for match in good])
    estimate, inliers = cv2.estimateAffine2D(
        blank_points,
        source_points,
        method=cv2.RANSAC,
        ransacReprojThreshold=args.ransac_threshold,
        maxIters=5000,
        confidence=0.995,
        refineIters=30,
    )
    if estimate is None or inliers is None:
        return None, {"method": "feature", "reason": "ransac_failed", "matches": len(good)}

    inliers = inliers.ravel().astype(bool)
    if int(inliers.sum()) < args.min_matches:
        return None, {
            "method": "feature",
            "reason": "few_inliers",
            "matches": len(good),
            "inliers": int(inliers.sum()),
        }

    blank_fit = blank_points[inliers].astype(np.float64)
    source_fit = source_points[inliers].astype(np.float64)
    x_matrix = np.column_stack([blank_fit[:, 0], np.ones(len(blank_fit))])
    y_matrix = np.column_stack([blank_fit[:, 1], np.ones(len(blank_fit))])
    sx, tx = np.linalg.lstsq(x_matrix, source_fit[:, 0], rcond=None)[0]
    sy, ty = np.linalg.lstsq(y_matrix, source_fit[:, 1], rcond=None)[0]
    matrix = np.array(
        [
            [sx * blank_scale / source_scale, 0.0, tx / source_scale],
            [0.0, sy * blank_scale / source_scale, ty / source_scale],
        ],
        dtype=np.float64,
    )

    predicted = np.column_stack(
        [
            sx * blank_fit[:, 0] + tx,
            sy * blank_fit[:, 1] + ty,
        ]
    )
    residual = np.linalg.norm(predicted - source_fit, axis=1)
    info = {
        "method": "feature_axis_aligned",
        "matches": len(good),
        "inliers": int(inliers.sum()),
        "median_residual_px": float(np.median(residual) / source_scale),
        "p95_residual_px": float(np.percentile(residual, 95) / source_scale),
    }
    return matrix, info


def diff_metrics(source, blank):
    diff = np.abs(source.astype(np.int16) - blank.astype(np.int16))
    changed = np.any(diff > 12, axis=2)
    return {
        "mae": float(diff.mean()),
        "rms": float(np.sqrt(np.mean(diff.astype(np.float32) ** 2))),
        "changed_gt_12_pct": float(changed.mean() * 100),
    }


def image_pairs(sources_dir, blanks_dir):
    for source_path in sorted(sources_dir.iterdir()):
        if source_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        blank_path = blanks_dir / source_path.name
        if blank_path.exists():
            yield source_path, blank_path


def align_pair(source_path, blank_path, output_path, args):
    source = load_rgb(source_path)
    blank = load_rgb(blank_path)
    matrix, info = feature_transform(source, blank, args)
    if matrix is None:
        matrix, fallback = bbox_transform(source, blank)
        if matrix is None:
            raise RuntimeError(f"{source_path.name}: alignment failed: {info.get('reason')} / {fallback}")
        info = {"method": fallback, "feature_failure": info}

    height, width = source.shape[:2]
    aligned = cv2.warpAffine(
        blank,
        matrix,
        (width, height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(aligned).save(output_path)

    return {
        "name": source_path.name,
        "source": str(source_path),
        "blank": str(blank_path),
        "output": str(output_path),
        "matrix": [[float(value) for value in row] for row in matrix],
        "alignment": info,
        "before": diff_metrics(source, blank if blank.shape == source.shape else cv2.resize(blank, (width, height))),
        "after": diff_metrics(source, aligned),
    }


def main():
    args = parse_args()
    sources_dir = Path(args.sources_dir).expanduser().resolve()
    blanks_dir = Path(args.blanks_dir).expanduser().resolve()
    if args.overwrite:
        output_dir = blanks_dir
    elif args.output_dir:
        output_dir = Path(args.output_dir).expanduser().resolve()
    else:
        raise SystemExit("use --overwrite or --output-dir")

    rows = []
    for source_path, blank_path in image_pairs(sources_dir, blanks_dir):
        output_path = output_dir / blank_path.name
        row = align_pair(source_path, blank_path, output_path, args)
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False))

    if not rows:
        raise SystemExit("no matching source/blank pairs found")


if __name__ == "__main__":
    main()
