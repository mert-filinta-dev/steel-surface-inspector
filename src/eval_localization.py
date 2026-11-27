"""Score candidate defect boxes against YOLO-format ground-truth labels.

Expects the layout written by ``src.prepare_neu``: ``<data-dir>/<class>/<stem>.jpg``
with an optional ``<stem>.txt`` next to it holding ``cls cx cy w h`` rows in
normalised coordinates. Boxes are matched greedily by IoU.
"""

import argparse
import json
import re
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

import cv2
import numpy as np

from src.dataset import IMAGE_EXTS, IMG_SIZE
from src.features import Box, find_defect_boxes


def read_yolo_boxes(label_path: Path, width: int, height: int) -> List[Box]:
    boxes = []
    for line in label_path.read_text().splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        cx, cy, w, h = (float(v) for v in parts[1:])
        x0 = int(round((cx - w / 2) * width))
        y0 = int(round((cy - h / 2) * height))
        boxes.append((x0, y0, int(round(w * width)), int(round(h * height))))
    return boxes


def iou(a: Box, b: Box) -> float:
    ax1, ay1, ax2, ay2 = a[0], a[1], a[0] + a[2], a[1] + a[3]
    bx1, by1, bx2, by2 = b[0], b[1], b[0] + b[2], b[1] + b[3]
    iw = max(0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def match_boxes(
    preds: Sequence[Box], gts: Sequence[Box], thr: float
) -> Tuple[int, int, int]:
    """Greedy one-to-one matching. Returns (true positives, #preds, #gts)."""
    pairs = sorted(
        ((iou(p, g), i, j) for i, p in enumerate(preds) for j, g in enumerate(gts)),
        reverse=True,
    )
    used_p, used_g, tp = set(), set(), 0
    for score, i, j in pairs:
        if score < thr:
            break
        if i in used_p or j in used_g:
            continue
        used_p.add(i)
        used_g.add(j)
        tp += 1
    return tp, len(preds), len(gts)


def _in_split(path: Path, split: str) -> bool:
    nums = re.findall(r"\d+", path.stem)
    if not nums:
        return False
    return (int(nums[-1]) % 2 == 1) == (split == "odd")


def evaluate(
    data_dir: Path,
    detector: Callable[[np.ndarray], List[Box]] = find_defect_boxes,
    thr: float = 0.3,
    split: str = "all",
) -> Dict[str, Dict[str, float]]:
    """``split`` selects images by the trailing number in their name: ``odd``
    (the half the detector was tuned on), ``even`` (held out) or ``all``."""
    totals: Dict[str, np.ndarray] = {}
    for cls_dir in sorted(p for p in data_dir.iterdir() if p.is_dir()):
        acc = np.zeros(4)  # tp, n_pred, n_gt, images with >=1 match
        for img_path in sorted(cls_dir.iterdir()):
            label = img_path.with_suffix(".txt")
            if img_path.suffix.lower() not in IMAGE_EXTS or not label.is_file():
                continue
            if split != "all" and not _in_split(img_path, split):
                continue
            gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                continue
            h, w = gray.shape
            gts = read_yolo_boxes(label, w, h)
            if gray.shape[:2] != IMG_SIZE:
                sx, sy = IMG_SIZE[1] / w, IMG_SIZE[0] / h
                gray = cv2.resize(gray, IMG_SIZE, interpolation=cv2.INTER_AREA)
                gts = [
                    (int(x * sx), int(y * sy), int(bw * sx), int(bh * sy))
                    for x, y, bw, bh in gts
                ]
            tp, n_pred, n_gt = match_boxes(detector(gray), gts, thr)
            acc += (tp, n_pred, n_gt, tp > 0)
        if acc[2]:
            totals[cls_dir.name] = acc

    results = {}
    for name, (tp, n_pred, n_gt, hit_imgs) in {**totals, "all": sum(totals.values())}.items():
        precision = tp / n_pred if n_pred else 0.0
        recall = tp / n_gt if n_gt else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        results[name] = {
            "precision": round(float(precision), 4),
            "recall": round(float(recall), 4),
            "f1": round(float(f1), 4),
            "gt_boxes": int(n_gt),
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate defect box localization.")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--iou", type=float, default=0.3)
    parser.add_argument(
        "--split",
        choices=["all", "odd", "even"],
        default="all",
        help="odd = images used to tune the detector, even = held-out images",
    )
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    results = evaluate(args.data_dir, thr=args.iou, split=args.split)
    print(f"Box matching at IoU >= {args.iou} ({args.split} images)")
    print(f"{'class':<16} {'precision':>9} {'recall':>7} {'f1':>7} {'gt':>6}")
    for name, r in results.items():
        print(
            f"{name:<16} {r['precision']:>9.3f} {r['recall']:>7.3f} "
            f"{r['f1']:>7.3f} {r['gt_boxes']:>6}"
        )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
