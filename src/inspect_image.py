import argparse
import time
from pathlib import Path

import cv2
import joblib
import numpy as np

from src.dataset import IMAGE_EXTS, IMG_SIZE
from src.features import extract_features, find_defect_boxes


def inspect_single(img_path: Path, bundle: dict, save_dir: Path | None) -> None:
    gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        print(f"[skip] Could not read {img_path}")
        return

    resized = cv2.resize(gray, IMG_SIZE, interpolation=cv2.INTER_AREA)

    t0 = time.perf_counter()
    feats = extract_features(resized).reshape(1, -1)
    model = bundle["model"]
    class_names = bundle["class_names"]

    probs = model.predict_proba(feats)[0]
    pred_idx = int(np.argmax(probs))
    pred_label = class_names[pred_idx]
    confidence = float(probs[pred_idx])
    boxes, _ = find_defect_boxes(resized)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    print(
        f"{img_path.name:<24} pred={pred_label:<8} conf={confidence:.3f} "
        f"regions={len(boxes):<3} time={elapsed_ms:.1f}ms"
    )

    if save_dir is not None:
        vis = cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR)
        if pred_label != "clean":
            for x, y, w, h in boxes:
                cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 0, 220), 1)
        cv2.putText(
            vis,
            f"{pred_label} ({confidence:.2f})",
            (6, 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 200, 0) if pred_label == "clean" else (0, 0, 220),
            1,
            cv2.LINE_AA,
        )
        save_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(save_dir / f"annotated_{img_path.name}"), vis)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run defect inspection on image(s).")
    parser.add_argument("--model", type=Path, default=Path("outputs/model.joblib"))
    parser.add_argument("--input", type=Path, required=True, help="Image file or directory")
    parser.add_argument("--save-dir", type=Path, default=None)
    args = parser.parse_args()

    bundle = joblib.load(args.model)
    if args.input.is_file():
        targets = [args.input]
    else:
        targets = sorted(
            [p for p in args.input.rglob("*") if p.suffix.lower() in IMAGE_EXTS]
        )

    if not targets:
        raise SystemExit(f"No images found at {args.input}")

    for path in targets:
        inspect_single(path, bundle, args.save_dir)


if __name__ == "__main__":
    main()
