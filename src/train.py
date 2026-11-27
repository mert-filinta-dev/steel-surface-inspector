import argparse
import json
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.dataset import generate_synthetic_dataset, load_dataset


def build_candidates(seed: int) -> dict:
    return {
        "svm_rbf": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", SVC(kernel="rbf", C=3.0, probability=True, random_state=seed)),
            ]
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200, max_depth=14, random_state=seed, n_jobs=-1
        ),
        "hist_gb": HistGradientBoostingClassifier(
            max_iter=150, learning_rate=0.08, random_state=seed
        ),
    }


def save_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list,
    out_path: Path,
) -> None:
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Test Set Confusion Matrix")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train steel surface defect classifier.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--generate-if-missing", action="store_true")
    parser.add_argument("--samples-per-class", type=int, default=160)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not args.data_dir.exists() or not any(args.data_dir.iterdir()):
        if not args.generate_if_missing:
            raise SystemExit(
                f"{args.data_dir} is empty. Provide images or pass --generate-if-missing."
            )
        print(f"Generating synthetic dataset under {args.data_dir}...")
        generate_synthetic_dataset(
            args.data_dir, samples_per_class=args.samples_per_class, seed=args.seed
        )

    t0 = time.perf_counter()
    X, y, class_names = load_dataset(args.data_dir)
    feat_time = time.perf_counter() - t0
    print(f"Loaded {len(y)} samples ({X.shape[1]} features) in {feat_time:.2f}s")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=args.seed
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
    candidates = build_candidates(args.seed)

    cv_scores = {}
    for name, model in candidates.items():
        scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1_macro")
        cv_scores[name] = float(scores.mean())
        print(f"  {name:<15} 5-fold macro-F1: {scores.mean():.4f} (+/- {scores.std():.4f})")

    best_name = max(cv_scores, key=cv_scores.get)
    best_model = candidates[best_name]
    best_model.fit(X_train, y_train)

    y_pred = best_model.predict(X_test)
    test_f1 = float(f1_score(y_test, y_pred, average="macro"))

    print(f"\nSelected model: {best_name} | Holdout macro-F1: {test_f1:.4f}")
    print(classification_report(y_test, y_pred, target_names=class_names, digits=4))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model_name": best_name,
        "model": best_model,
        "class_names": class_names,
    }
    joblib.dump(bundle, args.out_dir / "model.joblib")
    save_confusion_matrix(y_test, y_pred, class_names, args.out_dir / "confusion_matrix.png")

    metrics = {
        "selected_model": best_name,
        "cv_macro_f1": cv_scores,
        "test_macro_f1": round(test_f1, 4),
        "num_samples": int(len(y)),
        "num_features": int(X.shape[1]),
        "classes": class_names,
    }
    (args.out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"Artifacts saved to {args.out_dir}/")


if __name__ == "__main__":
    main()
