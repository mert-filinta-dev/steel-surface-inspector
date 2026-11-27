"""Feature-group ablation: how much does each descriptor group contribute?

For every group the SVM is cross-validated twice: with that group removed
("drop") and with only that group ("only"). Uses 5-fold stratified CV, macro-F1.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.dataset import load_dataset
from src.features import FEATURE_GROUPS, NUM_FEATURES


def cv_f1(X: np.ndarray, y: np.ndarray, seed: int) -> float:
    model = Pipeline([("scaler", StandardScaler()), ("clf", SVC(kernel="rbf", C=3.0))])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    return float(cross_val_score(model, X, y, cv=cv, scoring="f1_macro").mean())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output path")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    X, y, _ = load_dataset(args.data_dir)
    full = cv_f1(X, y, args.seed)
    print(f"{'all features':<14} dims={NUM_FEATURES:<3} macro-F1={full:.4f}")
    print(f"{'group':<14} {'dims':>4} {'drop':>8} {'delta':>8} {'only':>8}")

    results = {"all": round(full, 4), "groups": {}}
    for name, sl in FEATURE_GROUPS.items():
        keep = np.ones(NUM_FEATURES, dtype=bool)
        keep[sl] = False
        drop = cv_f1(X[:, keep], y, args.seed)
        only = cv_f1(X[:, sl], y, args.seed)
        dims = sl.stop - sl.start
        print(f"{name:<14} {dims:>4} {drop:>8.4f} {drop - full:>+8.4f} {only:>8.4f}")
        results["groups"][name] = {
            "dims": dims, "drop": round(drop, 4), "only": round(only, 4)
        }

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
