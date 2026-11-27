"""Compare the handcrafted-feature model with a fine-tuned ResNet18 on CPU.

Both models use the same stratified 80/20 split as ``src.train`` (same seed and
file order), so their holdout scores are directly comparable. Latency is measured
per image (batch size 1) on the holdout images, after a warm-up.

Needs the extra packages in ``requirements-bench.txt`` (PyTorch, torchvision).
"""

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from src.dataset import list_images, read_gray
from src.features import extract_features

IMAGENET_MEAN = 0.449  # grayscale equivalents of the ImageNet statistics
IMAGENET_STD = 0.226


def to_tensor(grays: list) -> torch.Tensor:
    x = torch.from_numpy(np.stack(grays)).float().div_(255.0)
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return x.unsqueeze(1).expand(-1, 3, -1, -1).contiguous()


def build_resnet(num_classes: int) -> nn.Module:
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def train_resnet(model, grays, labels, epochs, batch_size, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    steps = epochs * int(np.ceil(len(grays) / batch_size))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=steps)
    loss_fn = nn.CrossEntropyLoss()
    model.train()
    for epoch in range(epochs):
        order = rng.permutation(len(grays))
        total = 0.0
        t0 = time.perf_counter()
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            batch = []
            for i in idx:
                g = grays[i]
                if rng.random() < 0.5:
                    g = g[:, ::-1]
                if rng.random() < 0.5:
                    g = g[::-1, :]
                batch.append(np.ascontiguousarray(g))
            x = to_tensor(batch)
            y = torch.from_numpy(labels[idx])
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(idx)
        print(
            f"  epoch {epoch + 1}/{epochs} loss={total / len(grays):.4f} "
            f"({time.perf_counter() - t0:.0f}s)"
        )
    return model


def time_per_image(fn, items, warmup: int = 10) -> float:
    for item in items[:warmup]:
        fn(item)
    t0 = time.perf_counter()
    for item in items:
        fn(item)
    return (time.perf_counter() - t0) * 1000.0 / len(items)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--classical-model", type=Path, required=True,
                        help="model.joblib written by src.train on the same data")
    parser.add_argument("--out", type=Path, default=Path("outputs/benchmark.json"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.set_num_threads(max(1, torch.get_num_threads()))
    paths, y, class_names = list_images(args.data_dir)
    idx_train, idx_test = train_test_split(
        np.arange(len(y)), test_size=0.2, stratify=y, random_state=args.seed
    )
    grays = [read_gray(p) for p in paths]
    test_grays = [grays[i] for i in idx_test]
    y_test = y[idx_test]

    # Classical model (trained by src.train on exactly this split)
    bundle = joblib.load(args.classical_model)
    clf = bundle["model"]
    X_test = np.vstack([extract_features(g) for g in test_grays])
    clf_pred = clf.predict(X_test)
    clf_ms = time_per_image(
        lambda g: clf.predict(extract_features(g).reshape(1, -1)), test_grays
    )

    # ResNet18 fine-tuned from ImageNet weights
    print(f"Fine-tuning ResNet18 for {args.epochs} epochs on {len(idx_train)} images (CPU)...")
    t0 = time.perf_counter()
    model = build_resnet(len(class_names))
    model = train_resnet(
        model, [grays[i] for i in idx_train], y[idx_train],
        args.epochs, args.batch_size, args.seed,
    )
    cnn_train_s = time.perf_counter() - t0
    model.eval()
    with torch.inference_mode():
        logits = torch.cat(
            [model(to_tensor(test_grays[i : i + 64])) for i in range(0, len(test_grays), 64)]
        )
        cnn_pred = logits.argmax(1).numpy()
        cnn_ms = time_per_image(lambda g: model(to_tensor([g])), test_grays)

    n_params = sum(p.numel() for p in model.parameters())
    clf_size = args.classical_model.stat().st_size
    results = {
        "test_images": int(len(idx_test)),
        "torch_threads": torch.get_num_threads(),
        "classical": {
            "model": bundle.get("model_name"),
            "macro_f1": round(float(f1_score(y_test, clf_pred, average="macro")), 4),
            "accuracy": round(float((clf_pred == y_test).mean()), 4),
            "ms_per_image": round(clf_ms, 2),
            "model_file_mb": round(clf_size / 1e6, 2),
        },
        "resnet18": {
            "macro_f1": round(float(f1_score(y_test, cnn_pred, average="macro")), 4),
            "accuracy": round(float((cnn_pred == y_test).mean()), 4),
            "ms_per_image": round(cnn_ms, 2),
            "params_millions": round(n_params / 1e6, 2),
            "train_seconds": round(cnn_train_s, 1),
            "epochs": args.epochs,
        },
    }
    print(json.dumps(results, indent=2))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
