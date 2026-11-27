from pathlib import Path
from typing import List, Tuple
import cv2
import numpy as np

from src.features import extract_features

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif"}
IMG_SIZE = (200, 200)  # Matches NEU-DET benchmark dimensions


def _make_brushed_metal(rng: np.random.Generator, size: int = 200) -> np.ndarray:
    base_level = rng.uniform(115, 155)
    noise = rng.normal(0.0, 14.0, (size, size)).astype(np.float32)

    # Horizontal rolling marks seen on cold-rolled steel sheets
    grain = cv2.GaussianBlur(noise, (19, 1), 0)
    fine = rng.normal(0.0, 3.5, (size, size)).astype(np.float32)

    # Mild illumination gradient across the plate
    gx = np.linspace(rng.uniform(-14, 14), rng.uniform(-14, 14), size, dtype=np.float32)
    gy = np.linspace(rng.uniform(-10, 10), rng.uniform(-10, 10), size, dtype=np.float32)
    lighting = gx[None, :] + gy[:, None]

    plate = base_level + grain + fine + lighting
    return np.clip(plate, 0, 255).astype(np.uint8)


def _add_scratch(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = img.copy()
    h, w = out.shape
    n_lines = int(rng.integers(1, 3))

    for _ in range(n_lines):
        x0, y0 = int(rng.integers(15, w - 15)), int(rng.integers(15, h - 15))
        angle = rng.uniform(0, np.pi)
        length = rng.uniform(45, 130)
        pts = []
        steps = 8
        for i in range(steps):
            t = i / (steps - 1)
            px = int(np.clip(x0 + np.cos(angle) * length * t + rng.normal(0, 2.0), 2, w - 3))
            py = int(np.clip(y0 + np.sin(angle) * length * t + rng.normal(0, 2.0), 2, h - 3))
            pts.append([px, py])

        shade = int(rng.choice([rng.integers(25, 65), rng.integers(205, 245)]))
        thickness = int(rng.integers(1, 3))
        cv2.polylines(out, [np.array(pts, dtype=np.int32)], False, shade, thickness, cv2.LINE_AA)

    return cv2.GaussianBlur(out, (3, 3), 0.4)


def _add_pits(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = img.copy()
    h, w = out.shape
    n_pits = int(rng.integers(4, 11))

    for _ in range(n_pits):
        cx = int(rng.integers(15, w - 15))
        cy = int(rng.integers(15, h - 15))
        rx = int(rng.integers(3, 8))
        ry = int(rng.integers(3, 8))
        rot = int(rng.integers(0, 180))
        dark = int(rng.integers(20, 65))
        cv2.ellipse(out, (cx, cy), (rx, ry), rot, 0, 360, dark, -1, cv2.LINE_AA)

    return out


def _add_patch(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = img.astype(np.float32)
    h, w = out.shape
    mask = np.zeros((h, w), dtype=np.float32)

    n_blobs = int(rng.integers(2, 5))
    for _ in range(n_blobs):
        cx = int(rng.integers(30, w - 30))
        cy = int(rng.integers(30, h - 30))
        r = int(rng.integers(14, 34))
        cv2.circle(mask, (cx, cy), r, 1.0, -1)

    # Break up smooth edges so patches look like oxidation/scale
    rough = rng.uniform(0.4, 1.2, (h, w)).astype(np.float32)
    mask = cv2.GaussianBlur(mask * rough, (15, 15), 0)
    mask = np.clip(mask * 1.6, 0.0, 1.0)

    delta = rng.uniform(-65.0, -35.0)
    out = out + mask * delta
    return np.clip(out, 0, 255).astype(np.uint8)


def generate_synthetic_dataset(
    out_dir: Path,
    samples_per_class: int = 150,
    seed: int = 42,
) -> None:
    rng = np.random.default_rng(seed)
    generators = {
        "clean": lambda img: img,
        "scratch": lambda img: _add_scratch(img, rng),
        "pit": lambda img: _add_pits(img, rng),
        "patch": lambda img: _add_patch(img, rng),
    }

    for cls_name, fn in generators.items():
        cls_dir = out_dir / cls_name
        cls_dir.mkdir(parents=True, exist_ok=True)
        for i in range(samples_per_class):
            plate = _make_brushed_metal(rng, size=IMG_SIZE[0])
            sample = fn(plate)
            cv2.imwrite(str(cls_dir / f"{cls_name}_{i:04d}.png"), sample)


def list_images(data_dir: Path) -> Tuple[List[Path], np.ndarray, List[str]]:
    """List images under ``data_dir/<class_name>/`` in a fixed, sorted order."""
    class_dirs = sorted([p for p in data_dir.iterdir() if p.is_dir()])
    if not class_dirs:
        raise FileNotFoundError(f"No class subdirectories found under {data_dir}")

    paths: List[Path] = []
    labels: List[int] = []
    for label_idx, cls_dir in enumerate(class_dirs):
        files = sorted(p for p in cls_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        paths.extend(files)
        labels.extend([label_idx] * len(files))
    return paths, np.array(labels, dtype=np.int64), [d.name for d in class_dirs]


def read_gray(path: Path) -> np.ndarray:
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise IOError(f"Could not read image {path}")
    if gray.shape[:2] != IMG_SIZE:
        gray = cv2.resize(gray, IMG_SIZE, interpolation=cv2.INTER_AREA)
    return gray


def load_dataset(data_dir: Path) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    paths, y, class_names = list_images(data_dir)
    if not paths:
        raise RuntimeError(f"No readable images found in {data_dir}")
    X = np.vstack([extract_features(read_gray(p)) for p in paths])
    return X, y, class_names
