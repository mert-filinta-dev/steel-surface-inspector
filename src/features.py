from typing import List, Tuple

import cv2
import numpy as np

Box = Tuple[int, int, int, int]

MIN_DEFECT_AREA = 24
LBP_BINS = 59  # 58 uniform patterns + 1 bucket for all non-uniform patterns
NUM_FEATURES = 3 + 5 + 4 + 8 + LBP_BINS + 5

# Neighbours in circular (clockwise) order, so bit transitions are meaningful.
_LBP_OFFSETS = [
    (-1, -1), (-1, 0), (-1, 1),
    (0, 1), (1, 1), (1, 0),
    (1, -1), (0, -1),
]


def _build_uniform_lut() -> np.ndarray:
    """Map each 8-bit LBP code to a uniform-pattern label (0..57) or 58."""
    lut = np.full(256, LBP_BINS - 1, dtype=np.uint8)
    label = 0
    for code in range(256):
        bits = [(code >> i) & 1 for i in range(8)]
        transitions = sum(bits[i] != bits[(i + 1) % 8] for i in range(8))
        if transitions <= 2:
            lut[code] = label
            label += 1
    assert label == LBP_BINS - 1
    return lut


_UNIFORM_LUT = _build_uniform_lut()


def _lbp_histogram(gray: np.ndarray) -> np.ndarray:
    h, w = gray.shape
    if h < 3 or w < 3:
        return np.zeros(LBP_BINS, dtype=np.float32)

    center = gray[1:-1, 1:-1]
    code = np.zeros_like(center, dtype=np.uint8)
    for bit, (dy, dx) in enumerate(_LBP_OFFSETS):
        neighbor = gray[1 + dy : h - 1 + dy, 1 + dx : w - 1 + dx]
        code |= (neighbor >= center).astype(np.uint8) << bit

    labels = _UNIFORM_LUT[code]
    hist = np.bincount(labels.ravel(), minlength=LBP_BINS).astype(np.float32)
    return hist / hist.sum()


def find_defect_contours(gray: np.ndarray, min_area: int = MIN_DEFECT_AREA) -> list:
    """Return contours of candidate defect regions found via background subtraction."""
    # Background subtraction handles uneven factory lighting better than global Otsu
    bg = cv2.GaussianBlur(gray, (31, 31), 0)
    residual = cv2.absdiff(gray, bg)

    thresh_val = max(18.0, float(residual.mean() + 2.6 * residual.std()))
    _, mask = cv2.threshold(residual, thresh_val, 255, cv2.THRESH_BINARY)

    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [c for c in contours if cv2.contourArea(c) >= min_area]


def find_defect_boxes(gray: np.ndarray, min_area: int = MIN_DEFECT_AREA) -> List[Box]:
    return [cv2.boundingRect(c) for c in find_defect_contours(gray, min_area)]


def _geometry_stats(contours: list, total_px: float) -> np.ndarray:
    if not contours:
        return np.zeros(5, dtype=np.float32)

    areas, aspect_ratios, solidities = [], [], []
    for c in contours:
        area = cv2.contourArea(c)
        _, _, bw, bh = cv2.boundingRect(c)
        hull_area = cv2.contourArea(cv2.convexHull(c))
        areas.append(area)
        aspect_ratios.append(max(bw, bh) / (min(bw, bh) + 1e-5))
        solidities.append(area / (hull_area + 1e-5))

    return np.array(
        [
            float(len(contours)),
            sum(areas) / total_px,
            max(areas) / total_px,
            max(aspect_ratios),
            float(np.mean(solidities)),
        ],
        dtype=np.float32,
    )


def analyze(gray: np.ndarray) -> Tuple[np.ndarray, List[Box]]:
    """Compute the feature vector and candidate defect boxes in a single pass."""
    img = gray.astype(np.float32)
    h, w = gray.shape

    # Intensity distribution
    percentiles = np.percentile(img, [5, 25, 50, 75, 95]).astype(np.float32)
    intensity_stats = np.array(
        [img.mean(), img.std(), float(cv2.Laplacian(img, cv2.CV_32F).var())],
        dtype=np.float32,
    )

    # Directional gradients (separates elongated scratches from isotropic pits)
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    ang = (np.arctan2(gy, gx) + np.pi) % np.pi  # unsigned orientation [0, pi)

    grad_stats = np.array(
        [mag.mean(), mag.std(), np.percentile(mag, 90), np.percentile(mag, 99)],
        dtype=np.float32,
    )
    ori_hist, _ = np.histogram(ang, bins=8, range=(0.0, np.pi), weights=mag)
    ori_hist = (ori_hist / (ori_hist.sum() + 1e-6)).astype(np.float32)

    # Texture descriptor
    lbp_hist = _lbp_histogram(gray)

    # Candidate region geometry from background residual
    contours = find_defect_contours(gray)
    geom_stats = _geometry_stats(contours, float(h * w))
    boxes = [cv2.boundingRect(c) for c in contours]

    feats = np.concatenate(
        [intensity_stats, percentiles, grad_stats, ori_hist, lbp_hist, geom_stats]
    )
    return feats, boxes


def extract_features(gray: np.ndarray) -> np.ndarray:
    return analyze(gray)[0]
