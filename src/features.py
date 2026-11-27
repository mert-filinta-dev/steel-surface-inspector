from typing import List, Tuple
import cv2
import numpy as np


def _lbp_histogram(gray: np.ndarray, bins: int = 16) -> np.ndarray:
    h, w = gray.shape
    if h < 3 or w < 3:
        return np.zeros(bins, dtype=np.float32)

    center = gray[1:-1, 1:-1]
    code = np.zeros_like(center, dtype=np.uint8)
    offsets = [
        (-1, -1), (-1, 0), (-1, 1),
        (0, 1), (1, 1), (1, 0),
        (1, -1), (0, -1),
    ]

    for bit, (dy, dx) in enumerate(offsets):
        neighbor = gray[1 + dy : h - 1 + dy, 1 + dx : w - 1 + dx]
        code |= ((neighbor >= center).astype(np.uint8) << bit)

    hist, _ = np.histogram(code, bins=bins, range=(0, 256), density=True)
    return hist.astype(np.float32)


def find_defect_boxes(
    gray: np.ndarray,
    min_area: int = 24,
) -> Tuple[List[Tuple[int, int, int, int]], np.ndarray]:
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
    boxes = []
    for cnt in contours:
        if cv2.contourArea(cnt) < min_area:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        boxes.append((x, y, w, h))

    return boxes, mask


def extract_features(gray: np.ndarray) -> np.ndarray:
    img = gray.astype(np.float32)
    h, w = gray.shape
    total_px = float(h * w)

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
        [
            mag.mean(),
            mag.std(),
            np.percentile(mag, 90),
            np.percentile(mag, 99),
        ],
        dtype=np.float32,
    )
    ori_hist, _ = np.histogram(ang, bins=8, range=(0.0, np.pi), weights=mag)
    ori_hist = (ori_hist / (ori_hist.sum() + 1e-6)).astype(np.float32)

    # Texture descriptor
    lbp_hist = _lbp_histogram(gray, bins=16)

    # Candidate region geometry from background residual
    boxes, mask = find_defect_boxes(gray)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid_cnts = [c for c in contours if cv2.contourArea(c) >= 24]

    if valid_cnts:
        areas = [cv2.contourArea(c) for c in valid_cnts]
        aspect_ratios = []
        solidities = []
        for c in valid_cnts:
            _, _, bw, bh = cv2.boundingRect(c)
            aspect_ratios.append(max(bw, bh) / (min(bw, bh) + 1e-5))
            hull_area = cv2.contourArea(cv2.convexHull(c))
            solidities.append(cv2.contourArea(c) / (hull_area + 1e-5))

        geom_stats = np.array(
            [
                float(len(valid_cnts)),
                sum(areas) / total_px,
                max(areas) / total_px,
                max(aspect_ratios),
                float(np.mean(solidities)),
            ],
            dtype=np.float32,
        )
    else:
        geom_stats = np.zeros(5, dtype=np.float32)

    return np.concatenate(
        [intensity_stats, percentiles, grad_stats, ori_hist, lbp_hist, geom_stats]
    )
