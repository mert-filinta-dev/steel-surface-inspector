from pathlib import Path

import numpy as np
import pytest

from src.dataset import _make_brushed_metal, _add_pits, _add_scratch, load_dataset
from src.dataset import generate_synthetic_dataset
from src.features import (
    LBP_BINS,
    NUM_FEATURES,
    _UNIFORM_LUT,
    _lbp_histogram,
    analyze,
    extract_features,
    find_defect_boxes,
)
from src.prepare_neu import classify_path


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def test_uniform_lut_has_58_uniform_patterns():
    assert len(set(_UNIFORM_LUT.tolist())) == LBP_BINS
    # All-zero, all-one and single runs of ones are uniform; alternating bits are not.
    assert _UNIFORM_LUT[0b00000000] != LBP_BINS - 1
    assert _UNIFORM_LUT[0b11111111] != LBP_BINS - 1
    assert _UNIFORM_LUT[0b00011100] != LBP_BINS - 1
    assert _UNIFORM_LUT[0b01010101] == LBP_BINS - 1


def test_lbp_histogram_is_normalised(rng):
    hist = _lbp_histogram(_make_brushed_metal(rng))
    assert hist.shape == (LBP_BINS,)
    assert hist.sum() == pytest.approx(1.0, abs=1e-5)


def test_feature_vector_shape_and_finite(rng):
    feats = extract_features(_make_brushed_metal(rng))
    assert feats.shape == (NUM_FEATURES,)
    assert np.all(np.isfinite(feats))


def test_analyze_boxes_match_find_defect_boxes(rng):
    img = _add_pits(_make_brushed_metal(rng), rng)
    feats, boxes = analyze(img)
    assert boxes == find_defect_boxes(img)
    assert feats[-5] == len(boxes)  # contour count feature


def test_defects_produce_more_regions_than_clean(rng):
    clean = _make_brushed_metal(rng)
    scratched = _add_scratch(clean, rng)
    assert len(find_defect_boxes(scratched)) >= len(find_defect_boxes(clean))
    assert len(find_defect_boxes(_add_pits(clean, rng))) > 0


def test_synthetic_dataset_round_trip(tmp_path: Path):
    generate_synthetic_dataset(tmp_path, samples_per_class=3, seed=1)
    X, y, class_names = load_dataset(tmp_path)
    assert class_names == ["clean", "patch", "pit", "scratch"]
    assert X.shape == (12, NUM_FEATURES)
    assert np.bincount(y).tolist() == [3, 3, 3, 3]


@pytest.mark.parametrize(
    "path, expected",
    [
        ("NEU-CLS/Cr_12.bmp", "crazing"),
        ("NEU-CLS/RS_300.bmp", "rolled-in_scale"),
        ("train/images/rolled-in_scale_12.jpg", "rolled-in_scale"),
        ("train/images/crazing_7.jpg", "crazing"),
        ("neu/train/pitted_surface/img_01.jpg", "pitted_surface"),
        ("neu/other/readme.bmp", None),
    ],
)
def test_neu_class_mapping(path, expected):
    assert classify_path(Path(path)) == expected
