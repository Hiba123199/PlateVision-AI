"""Unit tests for Phase 4 HOG feature extraction and character normalization."""

from __future__ import annotations

import cv2
import numpy as np

from src.recognition.hog_features import augment_char_image, extract_hog_features, normalize_char_image
from src.utils import load_config


def test_normalize_char_image_enforces_32x32_uint8():
    non_square = np.full((48, 24), 255, dtype=np.uint8)
    cv2.rectangle(non_square, (6, 8), (18, 40), 20, -1)

    norm = normalize_char_image(non_square, target_size=(32, 32))
    assert norm.shape == (32, 32)
    assert norm.dtype == np.uint8
    assert norm.min() == 0
    assert norm.max() == 255


def test_extract_hog_features_dimensions_and_visualization():
    hog_cfg = load_config()["hog"]
    img = np.full((32, 32), 255, dtype=np.uint8)
    cv2.putText(img, "A", (6, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 10, 2, cv2.LINE_AA)

    expected_dim = int(hog_cfg["orientations"]) * 4 * 9
    feat = extract_hog_features(img, hog_cfg=hog_cfg, visualize=False)
    assert feat.shape == (expected_dim,)
    assert feat.dtype == np.float32
    assert np.all(np.isfinite(feat))
    assert np.linalg.norm(feat) > 0.0

    feat2, vis = extract_hog_features(img, visualize=True)
    assert np.allclose(feat, feat2)
    assert vis.shape == (32, 32)


def test_augment_char_image_preserves_shape_and_dtype():
    img = np.full((32, 32), 255, dtype=np.uint8)
    cv2.putText(img, "M", (4, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 10, 2, cv2.LINE_AA)
    rng = np.random.default_rng(42)
    aug = augment_char_image(img, rng)
    assert aug.shape == (32, 32)
    assert aug.dtype == np.uint8
    assert float(np.std(aug)) > 5.0
