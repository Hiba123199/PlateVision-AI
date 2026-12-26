"""Unit tests for Phase 1 preprocessing and coordinate transformations."""

from __future__ import annotations

import numpy as np
import pytest

from src.preprocessing.image_preprocessing import (
    apply_morphology,
    inverse_transform_bboxes_letterbox,
    letterbox_image,
    preprocess_image,
    transform_bboxes_letterbox,
    xyxy_to_yolo,
    yolo_to_xyxy,
)


def test_letterbox_preserves_aspect_ratio_landscape():
    img = np.zeros((200, 400, 3), dtype=np.uint8)
    out, tf = letterbox_image(img, target_size=(320, 320))

    assert out.shape == (320, 320, 3)
    assert tf.scale == pytest.approx(0.8)
    assert tf.pad_left == 0
    assert tf.pad_right == 0
    assert tf.pad_top == 80
    assert tf.pad_bottom == 80


def test_letterbox_preserves_aspect_ratio_portrait():
    img = np.zeros((400, 200, 3), dtype=np.uint8)
    out, tf = letterbox_image(img, target_size=(320, 320))

    assert out.shape == (320, 320, 3)
    assert tf.scale == pytest.approx(0.8)
    assert tf.pad_left == 80
    assert tf.pad_right == 80
    assert tf.pad_top == 0
    assert tf.pad_bottom == 0


def test_transform_bboxes_and_yolo_roundtrip():
    img = np.zeros((300, 500, 3), dtype=np.uint8)
    _, tf = letterbox_image(img, target_size=(320, 320))

    orig_box = [100.0, 120.0, 250.0, 180.0]
    transformed = transform_bboxes_letterbox([orig_box], tf)
    assert len(transformed) == 1

    cls_id, xc, yc, w, h = xyxy_to_yolo(transformed[0], 320, 320, class_id=0)
    assert cls_id == 0
    assert 0.0 <= xc <= 1.0
    assert 0.0 <= yc <= 1.0
    assert 0.0 < w <= 1.0
    assert 0.0 < h <= 1.0

    rec_xmin, rec_ymin, rec_xmax, rec_ymax = yolo_to_xyxy((xc, yc, w, h), 320, 320)
    assert np.allclose(
        [rec_xmin, rec_ymin, rec_xmax, rec_ymax],
        transformed[0],
        atol=1e-4,
    )

    restored = inverse_transform_bboxes_letterbox(transformed, tf)
    assert len(restored) == 1
    assert np.allclose(restored[0], orig_box, atol=1e-4)


def test_morphology_optional_noop_and_active():
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    img[20:40, 20:40] = 255
    img[5, 5] = 255  # isolated single pixel noise

    noop = apply_morphology(img, apply_opening=False, apply_closing=False)
    assert np.array_equal(noop, img)

    opened = apply_morphology(img, apply_opening=True, apply_closing=False, kernel_size=(3, 3))
    assert opened[5, 5, 0] == 0  # isolated noise removed
    assert opened[30, 30, 0] == 255  # main block preserved

    processed, tf = preprocess_image(
        img,
        target_size=(320, 320),
        apply_opening=True,
        apply_closing=True,
    )
    assert processed.shape == (320, 320, 3)
    assert tf.target_width == 320
