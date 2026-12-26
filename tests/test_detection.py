"""Unit tests for Phase 2 detection helpers, IoU computation, and full-res plate cropping."""

from __future__ import annotations

import numpy as np
import pytest

from src.detection.detector import draw_detections
from src.detection.plate_extractor import crop_plate_from_original
from src.evaluation.detection_eval import compute_iou_xyxy


def test_compute_iou_xyxy():
    assert compute_iou_xyxy([0, 0, 10, 10], [0, 0, 10, 10]) == pytest.approx(1.0)
    assert compute_iou_xyxy([0, 0, 10, 10], [20, 20, 30, 30]) == pytest.approx(0.0)
    assert compute_iou_xyxy([0, 0, 10, 10], [5, 0, 15, 10]) == pytest.approx(50.0 / 150.0)


def test_crop_plate_from_original_clamps_and_filters():
    img = np.zeros((100, 200, 3), dtype=np.uint8)
    img[20:50, 40:140] = 255

    crop, box = crop_plate_from_original(img, [40.2, 20.4, 139.8, 49.7], padding_px=2, min_crop_size=4)
    assert crop is not None
    assert box == [38, 18, 142, 52]
    assert crop.shape == (34, 104, 3)

    tiny_crop, _ = crop_plate_from_original(img, [10, 10, 12, 12], padding_px=0, min_crop_size=4)
    assert tiny_crop is None


def test_draw_detections_modifies_copy_only():
    img = np.zeros((120, 240, 3), dtype=np.uint8)
    dets = [{"bbox_xyxy": [30.0, 40.0, 120.0, 75.0], "confidence": 0.91, "class_id": 0, "class_name": "licence"}]
    vis = draw_detections(img, dets)

    assert np.sum(img) == 0
    assert np.sum(vis) > 0
