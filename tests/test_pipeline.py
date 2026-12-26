"""Unit and integration tests for Phase 6 end-to-end pipeline."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.recognition.pipeline import PlateRecognitionPipeline
from src.utils import resolve_path


def test_pipeline_handles_image_without_plate():
    pipeline = PlateRecognitionPipeline()
    blank = np.full((240, 320, 3), 190, dtype=np.uint8)
    res = pipeline.predict(blank)

    assert res.status == "no_plate_detected"
    assert res.plates == []
    assert res.timing_ms["total_ms"] > 0.0
    assert res.annotated_image_bgr.shape == blank.shape


def test_pipeline_recognizes_real_test_plate_without_easyocr():
    test_img_path = resolve_path("data/raw/images/Cars248.png")
    if not test_img_path.exists():
        return

    img_bgr = cv2.imread(str(test_img_path), cv2.IMREAD_COLOR)
    pipeline = PlateRecognitionPipeline()
    res = pipeline.predict(img_bgr)

    assert res.status in {"success", "partial_success"}
    assert len(res.plates) >= 1
    assert res.plates[0].status == "recognized"
    assert len(res.plates[0].plate_text) >= 4
    assert res.timing_ms["recognition_ms"] > 0.0
