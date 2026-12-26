"""Recognition repair conditions and conservative outlier rejection."""

from unittest.mock import patch

import cv2
import numpy as np

from src.recognition.glyph_postprocess import GlyphPrediction, center_stroke_direction, recognize_glyphs
from src.segmentation.char_segmenter import PlateSegmentationResult


def segmentation(gray, boxes):
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    mask = cv2.threshold(gray, 128, 255, cv2.THRESH_BINARY_INV)[1]
    glyphs = [np.full((32, 32), 255, np.uint8) for _ in boxes]
    return PlateSegmentationResult(bgr, gray, gray, mask, mask, "dark_on_light", "otsu", boxes, glyphs)


def test_split_repair_requires_connecting_ink_and_a_plausible_joint_descriptor():
    gray = np.full((80, 140), 255, np.uint8)
    boxes = [[24, 12, 10, 53], [42, 12, 10, 53]]
    cv2.line(gray, (29, 14), (29, 62), 0, 3)
    cv2.line(gray, (47, 14), (47, 62), 0, 3)
    pieces = [GlyphPrediction("1", 1.0, 0.7)] * 2
    policy = {"repair_splits": True, "reject_artifacts": False}

    with patch("src.recognition.glyph_postprocess.predict_glyphs", return_value=pieces) as scorer:
        _, read, events = recognize_glyphs(segmentation(gray, boxes), None, None, None, policy)
    assert len(read) == 2 and not events and scorer.call_count == 1

    cv2.line(gray, (29, 27), (38, 44), 0, 3)
    cv2.line(gray, (38, 44), (47, 27), 0, 3)
    with patch("src.recognition.glyph_postprocess.predict_glyphs",
               side_effect=[pieces, [GlyphPrediction("M", 0.72, 0.72)]]):
        repaired, read, events = recognize_glyphs(segmentation(gray, boxes), None, None, None, policy)
    assert [r.char for r in read] == ["M"]
    assert repaired.char_bboxes == [[24, 12, 28, 53]]
    assert events[0]["action"] == "merge"

    with patch("src.recognition.glyph_postprocess.predict_glyphs",
               side_effect=[pieces, [GlyphPrediction("M", 1.0, 1.3)]]):
        _, read, events = recognize_glyphs(segmentation(gray, boxes), None, None, None, policy)
    assert len(read) == 2 and not events


def test_geometry_and_distance_can_reject_a_unanimous_knn_vote():
    gray = np.full((80, 180), 255, np.uint8)
    boxes = [[10, 14, 17, 48], [40, 30, 13, 14], [60, 14, 19, 48], [95, 14, 19, 48]]
    original = segmentation(gray, boxes)
    original.discarded_bboxes.append(([0, 3, 6, 40], "bande latérale bleue"))
    policy = {"repair_splits": False, "reject_artifacts": True}
    for distance, expected in ((1.2, 3), (0.8, 4)):
        votes = [GlyphPrediction("N", 1.0, 2.0), GlyphPrediction("0", 1.0, distance),
                 GlyphPrediction("T", 1.0, 0.5), GlyphPrediction("1", 1.0, 0.5)]
        with patch("src.recognition.glyph_postprocess.predict_glyphs", return_value=votes):
            filtered, read, events = recognize_glyphs(original, None, None, None, policy)
        assert len(read) == len(filtered.char_bboxes) == expected
        assert len(events) == 4 - expected
        assert filtered.discarded_bboxes[0] == original.discarded_bboxes[0]


def test_inner_stroke_direction_distinguishes_an_m_from_a_mirrored_w():
    glyph = np.full((32, 32), 255, np.uint8)
    points = np.array([(4, 27), (4, 4), (15, 21), (27, 4), (27, 27)], dtype=np.int32)
    cv2.polylines(glyph, [points], False, 0, 2)

    assert center_stroke_direction(glyph) < -0.5
    assert center_stroke_direction(cv2.flip(glyph, 0)) > 0.5
