"""Unit tests for Phase 3 OpenCV segmentation, reading-order sort, 32x32 resize, and labeling audit."""

from __future__ import annotations

import cv2
import numpy as np

from src.segmentation.char_labeler import _evaluate_label_certainty
from src.segmentation.plate_artifacts import partition_character_boxes
from src.segmentation.char_segmenter import (
    _fallback_vertical_projection,
    _split_touching_boxes,
    _suppress_border_frame,
    filter_character_contours,
    resize_char_32x32,
    segment_plate,
    sort_bboxes_reading_order,
)
from src.utils import load_config


def test_artifact_filter_removes_sidebands_dashes_and_frame_without_losing_glyphs():
    plate = np.full((100, 350, 3), 230, dtype=np.uint8)
    plate[:, :30] = (200, 70, 20)
    plate[:, -28:] = (200, 70, 20)
    glyphs = [[44, 20, 8, 55], [94, 23, 26, 53], [161, 22, 29, 53], [218, 22, 22, 53]]
    artifacts = [[9, 25, 10, 50], [331, 25, 10, 50], [137, 48, 15, 4],
                 [195, 45, 4, 5], [60, 4, 200, 4]]
    mask = np.zeros(plate.shape[:2], dtype=np.uint8)
    for x, y, width, height in glyphs + artifacts:
        mask[y:y + height, x:x + width] = 255

    kept, discarded = partition_character_boxes(plate, mask, glyphs + artifacts)

    assert kept == glyphs
    assert [reason for _, reason in discarded] == [
        "bande latérale bleue", "bande latérale bleue", "trait court ou tiret",
        "petit contour entre caractères", "bordure horizontale",
    ]


def test_artifact_filter_preserves_a_narrow_edge_character():
    plate = np.full((100, 350, 3), 230, dtype=np.uint8)
    glyphs = [[4, 22, 8, 53], [69, 22, 24, 53], [132, 22, 24, 53]]
    rule = [346, 10, 2, 77]
    mask = np.zeros(plate.shape[:2], dtype=np.uint8)
    for x, y, width, height in glyphs + [rule]:
        mask[y:y + height, x:x + width] = 255

    kept, discarded = partition_character_boxes(plate, mask, glyphs + [rule])

    assert kept == glyphs
    assert discarded == [(rule, "bordure latérale fine")]


def test_sort_bboxes_reading_order_one_and_two_lines():
    # Two-line plate: top row (y=10), bottom row (y=45)
    boxes = [
        [60, 45, 14, 24],  # bottom right
        [50, 10, 14, 24],  # top right
        [15, 46, 14, 24],  # bottom left
        [12, 11, 14, 24],  # top left
    ]
    ordered = sort_bboxes_reading_order(boxes)
    assert ordered == [
        [12, 11, 14, 24],
        [50, 10, 14, 24],
        [15, 46, 14, 24],
        [60, 45, 14, 24],
    ]


def test_segment_plate_synthetic_characters():
    plate = np.full((80, 260, 3), 245, dtype=np.uint8)
    cv2.putText(plate, "AB123C", (14, 58), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (15, 15, 15), 4, cv2.LINE_AA)

    res = segment_plate(plate)
    assert res.polarity == "dark_on_light"
    assert len(res.char_bboxes) == 6
    assert len(res.char_images_32) == 6
    for ch in res.char_images_32:
        assert ch.shape == (32, 32)
        assert ch.dtype == np.uint8


def test_coherent_rows_keep_text_and_discard_header_on_small_plate():
    config = load_config()
    config["segmentation"]["method_profile"] = "coherent_rows"
    plate = np.full((80, 260, 3), 245, dtype=np.uint8)
    dark = (15, 15, 15)
    cv2.rectangle(plate, (2, 2), (257, 77), dark, 2)
    cv2.putText(plate, "COUNTRY", (85, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, dark, 1, cv2.LINE_AA)
    cv2.putText(plate, "AB123C", (27, 63), cv2.FONT_HERSHEY_SIMPLEX, 1.5, dark, 4, cv2.LINE_AA)
    small = cv2.resize(plate, (78, 24), interpolation=cv2.INTER_AREA)

    result = segment_plate(small, config)

    assert len(result.char_bboxes) == 6
    assert all(30 <= y <= 50 for _, y, _, _ in result.char_bboxes)


def test_projection_splits_touching_glyphs_without_cutting_a_solid_component():
    mask = np.zeros((40, 50), dtype=np.uint8)
    cv2.rectangle(mask, (5, 5), (17, 30), 255, 2)
    cv2.rectangle(mask, (24, 5), (36, 30), 255, 2)
    cv2.line(mask, (17, 18), (24, 18), 255, 1)
    box = list(cv2.boundingRect(mask))

    left, right = _split_touching_boxes(mask, [box], typical_aspect=0.55)
    assert left[0] + left[2] <= right[0]
    assert left[3] == right[3] == box[3]

    cv2.rectangle(mask, (box[0], box[1]), (box[0] + box[2] - 1, box[1] + box[3] - 1), 255, -1)
    assert _split_touching_boxes(mask, [box], typical_aspect=0.55) == [box]


def test_resize_char_32x32_normalizes_polarity():
    gray = np.zeros((60, 60), dtype=np.uint8)
    gray[10:50, 20:40] = 240  # bright stroke on dark background
    out = resize_char_32x32(gray, [18, 8, 24, 44], polarity="light_on_dark", target_size=(32, 32))
    assert out.shape == (32, 32)
    # Corner must be bright background (255), center must be dark ink (<50)
    assert out[0, 0] == 255
    assert out[16, 16] < 50


def test_evaluate_label_certainty_flags_uncertain_cases():
    lbl_cfg = {
        "accept_conf_threshold": 0.55,
        "ambiguous_conf_threshold": 0.75,
        "ambiguous_chars": ["0", "O", "1", "I"],
    }

    assert _evaluate_label_certainty("A", 0.92, 0, 4, "ABCD", lbl_cfg)[0] == "accepted"
    assert _evaluate_label_certainty("", 0.0, 0, 4, "ABCD", lbl_cfg)[0] == "rejected"
    assert _evaluate_label_certainty("A", 0.40, 0, 4, "ABCD", lbl_cfg)[0] == "needs_review"
    assert _evaluate_label_certainty("O", 0.65, 0, 4, "OBCD", lbl_cfg)[0] == "needs_review"
    assert _evaluate_label_certainty("K", 0.90, 0, 4, "ABCD", lbl_cfg)[0] == "needs_review"


def test_segment_low_res_plate_with_clahe_and_fallback_projection():
    # Low-contrast, low-res synthetic plate (24x78)
    plate = np.full((24, 78, 3), 135, dtype=np.uint8)
    cv2.putText(plate, "AB12", (5, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (65, 65, 65), 2, cv2.LINE_AA)
    res = segment_plate(plate)
    assert res.normalized_bgr.shape[0] == 96
    assert len(res.char_images_32) >= 3

    # Test vertical projection fallback on merged binary band
    band = np.zeros((96, 220), dtype=np.uint8)
    band[20:76, 20:100] = 255  # wide merged two-char block with valley
    band[20:76, 56:64] = 0     # gap or thin valley
    band[20:76, 120:150] = 255
    boxes = _fallback_vertical_projection(band, {"min_width_px": 4, "min_height_px": 14})
    assert len(boxes) >= 3


def test_suppress_border_frame_removes_perimeter_rules_but_keeps_text():
    binary = np.zeros((96, 240), dtype=np.uint8)
    binary[8:11, :] = 255
    binary[-11:-8, :] = 255
    binary[:, 8:11] = 255
    binary[:, -11:-8] = 255
    binary[30:66, 100:106] = 255

    cleaned = _suppress_border_frame(binary, margin_px=1)

    assert not np.any(cleaned[:15, :])
    assert not np.any(cleaned[-15:, :])
    assert not np.any(cleaned[:, :15])
    assert not np.any(cleaned[:, -15:])
    assert np.any(cleaned[30:66, 100:106])


def test_filter_character_contours_splits_merged_wide_characters():
    binary = np.zeros((96, 220), dtype=np.uint8)
    cv2.rectangle(binary, (20, 20), (49, 69), 255, 3)
    cv2.rectangle(binary, (55, 20), (84, 69), 255, 3)
    binary[43:47, 49:56] = 255
    filters_cfg = {
        "min_height_ratio": 0.22,
        "max_height_ratio": 0.92,
        "min_aspect_ratio": 0.12,
        "max_aspect_ratio": 1.15,
        "min_width_px": 4,
        "min_height_px": 14,
        "min_fill_ratio": 0.12,
        "max_fill_ratio": 0.95,
        "max_width_ratio": 0.35,
    }

    boxes = filter_character_contours(binary, binary.shape, filters_cfg)

    assert len(boxes) == 2
    boxes = sorted(boxes, key=lambda box: box[0])
    assert boxes[0][0] + boxes[0][2] <= boxes[1][0] + 1
    assert all(box[2] / box[3] <= filters_cfg["max_aspect_ratio"] for box in boxes)
