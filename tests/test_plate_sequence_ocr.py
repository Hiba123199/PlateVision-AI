import numpy as np

from src.recognition.plate_ocr import (
    SequenceReading, decode_ctc, decision, normalized_text, prepare,
)


def test_ctc_preserves_real_doubles_separated_by_a_blank():
    scores = np.eye(3, dtype=np.float32)[[1, 1, 0, 1, 2, 2, 0]]
    assert decode_ctc(scores, ["1", "B"]) == ("11B", 1.0)


def test_confident_but_conflicting_views_are_not_published():
    first = SequenceReading("AB012CD", ["AB-012-CD"], .98, 1, 0.)
    second = SequenceReading("ABO12CD", ["AB-O12-CD"], .99, 1, 0.)
    result = decision(first, second, .80, .9)
    assert result.prediction == "AB012CD"
    assert result.published is None
    assert result.reasons == ["vues_en_desaccord"]


def test_consistent_views_still_require_confidence_and_a_detection():
    reading = SequenceReading("AB012CD", ["AB-012-CD"], .75, 1, 0.)
    assert decision(reading, reading, .70, .85).published == reading.text
    assert decision(reading, reading, .80, .85).published is None
    assert decision(reading, reading, .70, .30).published is None
    assert normalized_text("ab-01•cd") == "AB01CD"


def test_small_or_missing_crop_can_abstain_before_calling_ocr():
    assert prepare(None, "native") is None
    assert prepare(np.zeros((3, 14, 3), dtype=np.uint8), "opencv") is None
