"""Unit tests for Phase 7 edit distance and Character Error Rate (CER) metrics."""

from __future__ import annotations

import pytest

from src.evaluation.global_eval import compute_cer, levenshtein_sdi


def test_levenshtein_sdi_exact_and_edits():
    assert levenshtein_sdi("MH12DE1433", "MH12DE1433") == (0, 0, 0, 0)
    dist, s, d, ins = levenshtein_sdi("1H121E1433", "MH12DE1433")
    assert dist == 2
    assert (s, d, ins) == (2, 0, 0)

    dist2, s2, d2, ins2 = levenshtein_sdi("AB12", "AB1234")
    assert dist2 == 2
    assert d2 == 2


def test_compute_cer_corpus():
    preds = ["AB12", "XYZ", ""]
    refs = ["AB12", "XYW", "1234"]
    res = compute_cer(preds, refs)
    # total edits = 0 + 1 + 4 = 5; total ref chars = 4 + 3 + 4 = 11
    assert res["total_edits"] == 5
    assert res["total_ref_chars"] == 11
    assert res["cer"] == pytest.approx(5 / 11, abs=1e-4)
