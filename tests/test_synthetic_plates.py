"""Checks for label verification, rendering reproducibility and the promotion gate."""

from types import SimpleNamespace

import numpy as np

from src.recognition.run_synthetic import can_promote, enrichment_order
from src.recognition.synthetic_plates import RenderedPlate, font_files, render_plate, verified_segments


def test_verified_labels_follow_pixel_ground_truth_and_reject_fused_glyphs():
    ids = np.zeros((60, 100), dtype=np.uint8)
    ids[13:45, 14:33] = 1
    ids[14:47, 46:67] = 2
    rendered = RenderedPlate(np.zeros((60, 100, 3), dtype=np.uint8), ids, "QZ", "dark_on_light", {})
    glyph = np.tile(np.arange(32, dtype=np.uint8) * 8, (32, 1))
    seg = SimpleNamespace(
        gray=ids, polarity="dark_on_light",
        char_bboxes=[[46, 14, 21, 33], [14, 13, 53, 34], [14, 13, 8, 32]],
        char_images_32=[glyph, glyph, glyph],
    )
    result = verified_segments(rendered, seg)
    assert [(entry.label, entry.index) for entry in result] == [("Z", 2)]

    seg.char_bboxes = [[46, 14, 21, 33], [46, 14, 21, 33]]
    seg.char_images_32 = [glyph, glyph]
    assert verified_segments(rendered, seg) == []
    seg.polarity = "light_on_dark"
    assert verified_segments(rendered, seg) == []


def test_render_reproducibly_preserves_character_ids_after_geometry_and_compression():
    font = font_files()[0]
    left = render_plate(np.random.default_rng(91), font, "Q")
    right = render_plate(np.random.default_rng(91), font, "Q")
    assert "Q" in left.text
    assert left.image.shape[:2] == left.ids.shape
    assert np.array_equal(left.image, right.image)
    assert np.array_equal(left.ids, right.ids)
    assert set(np.unique(left.ids)).issubset(set(range(len(left.text) + 1)))
    assert left.text.index("Q") + 1 in np.unique(left.ids)


def test_enrichment_prioritizes_underrepresented_classes():
    real = np.asarray([0, 0, 0, 0, 0, 1])
    synthetic = np.repeat([0, 1, 2], 6)
    order = enrichment_order(real, synthetic, 42)
    assert set(synthetic[order[:3]]) == {0, 1, 2}
    assert np.all(np.bincount(synthetic[order[:9]]) == 3)
    assert synthetic[order[9]] == 2
    assert all(synthetic[index] != 0 for index in order[9:13])


def test_more_exact_views_without_a_new_confirmation_registration_cannot_promote():
    old = {"group_exact": .20, "group_cer": .5, "registrations_any_exact": 2}
    higher = {"group_exact": .35, "group_cer": .4, "registrations_any_exact": 3}
    repeated_only = {"group_exact": .35, "group_cer": .4, "registrations_any_exact": 2}
    baseline = {name: old for name in ("selection", "confirmation", "all")}
    candidate = {"selection": higher, "confirmation": repeated_only, "all": higher}
    assert not can_promote(candidate, baseline, [-.2, -.1])
    candidate["confirmation"] = higher
    assert can_promote(candidate, baseline, [-.2, -.1])
    assert not can_promote(candidate, baseline, [-.2, .01])
