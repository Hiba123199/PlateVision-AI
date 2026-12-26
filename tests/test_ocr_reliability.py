import numpy as np

from src.recognition.ocr_reliability import Evidence, ViewReading, choose_reading, ctc_evidence
from src.recognition.plate_ocr import SequenceReading


def reading(text, peak=.99, gap=.98, identical=False):
    return ViewReading(
        SequenceReading(text, [text], .96, 1, 0.0),
        [Evidence(c, peak, "G" if c=="0" else None, gap) for c in text],
        0.0,
        identical,
    )


def test_close_zero_g_veto_keeps_original_prediction():
    a = reading("P055585", gap=.08)
    b = reading("P055585")
    result = choose_reading(a, b, .88)
    assert result.prediction == "P055585"
    assert result.published is None
    assert "classe_proche" in result.reasons


def test_regime_is_explicit_and_never_repairs_a_character():
    a = reading("A0123BC")
    assert choose_reading(a, a, .9).published == "A0123BC"
    verified = choose_reading(a, a, .9, verified_format="FR_SIV")
    assert verified.prediction == "A0123BC"
    assert verified.published is None
    assert verified.reasons == ["format_verifie_incompatible"]
    correct = reading("AG123BC")
    assert choose_reading(correct, correct, .9, verified_format="FR_SIV").published == "AG123BC"


def test_veto_on_disagreement_and_duplicate_inputs():
    a = reading("AG123BC")
    b = reading("A0123BC")
    assert "vues_en_desaccord" in choose_reading(a, b, .9).reasons
    duplicate = reading("AG123BC", identical=True)
    assert "vues_identiques" in choose_reading(a, duplicate, .9).reasons


def test_evidence_retains_g_zero_distance_and_uses_same_letter_as_ctc():
    probability = np.array([[.01,.50,.49],[.01,.57,.42],[.99,.005,.005],[.02,.05,.93]])
    evidence = ctc_evidence(probability, ["0", "G"])
    assert [item.symbol for item in evidence] == ["0", "G"]
    assert np.isclose(evidence[0].margin, .15)
    assert evidence[0].ambiguous_with == "G"
