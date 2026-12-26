"""An opt-in PaddleOCR reliability candidate with literal readings and abstention."""

from dataclasses import dataclass
from time import perf_counter
import re

import cv2
import numpy as np

from src.recognition.plate_ocr import (
    OCRDecision, PreparedPlate, SequenceReading, _scale, ctc_labels, decode_ctc, normalized_text, prepare,
)
from src.segmentation.layout_segmenter import _rectify


VARIANTS = ("native","opencv","rectification","clahe","agrandi","debruite")
AMBIGUOUS = ("0OGQD","1IL","2Z","5S","6G","8B")
FR_SIV = re.compile(r"[A-Z]{2}[0-9]{3}[A-Z]{2}\Z")


@dataclass
class Evidence:
    symbol: str
    peak: float
    ambiguous_with: str | None
    margin: float


@dataclass
class ViewReading:
    reading: SequenceReading
    evidence: list[Evidence]
    preprocess_ms: float
    identical_to_native: bool
    evidence_ms: float = 0.


def variant(crop, mode):
    if mode in ("native","opencv"):
        return prepare(crop,mode)
    if crop is None or min(crop.shape[:2])<4:
        return None
    geometry = "none"
    if mode=="rectification":
        h,w = crop.shape[:2]
        image,_,geometry = _rectify(crop,(0,0,w-1,h-1))
        image = _scale(image)
    elif mode=="clahe":
        image = _scale(crop)
        l,a,b = cv2.split(cv2.cvtColor(image,cv2.COLOR_BGR2LAB))
        detail = cv2.createCLAHE(1.6,(8,4)).apply(l)
        image = cv2.cvtColor(cv2.merge([cv2.addWeighted(l,.63,detail,.37,0),a,b]),cv2.COLOR_LAB2BGR)
    elif mode=="agrandi":
        h,w = crop.shape[:2]
        scale = min(800/w,128/h,max(1,96/h))
        image = cv2.resize(crop,(max(1,round(w*scale)),max(1,round(h*scale))),
                           interpolation=cv2.INTER_LANCZOS4 if scale>1 else cv2.INTER_AREA)
    elif mode=="debruite":
        image = _scale(cv2.bilateralFilter(crop,5,20,3))
    else:
        raise ValueError(f"Unknown view: {mode}")
    return PreparedPlate(image,[image],geometry,(0,0))


def ctc_evidence(probability, symbols):
    """Inspect alternative confusable classes at the best frame of each emitted run."""
    alphabet = ctc_labels(probability,symbols)
    path = probability.argmax(axis=-1)
    changes = np.r_[0,np.flatnonzero(path[1:]!=path[:-1])+1,len(path)]
    normalized = [normalized_text(item) for item in alphabet]
    evidence = []
    for start,stop in zip(changes,changes[1:]):
        index = path[start]
        letter = normalized[index]
        if len(letter)!=1:
            continue
        t = start+int(np.argmax(probability[start:stop,index]))
        peak = float(probability[t,index])
        rivals = set().union(*(set(group) for group in AMBIGUOUS if letter in group))-{letter}
        rival_candidates = [i for i,c in enumerate(normalized) if c in rivals]
        if rival_candidates:
            rival = max(rival_candidates,key=lambda i:probability[t,i])
            evidence.append(Evidence(letter,peak,normalized[rival],peak-float(probability[t,rival])))
        else:
            evidence.append(Evidence(letter,peak,None,peak))
    return evidence


def equal_views(first, second):
    return (first is not None and second is not None and len(first.lines)==len(second.lines)
            and all(np.array_equal(a,b) for a,b in zip(first.lines,second.lines,strict=True)))


def read_view(engine, stage, preprocess_ms, identical=False):
    if stage is None:
        return ViewReading(SequenceReading("",[],0.,0,0.),[],preprocess_ms,identical)
    started = perf_counter()
    raw, scores, evidence = [],[],[]
    evidence_ms = 0.
    for line in stage.lines:
        probability = engine.probability(line)
        text,score = decode_ctc(probability,engine.symbols)
        raw.append(text)
        scores.append(score)
        evidence_start = perf_counter()
        evidence.extend(ctc_evidence(probability,engine.symbols))
        evidence_ms += (perf_counter()-evidence_start)*1000
    return ViewReading(SequenceReading(normalized_text("".join(raw)),raw,min(scores),len(raw),
                                       (perf_counter()-started)*1000),evidence,preprocess_ms,identical,evidence_ms)


def _quality(view):
    if not view.reading.text or not view.evidence:
        return 0.
    return .5*view.reading.confidence + .5*min(item.peak for item in view.evidence)


def choose_reading(primary, secondary, confidence, verified_format=None):
    """Select an emitted sequence verbatim. Format and confidence only authorize abstention."""
    first,second = primary.reading,secondary.reading
    alternative = not secondary.identical_to_native and (
        (not first.text and bool(second.text))
        or (3<=len(second.text)<=12 and _quality(secondary)>_quality(primary)+.10)
    )
    selected = second if alternative else first
    reasons = []
    if not selected.text:
        reasons.append("lecture_vide")
    elif not 3<=len(selected.text)<=12:
        reasons.append("longueur_atypique")
    if not np.isfinite(confidence) or confidence<.40:
        reasons.append("detection_fragile")
    if secondary.identical_to_native:
        reasons.append("vues_identiques")
    if first.text!=second.text:
        reasons.append("vues_en_desaccord")
    if any(not np.isfinite(v) for v in (first.confidence,second.confidence)) or (
            first.confidence<.90 or second.confidence<.85):
        reasons.append("score_ocr_faible")
    for view in (primary,secondary):
        if not view.evidence or "".join(e.symbol for e in view.evidence)!=view.reading.text or any(
                not np.isfinite(e.peak) or e.peak<.72 for e in view.evidence):
            reasons.append("caractere_faible")
            break
    if any(e.ambiguous_with and (not np.isfinite(e.margin) or e.margin<.23)
           for view in (primary,secondary) for e in view.evidence):
        reasons.append("classe_proche")
    if verified_format=="FR_SIV" and selected.text and not FR_SIV.fullmatch(selected.text):
        reasons.append("format_verifie_incompatible")
    return OCRDecision(selected.text,selected.text if not reasons else None,
                       "a_verifier" if reasons else "lecture_proposee",reasons,selected.confidence)
