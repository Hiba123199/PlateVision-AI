"""Calibrate PaddleOCR reliability on validation and confirm on frozen external photos."""

from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from threadpoolctl import threadpool_limits

from src.detection.detector import PlateDetector
from src.detection.plate_extractor import crop_plate_from_original
from src.evaluation.detection_eval import compute_iou_xyxy
from src.evaluation.global_eval import levenshtein_sdi
from src.preprocessing.dataset_explorer import compute_dhash
from src.recognition.evaluate_plate_ocr import _reference, _timings
from src.recognition.ocr_reliability import VARIANTS, choose_reading, equal_views, read_view, variant
from src.recognition.plate_ocr import decision, make_engine
from src.recognition.run_coverage import paired_cer_interval
from src.utils import load_config, resolve_path


def _ms(started):
    return (perf_counter()-started)*1000


def _pair_crop(detector, image, expected, config):
    started = perf_counter()
    boxes,_ = detector.detect(image)
    detector_ms = _ms(started)
    closest = max(boxes,key=lambda d:compute_iou_xyxy(d["bbox_xyxy"],expected),default=None)
    iou = compute_iou_xyxy(closest["bbox_xyxy"],expected) if closest else 0.
    if iou<config["evaluation"]["iou_match_threshold"]:
        return None, {"matched":False,"iou":iou,"confidence":0.,"detector_ms":detector_ms,"crop_ms":0.}
    started = perf_counter()
    params = config["plate_extraction"]
    crop, coords = crop_plate_from_original(image,closest["bbox_xyxy"],params["padding_px"],params["min_crop_size"])
    return crop, {"matched":crop is not None,"iou":iou,"confidence":closest["confidence"],
                  "bbox_xyxy":coords,"detector_ms":detector_ms,"crop_ms":_ms(started)}


def _recognize(crop,engine,modes):
    views = {}
    stages = {}
    costs = {}
    for mode in modes:
        started = perf_counter()
        stages[mode] = variant(crop,mode)
        costs[mode] = _ms(started)
    for mode in modes:
        same = mode!="native" and equal_views(stages["native"],stages[mode])
        read = read_view(engine, stages[mode], costs[mode], same)
        views[mode] = read
    return views


def _chosen(row, name):
    views,confidence = row["views"],row["confidence"]
    primary,opencv = views["native"],views["opencv"]
    if name=="active":
        reading = decision(primary.reading,opencv.reading,.90,confidence)
        used = ["native","opencv"]
    else:
        alternate = views[name]
        # No second OCR run is needed for an identical input. Fall back to the independent OpenCV view.
        view = opencv if alternate.identical_to_native else alternate
        used = ["native", "opencv" if alternate.identical_to_native else name]
        reading = choose_reading(primary,view,confidence,row.get("verified_format"))
    elapsed = sum(views[key].reading.cpu_ms+views[key].preprocess_ms for key in used)
    if name=="active":
        elapsed -= primary.evidence_ms+opencv.evidence_ms
    if name not in ("active","opencv") and views[name].identical_to_native:
        elapsed += views[name].preprocess_ms
    return reading,elapsed,used


def _metrics(rows,key):
    decisions = [_chosen(r,key) for r in rows]
    texts = [values[0].prediction for values in decisions]
    accepted = [(value[0].published,row["text"]) for row,value in zip(rows,decisions,strict=True)
                if value[0].published is not None]
    n = len(rows)
    errors = [levenshtein_sdi(v,r["text"]) for r,v in zip(rows,texts,strict=True)]
    edits,s,d,i = np.sum(errors,axis=0).tolist()
    correct = sum(pred==truth for pred,truth in accepted)
    return {"views":n,"registrations":len({r["text"] for r in rows}),"matched":sum(r["matched"] for r in rows),
            "exact":sum(r["text"]==v for r,v in zip(rows,texts,strict=True)),
            "any_exact":len({r["text"] for r,v in zip(rows,texts,strict=True) if r["text"]==v}),
            "cer":edits/sum(len(r["text"]) for r in rows),"edits":edits,"substitutions":s,"deletions":d,"insertions":i,
            "accepted":len(accepted),"correct_accepted":correct,"wrong_accepted":len(accepted)-correct,
            "accepted_accuracy":correct/len(accepted) if accepted else None,"coverage":len(accepted)/n,
            "matched_recognition_cpu":_timings([v[1] for r,v in zip(rows,decisions,strict=True) if r["matched"]]),
            "end_to_end_cpu":_timings([r["detector_ms"]+r["crop_ms"]+v[1]
                                       for r,v in zip(rows,decisions,strict=True)]),
            "reasons":dict(Counter(k for value in decisions for k in value[0].reasons))}


def _single_metrics(rows,mode):
    readings = [r["views"][mode] for r in rows]
    edits = [levenshtein_sdi(v.reading.text,r["text"])[0] for r,v in zip(rows,readings,strict=True)]
    return {"exact":sum(r["text"]==v.reading.text for r,v in zip(rows,readings,strict=True)),
            "cer":sum(edits)/sum(len(r["text"]) for r in rows),
            "cpu":_timings([v.reading.cpu_ms+v.preprocess_ms for r,v in zip(rows,readings,strict=True) if r["matched"]])}


def _paired(rows, selected):
    texts = [[_chosen(r,key)[0].prediction for r in rows] for key in ("active",selected)]
    return paired_cer_interval(*texts,rows,42)


def _make_row(detector, engine, config, image, ref, modes):
    crop, details = _pair_crop(detector,image,ref["bbox_xyxy"],config)
    return {**ref,**details,"views":_recognize(crop,engine,modes)}


def _export(rows,selected,description):
    out = []
    for row in rows:
        base = {k:v for k,v in row.items() if k!="views"}
        comparisons = {}
        for label,key in (("active","active"),("candidate",selected)):
            outcome,duration,used = _chosen(row,key)
            comparisons[label] = {**asdict(outcome),"two_view_ms":duration,"used":used}
        out.append({**base,"scope":description,"decisions":comparisons,
                    "reads":{mode:asdict(value) for mode,value in row["views"].items()}})
    return out


def _eligible(baseline, candidate):
    return {
        "no_loss_exact": candidate["any_exact"]>=baseline["any_exact"],
        "no_loss_cer": candidate["cer"]<=baseline["cer"],
        "no_more_false_accepts": candidate["wrong_accepted"]<=baseline["wrong_accepted"],
        "coverage_within_5_points": candidate["coverage"]>=baseline["coverage"]-.05,
        "more_correct_or_fewer_wrong": (candidate["correct_accepted"]>baseline["correct_accepted"]
                                       or candidate["wrong_accepted"]<baseline["wrong_accepted"]),
    }


def run():
    config = load_config()
    config = {**config,"yolo":{**config["yolo"],"device":"cpu","cpu_threads":2}}
    cv2.setNumThreads(1)
    detector = PlateDetector(config=config)
    engine = make_engine("paddleocr",2)
    original = resolve_path(config["paths"]["raw_images_dir"])
    reports = resolve_path(config["paths"]["reports_dir"])
    extdir = resolve_path("results/validation/paddle_reliability_external")
    refs = _reference(config)
    calibration = [r for r in refs if r["partition"]=="calibration"]
    confirmation = [r for r in refs if r["partition"]=="confirmation"]
    def load(ref):
        image = cv2.imread(str(original/(ref["stem"]+".png")))
        if image is None:
            raise FileNotFoundError(ref["stem"])
        return image

    warm = load(calibration[0])
    boxes,_ = detector.detect(warm)
    if boxes:
        crop,_ = crop_plate_from_original(warm,boxes[0]["bbox_xyxy"])
        if crop is not None:
            engine.read(crop)
    development = [_make_row(detector,engine,config,load(r),{**r,"bbox_xyxy":r["gt_bbox"]},VARIANTS)
                   for r in calibration]
    mode_metrics = {m:_single_metrics(development,m) for m in VARIANTS}
    alternatives = {m:_metrics(development,m) for m in VARIANTS if m!="native"}
    def rank(mode):
        value = alternatives[mode]
        return (value["correct_accepted"]-2*value["wrong_accepted"],value["any_exact"],-value["cer"])
    selected = max(alternatives,key=rank)
    print("Sélecteur figé en calibration :",selected,flush=True)
    freeze = {"auxiliary_view":selected,"calibration_ids":sorted({r["text"] for r in development}),
              "min_native_score":.90,"min_aux_score":.85,"min_token_peak":.72,"min_confusable_gap":.23}
    (reports/"paddle_reliability_frozen_policy.json").write_text(json.dumps(freeze,indent=2),encoding="utf-8")
    allowed = tuple(dict.fromkeys(("native","opencv",selected)))
    historical = [_make_row(detector,engine,config,load(r),{**r,"bbox_xyxy":r["gt_bbox"]},allowed)
                  for r in confirmation]
    manifest = json.loads((extdir/"references.json").read_text(encoding="utf-8"))
    historical_ids = {r["text"] for r in refs}
    prior_external = resolve_path("results/validation/app_ocr_external/references.json")
    historical_ids.update(r["reference"] for r in json.loads(prior_external.read_text(encoding="utf-8"))
                          if r.get("reference"))
    if len({r["text"] for r in manifest})!=len(manifest) or historical_ids.intersection(r["text"] for r in manifest):
        raise ValueError("The external lot contains a known or repeated registration.")
    manifest_data = json.loads((resolve_path(config["paths"]["processed_dir"])/"split_manifest.json").read_text())
    known = [row for split in ("train","val") for row in manifest_data["splits"][split]["items"]]
    known_md5 = {row["md5"] for row in known}
    known_dhash = {row["dhash"] for row in known}
    external = []
    for r in manifest:
        path = extdir/r["file"]
        raw = path.read_bytes()
        if hashlib.md5(raw).hexdigest() in known_md5:
            raise ValueError(f"An external photo duplicates Kaggle: {path.name}")
        image = cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Unreadable image: {path.name}")
        if compute_dhash(image) in known_dhash:
            raise ValueError(f"An external photo has a Kaggle perceptual duplicate: {path.name}")
        h,w = image.shape[:2]
        target = np.multiply(r["bbox_normalized"],[w,h,w,h]).tolist()
        external.append(_make_row(detector,engine,config,image,{**r,"bbox_xyxy":target},allowed))
    result = {}
    for name,rows in (("calibration",development),("historical_confirmation",historical),("external",external)):
        base,candidate = _metrics(rows,"active"),_metrics(rows,selected)
        interval = _paired(rows,selected)
        result[name] = {"active":base,"candidate":candidate,"mean_group_cer_delta_ci95":interval,
                        "eligibility":_eligible(base,candidate)}
    independent = result["external"]
    gate = (all(independent["eligibility"].values()) and
            all(result["historical_confirmation"]["eligibility"].values()) and
            (independent["mean_group_cer_delta_ci95"][1]<0 or
             independent["candidate"]["wrong_accepted"]<independent["active"]["wrong_accepted"]))
    payload = {"selected":selected,"calibration_single_views":mode_metrics,"calibration_candidates":alternatives,
               "evaluation":result,"gate_passed":gate,
               "per_image":[*_export(development,selected,"calibration"),
                            *_export(historical,selected,"historical_confirmation"),*_export(external,selected,"external")]}
    (reports/"paddle_reliability_evaluation.json").write_text(json.dumps(payload,ensure_ascii=False,indent=2),
                                                           encoding="utf-8")
    print(json.dumps({"selected":selected,"evaluation":result,"gate_passed":gate}),flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=2):
        run()
