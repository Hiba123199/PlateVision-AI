"""Final non-tuning test evaluation of the frozen PlateVision recognition engines."""

import csv
import hashlib
import json
from collections import Counter
from math import sqrt
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import cv2
import numpy as np
from threadpoolctl import threadpool_limits

from app.analysis import AppRecognition
from src.evaluation.detection_eval import compute_iou_xyxy
from src.evaluation.final_ocr_protocol import OUT, digest, verify
from src.evaluation.global_eval import _load_test_references, compute_cer
from src.recognition.plate_ocr import normalized_text
from src.recognition.run_coverage import paired_cer_interval
from src.utils import load_config, resolve_path


ENGINES = ("paddleocr","easyocr","knn")


def match_plates(boxes, references, threshold):
    """Pair detections in confidence order with the best still available reference."""
    available = set(range(len(references)))
    matched = {}
    for det_index, box in enumerate(boxes):
        if not available:
            break
        index = max(sorted(available), key=lambda i: compute_iou_xyxy(box,references[i]["bbox_xyxy"]))
        iou = compute_iou_xyxy(box,references[index]["bbox_xyxy"])
        if iou >= threshold:
            matched[index] = (det_index,iou)
            available.remove(index)
    return matched


def ratio(count, total):
    return count/total if total else None


def wilson(hits,total):
    if not total:
        return None
    z = 1.959963984540054
    q = hits/total
    scale = 1+z*z/total
    center = (q+z*z/(2*total))/scale
    half = z*sqrt(q*(1-q)/total+z*z/(4*total*total))/scale
    return [max(0,center-half),min(1,center+half)]


def timings(values):
    return {"n":len(values),"mean_ms":float(np.mean(values)),"p50_ms":float(np.median(values)),
            "p95_ms":float(np.percentile(values,95))}


def _prediction(plate, name):
    if name=="knn":
        result = plate.experimental_knn
        return {"prediction":result.plate_text,"accepted":None,"status":result.status,
                "confidence":None,"review_reasons":[],"segments":len(result.characters)}
    reading = plate.ocr_results[name]
    gate = reading.decision
    return {"prediction":gate.prediction,"accepted":gate.published,"status":gate.status,
            "confidence":gate.score,"review_reasons":gate.reasons,
            "views":{key:{"text":value.text,"raw_lines":value.raw_lines,"confidence":value.confidence}
                     for key,value in reading.views.items()}}


def _empty():
    return {engine:{"prediction":"","accepted":None,"status":"unmatched",
                    "confidence":None,"review_reasons":[]} for engine in ENGINES}


def collect(config, out):
    raw = resolve_path(config["paths"]["raw_images_dir"])
    split_path = resolve_path(config["paths"]["processed_dir"])/"split_manifest.json"
    items = json.loads(split_path.read_text(encoding="utf-8"))["splits"]["test"]["items"]
    refs = _load_test_references(resolve_path(config["evaluation"]["test_references_csv"]))
    stems = {item["stem"] for item in items}
    if not set(refs).issubset(stems):
        raise ValueError("The test reference file contains a source outside the frozen partition.")
    pipeline = AppRecognition(config)
    for name in ("Cars1","Cars159"):
        warm = cv2.imread(str(raw/f"{name}.png"))
        if warm is None:
            raise FileNotFoundError(name)
        report = pipeline.predict(warm,"comparison")
        if report.engine_errors:
            raise RuntimeError(report.engine_errors)
    detect = pipeline.detector.detect
    plates, false_positives, images = [],[],[]
    threshold = config["evaluation"]["iou_match_threshold"]
    for item in items:
        stem = item["stem"]
        image_path = raw/f"{stem}.png"
        image_data = image_path.read_bytes()
        if hashlib.md5(image_data).hexdigest()!=item["md5"]:
            raise ValueError(f"Test image differs from its partition manifest: {stem}")
        image = cv2.imdecode(np.frombuffer(image_data,np.uint8),cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Unreadable original test image: {stem}")
        detector_wall = []

        def timed_detect(*args, **kwargs):
            start = perf_counter()
            result = detect(*args,**kwargs)
            detector_wall.append((perf_counter()-start)*1000)
            return result

        with patch.object(pipeline.detector,"detect",side_effect=timed_detect):
            app_result = pipeline.predict(image,"comparison")
        if app_result.engine_errors or len(detector_wall)!=1:
            raise RuntimeError(f"Incomplete comparison on {stem}: {app_result.engine_errors}")
        rows = refs.get(stem,[])
        if len(rows)!=item["num_boxes"]:
            raise ValueError(f"The text reference table and detection manifest differ for {stem}.")
        hits = match_plates([p.bbox_xyxy for p in app_result.plates],rows,threshold)
        used = {pair[0] for pair in hits.values()}
        for i, ref in enumerate(rows):
            match = hits.get(i)
            plate = app_result.plates[match[0]] if match else None
            plates.append({
                "image":stem,"plate":ref["plate_id"],"bbox_xyxy":ref["bbox_xyxy"],"gt_height_px":ref["crop_height"],
                "readability":ref["readability"],"truth":normalized_text(ref["gt_plate_text"]),
                "notes":ref["notes"],"matched":plate is not None,"iou":match[1] if match else None,
                "detection_confidence":plate.detection_confidence if plate else None,
                "detected_box":plate.bbox_xyxy if plate else None,
                "readings":{m:_prediction(plate,m) for m in ENGINES} if plate else _empty(),
            })
        for i,plate in enumerate(app_result.plates):
            if i not in used:
                false_positives.append({"image":stem,"confidence":plate.detection_confidence,
                                        "bbox_xyxy":plate.bbox_xyxy,
                                        "readings":{m:_prediction(plate,m) for m in ENGINES}})
        t = app_result.timing_ms
        shared = detector_wall[0]+t["extraction_ms"]
        images.append({"image":stem,"ground_truth":len(rows),"detections":len(app_result.plates),
                       "tp":len(hits),"fp":len(app_result.plates)-len(hits),"fn":len(rows)-len(hits),
                       "detector_ms":detector_wall[0],"extract_ms":t["extraction_ms"],
                       "preprocess_ms":t["preprocess_ms"],"compare_ms":t["total_ms"],
                       "engine_ms":{"paddleocr":t["recognition_ms"],"easyocr":t["easyocr_ms"],
                                    "knn":t["segmentation_ms"]+t["knn_ms"]},
                       "end_to_end_ms":{"paddleocr":shared+t["preprocess_ms"]+t["recognition_ms"],
                                        "easyocr":shared+t["preprocess_ms"]+t["easyocr_ms"],
                                        "knn":shared+t["segmentation_ms"]+t["knn_ms"]}})
    if len(plates)!=sum(item["num_boxes"] for item in items):
        raise RuntimeError("Some test plates were not evaluated.")
    return plates,false_positives,images,pipeline


def detection_ap(config, pipeline, out):
    opts = config["yolo"]
    # Ultralytics' standard confidence sweep for AP. Never used by recognition or runtime matching.
    metrics = pipeline.detector.model.val(
        data=str(resolve_path(opts["data_yaml"])), split="test", imgsz=opts["imgsz"],batch=opts["batch"],
        device=opts["device"],workers=opts["workers"],plots=True,save=False,project=str(out),
        name="ultralytics_ap",exist_ok=True,verbose=False,
    )
    result = metrics.results_dict
    return {"map50":float(result["metrics/mAP50(B)"]),"map50_95":float(result["metrics/mAP50-95(B)"]),
            "precision_ultralytics":float(result["metrics/precision(B)"]),
            "recall_ultralytics":float(result["metrics/recall(B)"])}


def engine_metrics(plates, false_positives, images, name):
    readable = [p for p in plates if p["readability"]=="readable"]
    matched = [p for p in readable if p["matched"]]
    predictions = [p["readings"][name]["prediction"] for p in readable]
    detected_predictions = [p["readings"][name]["prediction"] for p in matched]
    references = [p["truth"] for p in readable]
    exact = sum(p==t for p,t in zip(predictions,references,strict=True))
    group_recognized = {p["truth"] for p in readable if p["readings"][name]["prediction"]==p["truth"]}
    scoped = {"all_readable":len(readable),"matched_readable":len(matched),
              "missed_readable":len(readable)-len(matched),"exact":exact,"exact_rate":ratio(exact,len(readable)),
              "exact_rate_matched":ratio(exact,len(matched)),"CER":compute_cer(predictions,references),
              "CER_matched":compute_cer(detected_predictions,[p["truth"] for p in matched]),
              "unique_readable_registrations":len(set(references)),
              "unique_registrations_any_exact":len(group_recognized),
              "detected_predictions_nonempty":sum(bool(s) for s in detected_predictions),
              "detected_predictions_empty":sum(not s for s in detected_predictions)}
    runtime = {k:timings([row[field][name] for row in images]) for k,field in
               (("engine","engine_ms"),("end_to_end","end_to_end_ms"))}
    runtime["engine_detected_frames"] = timings([row["engine_ms"][name] for row in images if row["detections"]])
    if name=="knn":
        return {**scoped,"acceptance":None,"timings":runtime}
    accepted = [p for p in matched if p["readings"][name]["accepted"] is not None]
    correct = sum(p["readings"][name]["accepted"]==p["truth"] for p in accepted)
    rejected = [p for p in matched if p["readings"][name]["accepted"] is None]
    gate = {
        "accepted":len(accepted),"correct":correct,"wrong":len(accepted)-correct,"rejected_detected":len(rejected),
        "no_detection":len(readable)-len(matched),"accuracy":ratio(correct,len(accepted)),
        "accuracy_ci95_wilson":wilson(correct,len(accepted)),"coverage_all_readable":ratio(len(accepted),len(readable)),
        "coverage_matched_readable":ratio(len(accepted),len(matched)),
        "accepted_matched_unscored":sum(p["matched"] and p["readability"]!="readable"
                                       and p["readings"][name]["accepted"] is not None for p in plates),
        "accepted_false_positives":sum(p["readings"][name]["accepted"] is not None for p in false_positives),
        "all_detection_outputs_accepted":sum(p["matched"] and p["readings"][name]["accepted"] is not None
                                             for p in plates)
                                        +sum(p["readings"][name]["accepted"] is not None for p in false_positives),
        "reasons_detected_readable":dict(Counter(reason for p in rejected
                                                for reason in p["readings"][name]["review_reasons"])),
    }
    gate["all_detection_outputs_rejected"] = sum(row["detections"] for row in images)-gate["all_detection_outputs_accepted"]
    return {**scoped,"acceptance":gate,"timings":runtime}


def summarize(config, freeze, plates, false_positives, images, ap):
    tp,fp,fn = (sum(r[key] for r in images) for key in ("tp","fp","fn"))
    detection = {"tp":tp,"fp":fp,"fn":fn,"precision":ratio(tp,tp+fp),"recall":ratio(tp,tp+fn),
                 "f1":ratio(2*tp,2*tp+fp+fn),"iou_threshold":config["evaluation"]["iou_match_threshold"],
                 "score_threshold":config["yolo"]["conf_threshold"],"nms_iou":config["yolo"]["iou_threshold"],
                 "images_without_detections":sum(not r["detections"] for r in images),
                 "cpu_ms":timings([r["detector_ms"] for r in images]),**ap}
    engines = {m:engine_metrics(plates,false_positives,images,m) for m in ENGINES}
    readable = [r for r in plates if r["readability"]=="readable"]
    split_height = config["evaluation"]["small_plate_max_height_px"]
    size = {}
    for tag,rows in (("small",[r for r in readable if r["gt_height_px"]<=split_height]),
                     ("larger",[r for r in readable if r["gt_height_px"]>split_height])):
        size[tag] = {"n":len(rows),"matched":sum(r["matched"] for r in rows),
                     "paddle_exact":sum(r["readings"]["paddleocr"]["prediction"]==r["truth"] for r in rows),
                     "paddle_accepted":sum(r["readings"]["paddleocr"]["accepted"] is not None for r in rows),
                     "paddle_cer": compute_cer([r["readings"]["paddleocr"]["prediction"] for r in rows],
                                              [r["truth"] for r in rows])}
    paired = {}
    for base in ("easyocr","knn"):
        paired[f"paddleocr_minus_{base}_mean_group_cer_ci95"] = paired_cer_interval(
            [r["readings"][base]["prediction"] for r in readable],
            [r["readings"]["paddleocr"]["prediction"] for r in readable],
            [{"text":r["truth"]} for r in readable],42)
    return {"frozen_utc":freeze["frozen_utc"],"split":"test","images":len(images),"reference_plates":len(plates),
            "reference_statuses":dict(Counter(r["readability"] for r in plates)),"readable":len(readable),
            "detection":detection,"recognition":engines,"paired_confirmation":paired,
            "size_analysis_height_px":split_height,"size_analysis":size,
            "plates":plates,"false_positives":false_positives,"per_image":images}


def csv_tables(out, summary):
    rows = []
    for p in summary["plates"]:
        for engine in ENGINES:
            r = p["readings"][engine]
            rows.append({"image":p["image"],"plate":p["plate"],"readability":p["readability"],"reference":p["truth"],
                         "matched":p["matched"],"iou":p["iou"],"yolo_confidence":p["detection_confidence"],
                         "model":engine,"prediction":r["prediction"],"accepted":r["accepted"],"status":r["status"],
                         "ocr_confidence":r["confidence"],"reasons":"|".join(r["review_reasons"])})
    for name, records in (("plates",rows),("images",summary["per_image"]),("false_positives",summary["false_positives"])):
        if records:
            with (out/f"{name}.csv").open("w",encoding="utf-8-sig",newline="") as handle:
                writer = csv.DictWriter(handle,fieldnames=list(records[0]),delimiter=";")
                writer.writeheader()
                writer.writerows(records)


def main():
    manifest = verify()
    out = resolve_path(OUT)
    config = load_config()
    cv2.setNumThreads(1)
    with threadpool_limits(limits=config["yolo"]["cpu_threads"]):
        plates, false_positives, images, pipeline = collect(config,out)
        print(f"Test figé : {len(images)} images, {len(plates)} annotations",flush=True)
        ap = detection_ap(config,pipeline,out)
    verify()
    result = summarize(config,manifest,plates,false_positives,images,ap)
    result["test_references_sha256"] = digest(resolve_path(config["evaluation"]["test_references_csv"]))
    (out/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    csv_tables(out,result)
    print(json.dumps({k:result[k] for k in ("reference_statuses","detection","recognition")},ensure_ascii=False),flush=True)


if __name__=="__main__":
    main()
