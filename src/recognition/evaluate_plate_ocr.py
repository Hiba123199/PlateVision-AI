"""Benchmark sequence OCR on existing Kaggle validation groups, without opening test."""

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import asdict
import hashlib
from html import escape
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from threadpoolctl import threadpool_limits

from src.detection.plate_extractor import crop_plate_from_original
from src.evaluation.detection_eval import compute_iou_xyxy
from src.evaluation.global_eval import levenshtein_sdi
from src.recognition.pipeline import PlateRecognitionPipeline
from src.recognition.plate_ocr import ModernPlatePipeline, decision, make_engine, prepare, read_prepared
from src.recognition.run_coverage import paired_cer_interval
from src.recognition.run_diagnostic import _png_tag
from src.recognition.run_synthetic import plate_metrics
from src.recognition.validation_optimizer import _model_hash
from src.segmentation.char_segmenter import segment_plate
from src.segmentation.evaluate_layout import PAGE
from src.utils import load_config, resolve_path


MODES = ("native","opencv")
ENGINES = ("easyocr","paddleocr")


def _ms(start):
    return (perf_counter()-start)*1000


def _timings(values):
    if not values:
        return {}
    p50,p95 = np.percentile(values,[50,95])
    return {"n":len(values),"p50_ms":float(p50),"p95_ms":float(p95)}


def _reference(config):
    root = resolve_path(config["plate_extraction"]["ground_truth_dir"])
    with (root/"val_plate_references.csv").open(newline="",encoding="utf-8-sig") as stream:
        refs = [row for row in csv.DictReader(stream) if row["status"]=="readable" or row["plate"]=="Cars2_gt_0"]
    meta = json.loads((root/"metadata.json").read_text(encoding="utf-8"))
    values = {Path(row["crop_file"]).stem:row for row in meta["splits"]["val"]["plates"]}
    characters = resolve_path(config["paths"]["characters_dir"])
    reserved = json.loads((characters/"manual_reference_segmentation_holdout.json").read_text(encoding="utf-8"))
    heldout = {row["text"] for row in reserved["plates"]}
    for row in refs:
        name = row["plate"]
        if name not in values:
            raise ValueError(f"Missing validation source: {name}")
        row["stem"] = values[name]["stem"]
        row["gt_bbox"] = values[name]["bbox_xyxy"]
        if row["status"]!="readable":
            row["partition"] = "qualitative"
        elif row["text"] in heldout or hashlib.sha256(row["text"].encode()).digest()[0]%3==0:
            row["partition"] = "confirmation"
        else:
            row["partition"] = "calibration"
    return refs


def _baseline(pipeline,crop):
    if crop is None or crop.shape[0]<pipeline.min_plate_height or crop.shape[1]<pipeline.min_plate_width:
        return "",0
    seg = segment_plate(crop,pipeline.config)
    seg,votes,_ = pipeline.recognize_plate_segments(seg)
    return "".join(vote.char for vote in votes),len(seg.char_bboxes)


def _gather(config,pipeline,refs):
    raw = resolve_path(config["paths"]["raw_images_dir"])
    by_image = defaultdict(list)
    for i,ref in enumerate(refs):
        by_image[ref["stem"]].append(i)
    outcomes = [None]*len(refs)
    crops = [None]*len(refs)
    for stem,indexes in by_image.items():
        image = cv2.imread(str(raw/(stem+".png")))
        if image is None:
            raise FileNotFoundError(stem)
        time0 = perf_counter()
        detections,_ = pipeline.detector.detect(image)
        yolo_ms = _ms(time0)
        candidates = [(compute_iou_xyxy(det["bbox_xyxy"],refs[i]["gt_bbox"]),i,j)
                      for i in indexes for j,det in enumerate(detections)]
        used_rows,used_detections = set(),set()
        for i in indexes:
            outcomes[i] = {"yolo_ms":yolo_ms,"confidence":0.,"iou":0.,"bbox_xyxy":None,
                           "crop_size":None,"extract_ms":0.,"knn_ms":0.,"knn":"","segments":0}
        for iou,i,j in sorted(candidates,reverse=True):
            if iou<config["evaluation"]["iou_match_threshold"]:
                break
            if i in used_rows or j in used_detections:
                continue
            used_rows.add(i)
            used_detections.add(j)
            item = detections[j]
            started = perf_counter()
            crop,box = crop_plate_from_original(image,item["bbox_xyxy"],pipeline.padding_px,pipeline.min_crop_size)
            extract_ms = _ms(started)
            started = perf_counter()
            pred,segments = _baseline(pipeline,crop)
            outcomes[i].update({"confidence":item["confidence"],"iou":iou,"bbox_xyxy":box,
                                "crop_size":list(crop.shape[:2][::-1]) if crop is not None else None,
                                "extract_ms":extract_ms,"knn_ms":_ms(started),"knn":pred,"segments":segments})
            crops[i] = crop
    return outcomes,crops


def _errors(values,refs,indices):
    a,b,c,d = np.array([levenshtein_sdi(values[i],refs[i]["text"]) for i in indices]).sum(axis=0).tolist()
    return {"edits":a,"substitutions":b,"deletions":c,"insertions":d}


def _evaluate(values,refs,partitions):
    metrics = plate_metrics(values,refs,partitions)
    for name,indices in partitions.items():
        metrics[name].update(_errors(values,refs,indices))
    return metrics


def _confidence(rows,mode,threshold,outcomes,refs,indices):
    other = "native" if mode=="opencv" else "opencv"
    decisions = [decision(rows[mode][i],rows[other][i],threshold,outcomes[i]["confidence"]) for i in indices]
    accepted = [(i,d) for i,d in zip(indices,decisions,strict=True) if d.published]
    correct = sum(d.published==refs[i]["text"] for i,d in accepted)
    return {"accepted":len(accepted),"correct":correct,"views":len(indices),
            "coverage":len(accepted)/len(indices),"accuracy_when_accepted":correct/len(accepted) if accepted else None,
            "wrong_published":[{"plate":refs[i]["plate"],"prediction":d.published,"truth":refs[i]["text"]}
                               for i,d in accepted if d.published!=refs[i]["text"]],
            "reasons":dict(Counter(reason for d in decisions for reason in d.reasons))}


def _pick_threshold(rows,mode,outcomes,refs,indices):
    trials = []
    for threshold in (.45,.55,.65,.75,.85,.90,.95):
        score = _confidence(rows,mode,threshold,outcomes,refs,indices)
        trials.append((threshold,score))
    valid = [(threshold,row) for threshold,row in trials
             if row["accepted"]>=4 and row["accuracy_when_accepted"]>=.90]
    return max(valid,key=lambda a:(a[1]["accepted"],a[1]["accuracy_when_accepted"],a[0]))[0] if valid else 1.01


def _gallery(refs,outcomes,crops,prepared,readings,settings,path):
    page = [PAGE,"<h2>Plaques et lectures OCR</h2><p>Cars2 est présenté sans transcription certifiée.</p>"]
    for i,ref in enumerate(refs):
        target = ref["text"] or "référence incertaine"
        page.append(f'<article><h2>{ref["plate"]} · {escape(target)}</h2>'
                    f'<p>{ref["partition"]} · YOLO {outcomes[i]["confidence"]:.1%} · '
                    f'HOG + K-NN {escape(outcomes[i]["knn"]) or "∅"}</p>')
        if crops[i] is not None:
            image = prepared["opencv"][i]
            page.append(_png_tag(crops[i],"Crop YOLO")+_png_tag(image.image,"Crop prétraité par OpenCV"))
        else:
            page.append("<p>Aucune détection appariée.</p>")
        for engine,options in readings.items():
            detail = []
            for mode,rows in options.items():
                row = rows[i]
                detail.append(f'{mode} · {escape(row.text) or "∅"} · score {row.confidence:.3f}')
            mode,threshold = settings[engine]["mode"],settings[engine]["threshold"]
            alternate = "native" if mode=="opencv" else "opencv"
            gate = decision(options[mode][i],options[alternate][i],threshold,outcomes[i]["confidence"])
            page.append(f'<p><b>{engine}</b> · {" / ".join(detail)} · {gate.status}</p>')
        page.append("</article>")
    path.write_text("\n".join(page)+"</html>",encoding="utf-8")


def benchmark():
    original_config = load_config()
    config = {**original_config,"yolo":{**original_config["yolo"],"device":"cpu","cpu_threads":2}}
    cv2.setNumThreads(1)
    pipeline = PlateRecognitionPipeline(config=config)
    reports = resolve_path(config["paths"]["reports_dir"])
    fingerprints = {"yolo":_model_hash(pipeline.detector.weights_path),"knn":_model_hash(pipeline.knn_path)}
    refs = _reference(config)
    part = {name:[i for i,r in enumerate(refs) if r["partition"]==name] for name in ("calibration","confirmation")}
    part["all"] = sorted(part["calibration"]+part["confirmation"])
    if {refs[i]["text"] for i in part["calibration"]} & {refs[i]["text"] for i in part["confirmation"]}:
        raise ValueError("Validation registrations overlap.")
    # Unmeasured warm-up on a validation image; only load the detector and active classifier once.
    raw = resolve_path(config["paths"]["raw_images_dir"])
    first = cv2.imread(str(raw/(refs[part["calibration"][0]]["stem"]+".png")))
    pipeline.detector.detect(first)
    outcomes,crops = _gather(config,pipeline,refs)
    print("Crops YOLO associés :",sum(crops[i] is not None for i in part["all"]),flush=True)
    prepared,prep_times = {},{}
    for mode in MODES:
        prepared[mode],prep_times[mode] = [],[]
        for crop in crops:
            started = perf_counter()
            prepared[mode].append(prepare(crop,mode))
            prep_times[mode].append(_ms(started))
    baseline = [row["knn"] for row in outcomes]
    scores = {"knn":_evaluate(baseline,refs,part)}
    readings, settings, initialization = {},{},{}
    for name in ENGINES:
        start = perf_counter()
        engine = make_engine(name)
        initialization[name] = _ms(start)
        warmup = next((prepared["native"][i] for i in part["calibration"] if prepared["native"][i] is not None),None)
        read_prepared(engine,warmup)
        readings[name] = {mode:[read_prepared(engine,p) for p in plates] for mode,plates in prepared.items()}
        scores[name] = {mode:_evaluate([row.text for row in values],refs,part)
                        for mode,values in readings[name].items()}
        def rank(mode):
            measure = scores[name][mode]["calibration"]
            return measure["group_exact"], -measure["group_cer"]
        chosen = max(MODES,key=rank)
        gate = _pick_threshold(readings[name],chosen,outcomes,refs,part["calibration"])
        settings[name] = {"mode":chosen,"threshold":gate,"uncertainty":{group:_confidence(
            readings[name],chosen,gate,outcomes,refs,ids) for group,ids in part.items()}}
        print(name,"calibré",chosen,gate,flush=True)
    def final_rank(name):
        measure = scores[name][settings[name]["mode"]]["confirmation"]
        return measure["group_exact"],-measure["group_cer"]
    winner = max(ENGINES,key=final_rank)
    timings = {"yolo":_timings([outcomes[i]["yolo_ms"] for i in part["all"]]),
               "knn_crop":_timings([outcomes[i]["knn_ms"] for i in part["all"] if crops[i] is not None]),
               "knn_total":_timings([sum(outcomes[i][k] for k in ("yolo_ms","extract_ms","knn_ms")) for i in part["all"]])}
    matched = [i for i in part["all"] if crops[i] is not None]
    for name,opts in readings.items():
        mode = settings[name]["mode"]
        costs = [sum(opts[m][i].cpu_ms+prep_times[m][i] for m in MODES) if crops[i] is not None else 0.0
                 for i in range(len(refs))]
        timings[name] = {
            "one_view_crop":_timings([opts[mode][i].cpu_ms+prep_times[mode][i] for i in matched]),
            "two_views_crop":_timings([costs[i] for i in matched]),
            "two_views_total":_timings([costs[i]+outcomes[i]["yolo_ms"]+outcomes[i]["extract_ms"] for i in part["all"]]),
            "initialization_ms":initialization[name],
        }
    selected_result = [row.text for row in readings[winner][settings[winner]["mode"]]]
    confirm = part["confirmation"]
    delta = paired_cer_interval([baseline[i] for i in confirm],[selected_result[i] for i in confirm],
                                [refs[i] for i in confirm],42)
    final = {"cpu_threads":2,"model_hashes":fingerprints,"confirmed_selected_engine":winner,
             "settings":settings,"scores":scores,"timings":timings,"matched_validation_views":len(matched),
             "confirmation_mean_group_cer_delta_ci95":delta,
             "per_plate":[{**r,**outcomes[i],
                           "prepared":{m:{"ms":prep_times[m][i],"rectification":prepared[m][i].rectification,
                                          "side_trim":prepared[m][i].side_trim} if prepared[m][i] else None for m in MODES},
                           "ocr":{name:{m:asdict(values[i]) for m,values in modes.items()}
                                  for name,modes in readings.items()}} for i,r in enumerate(refs)]}
    (reports/"plate_ocr_evaluation.json").write_text(json.dumps(final,ensure_ascii=False,indent=2),encoding="utf-8")
    _gallery(refs,outcomes,crops,prepared,readings,settings,reports/"plate_ocr_gallery.html")
    if fingerprints!={"yolo":_model_hash(pipeline.detector.weights_path),"knn":_model_hash(pipeline.knn_path)}:
        raise RuntimeError("An active model changed during the evaluation.")
    print(json.dumps({"engine":winner,"comparison":{name:scores[name][settings[name]["mode"]]["confirmation"]
                                                   for name in ENGINES}},ensure_ascii=False),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image",type=Path,help="Run the independently evaluated pipeline on one image.")
    parser.add_argument("--engine",choices=ENGINES)
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        if args.image is None:
            benchmark()
            return
        config = load_config()
        config = {**config,"yolo":{**config["yolo"],"cpu_threads":2,"device":"cpu"}}
        evaluation = json.loads((resolve_path(config["paths"]["reports_dir"])/"plate_ocr_evaluation.json")
                                .read_text(encoding="utf-8"))
        name = args.engine or evaluation["confirmed_selected_engine"]
        settings = evaluation["settings"][name]
        img = cv2.imread(str(args.image))
        if img is None:
            raise ValueError(f"Unreadable image: {args.image}")
        pipeline = ModernPlatePipeline(make_engine(name),settings["mode"],settings["threshold"],config)
        print(json.dumps(pipeline.predict(img),default=asdict,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
