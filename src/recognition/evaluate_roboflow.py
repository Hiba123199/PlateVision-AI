"""Compare independently trained HOG/K-NN data sources against the active pipeline."""

from collections import Counter, defaultdict
from html import escape
import json
from pathlib import Path
from time import perf_counter

import cv2
import joblib
import numpy as np
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

from src.detection.plate_extractor import crop_plate_from_original
from src.evaluation.detection_eval import compute_iou_xyxy
from src.recognition.audit_received_archive import oracle_validation
from src.recognition.pipeline import PlateRecognitionPipeline
from src.recognition.roboflow_characters import (
    build_corpus, estimate_stretch, normalized_plate, oracle_glyphs, quarantine, read_export,
)
from src.recognition.run_coverage import paired_cer_interval
from src.recognition.run_diagnostic import _png_tag
from src.recognition.run_manual_audit import local_polygons
from src.recognition.run_synthetic import plate_metrics, real_data
from src.recognition.train_knn import build_knn_pipeline
from src.recognition.validation_optimizer import _features, _load_validation, _model_hash
from src.segmentation.char_labeler import VALID_CLASSES
from src.segmentation.evaluate_layout import PAGE, measure, overlay, summarize
from src.segmentation.roboflow_calibration import calibrate, choose, proposals, reference_polygons
from src.utils import load_config, resolve_path


def matrices(rows, hog):
    return (_features([image for _, image in rows], hog),
            np.array([VALID_CLASSES.index(label) for label, _ in rows]))


def predict(model, classes, matrix):
    return [classes[i] for i in model.predict(matrix)] if len(matrix) else []


def classification(model, classes, label, values):
    actual = predict(model, classes, values)
    correct = sum(a == b for a,b in zip(label, actual, strict=True))
    errors = Counter(f"{a}→{b}" for a,b in zip(label, actual, strict=True) if a != b)
    return {"n": len(label), "correct": correct, "accuracy": correct / len(label),
            "macro_f1": float(f1_score(label, actual, labels=VALID_CLASSES, average="macro", zero_division=0)),
            "coverage": dict(sorted(Counter(label).items())), "top_errors": dict(errors.most_common(12))}


def feature_sequences(rows, hog):
    glyphs = [g for row in rows for g in row]
    offsets = np.cumsum([0] + [len(row) for row in rows])
    matrix = _features(glyphs, hog) if glyphs else np.empty((0, 0))
    return matrix, offsets


def decode(model, classes, data):
    matrix, offsets = data
    char = predict(model, classes, matrix)
    return ["".join(char[a:b]) for a,b in zip(offsets, offsets[1:])]


def _panels(image, expected, variants, records):
    visual = []
    for name, proposal, result in zip(("OpenCV actif", "OpenCV calibré"), variants, records, strict=True):
        view = overlay(image, expected, (30, 158, 240))
        view = overlay(view, proposal.original_boxes, (45, 209, 66))
        crops = "".join(f'<figure>{_png_tag(g, "Glyphe")}<figcaption>{i}</figcaption></figure>'
                        for i,g in enumerate(proposal.glyphs(), 1))
        visual.append(f"<section><h3>{name}</h3><p>{proposal.name} · {result['matches']}/{result['reference']}"
                      f" appariés · {result['segments']} segments</p>{_png_tag(view, 'Boîtes dans le crop')}"
                      f'<div class="glyphs">{crops}</div></section>')
    return '<div class="columns">' + "".join(visual) + "</div>"


def split_proposals(image, config, ranker, margin):
    options = proposals(image, config)
    return options[0], choose(options, ranker, margin)


def roboflow_validation(records, stretch, config, ranker, margin, hog, report):
    glyphs, full_texts = [], []
    geometry = defaultdict(list)
    sequences = defaultdict(list)
    gallery = [PAGE, "<h2>Plaques de validation Roboflow</h2>"]
    for i, record in enumerate(records):
        gray = normalized_plate(record, stretch)
        bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        expected = reference_polygons(record, gray.shape)
        base, candidate = split_proposals(bgr, config, ranker, margin)
        metrics = [measure(expected, proposal.original_boxes) for proposal in (base, candidate)]
        for name, proposal, stats in zip(("active", "calibrated"), (base, candidate), metrics, strict=True):
            geometry[name].append(stats)
            sequences[name].append(proposal.glyphs())
        glyphs.extend((label, image) for label,image,_ in oracle_glyphs(record, gray))
        full_texts.append({"text": record.text, "plate": record.file.name})
        if i < 16:
            gallery.append(f"<article><h2>{escape(record.text)}</h2>" +
                           _panels(bgr, expected, (base,candidate), metrics) + "</article>")
        if i and i % 150 == 0:
            print(f"Roboflow : {i}/{len(records)} plaques de validation", flush=True)
    report.write_text("\n".join(gallery) + "</html>", encoding="utf-8")
    return (glyphs, full_texts, {name: summarize(rows) for name,rows in geometry.items()},
            {name: feature_sequences(rows, hog) for name,rows in sequences.items()})


def kaggle_geometry(config, pipeline, ranker, margin, reports):
    root = resolve_path(config["plate_extraction"]["ground_truth_dir"])
    characters = resolve_path(config["paths"]["characters_dir"])
    manual = json.loads((characters / "manual_reference_segmentation_holdout.json").read_text(encoding="utf-8"))
    data = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    metadata = {Path(row["crop_file"]).stem: row for row in data["splits"]["val"]["plates"]}
    raw = resolve_path(config["paths"]["raw_images_dir"])
    results = defaultdict(list)
    page = [PAGE, "<h2>Immatriculations Kaggle réservées</h2>"]
    for row in manual["plates"]:
        stem = f'Cars{row["id"]}'
        reference = metadata[f"{stem}_gt_0"]["bbox_xyxy"]
        image = cv2.imread(str(raw / f"{stem}.png"))
        found, _ = pipeline.detector.detect(image)
        best = max(found, key=lambda d: compute_iou_xyxy(d["bbox_xyxy"], reference), default=None)
        if best is None or compute_iou_xyxy(best["bbox_xyxy"], reference) < config["evaluation"]["iou_match_threshold"]:
            continue
        crop, (x,y,_,_) = crop_plate_from_original(image, best["bbox_xyxy"], pipeline.padding_px,
                                                    pipeline.min_crop_size)
        if crop is None:
            continue
        dimensions = np.subtract(reference[2:], reference[:2])
        expected = np.asarray(local_polygons(row, np.array(manual["coordinate_size"]),
                                             np.subtract(reference[:2], [x, y]), dimensions, dimensions, dimensions),
                              np.float32)
        base, candidate = split_proposals(crop, pipeline.config, ranker, margin)
        metrics = [measure(expected, proposal.original_boxes) for proposal in (base,candidate)]
        for name, stats in zip(("active","calibrated"), metrics, strict=True):
            results[name].append(stats)
        page.append(f"<article><h2>{stem} · {escape(row['text'])}</h2>"
                    + _panels(crop, expected, (base,candidate), metrics) + "</article>")
    (reports / "roboflow_segmentation_kaggle.html").write_text("\n".join(page)+"</html>", encoding="utf-8")
    return {name: summarize(rows) for name,rows in results.items()}


def go():
    started = perf_counter()
    config = load_config()
    cv2.setNumThreads(1)
    reports = resolve_path(config["paths"]["reports_dir"])
    chars = resolve_path(config["paths"]["characters_dir"])
    kaggle_root = resolve_path(config["plate_extraction"]["ground_truth_dir"])
    model_path = resolve_path(config["knn"]["model_output_path"])
    active_hash = _model_hash(model_path)
    active = joblib.load(model_path)
    pipeline = PlateRecognitionPipeline(config=config)
    hog = active["hog_params"]
    root = resolve_path("data/license-plate-characters.v6i.yolov8")
    train, validation, export = read_export(root)
    print("Annotations YOLO vérifiées", {k: export[k]["usable_files"] for k in ("train", "valid")}, flush=True)
    train, validation, leakage = quarantine(train, validation, kaggle_root)
    stretch = estimate_stretch(train)
    print("Partitions et quarantaine", leakage, "aspect", round(stretch, 3), flush=True)
    old_on_disk, kaggle, groups, kaggle_chars = real_data(chars, config)
    corpus = chars / "roboflow_v6_training_crops.zip"
    roboflow, accepted = build_corpus(train, stretch, corpus)
    print("Corpus glyphes", len(kaggle), len(roboflow), flush=True)
    kx, ky = matrices([(row.label, row.image) for row in kaggle], hog)
    rx, ry = matrices(roboflow, hog)
    model_settings = active["best_params"]
    models = {"active": (active["pipeline"], active["classes"])}
    for key, x, y in (("kaggle", kx, ky), ("roboflow", rx, ry),
                      ("combined", np.concatenate([kx, rx]), np.r_[ky, ry])):
        classifier = build_knn_pipeline(**model_settings)
        classifier.fit(x, y)
        models[key] = classifier, VALID_CLASSES
    ranker, margin, calibration = calibrate(train, stretch, pipeline.config)
    print("Sélecteur OpenCV calibré", margin, flush=True)

    # No choice below is made from the confirmation predictions.
    refs, ground_crops, yolo_crops, coverage = _load_validation(config)
    heldout_titles = {row["text"] for row in json.loads(
        (chars / "manual_reference_segmentation_holdout.json").read_text(encoding="utf-8"))["plates"]}
    splits = {k: [i for i,r in enumerate(refs) if r["partition"] == k and r["text"] not in heldout_titles]
              for k in ("selection","confirmation")}
    splits["all"] = list(range(len(refs)))
    splits["manual_holdout"] = [i for i,r in enumerate(refs) if r["text"] in heldout_titles]
    assert len({i for part in ("selection","confirmation","manual_holdout") for i in splits[part]}) == len(refs)
    optical = {}
    for scenario, crops in (("reference_crop", ground_crops), ("end_to_end", yolo_crops)):
        glyphs = defaultdict(list)
        for crop in crops:
            choices = split_proposals(crop, pipeline.config, ranker, margin) if crop is not None else (None,None)
            for key, item in zip(("active","calibrated"), choices, strict=True):
                glyphs[key].append(item.glyphs() if item else [])
        optical[scenario] = {key: feature_sequences(values, hog) for key,values in glyphs.items()}

    variants, predicted = {}, {}
    for name, (model, labels) in models.items():
        for segment in (("active",) if name == "active" else ("active","calibrated")):
            key = f"{name}/{segment}"
            predicted[key] = {scenario: decode(model, labels, values[segment])
                              for scenario, values in optical.items()}
            variants[key] = {scenario: plate_metrics(texts, refs, splits)
                             for scenario,texts in predicted[key].items()}
    candidates = [k for k in variants if k != "active/active"]
    def rank(key):
        values = variants[key]["end_to_end"]["selection"]
        return (values["group_exact"], -values["group_cer"])
    # Restrict eligibility to the data sources requested for enrichment.
    selected = max((key for key in candidates if key.split("/")[0] != "kaggle"), key=rank)
    baseline = variants["active/active"]["end_to_end"]
    comparison = variants[selected]["end_to_end"]
    confirm = splits["confirmation"]
    delta_interval = paired_cer_interval([predicted["active/active"]["end_to_end"][i] for i in confirm],
                                         [predicted[selected]["end_to_end"][i] for i in confirm],
                                         [refs[i] for i in confirm], 42)
    kaggle_seg = kaggle_geometry(config, pipeline, ranker, margin, reports)
    roboflow_glyphs, robo_refs, robo_seg, robo_sequence = roboflow_validation(
        validation, stretch, pipeline.config, ranker, margin, hog, reports / "roboflow_segmentation_valid.html")
    print("Segmentation indépendante mesurée", flush=True)

    classification_sets = {"kaggle_character_val": kaggle_chars,
                           "kaggle_manual_oracle_20": oracle_validation(reports),
                           "roboflow_oracle_valid": roboflow_glyphs}
    class_results, robo_reads = {}, {}
    features = {key: ([label for label,_ in rows], _features([img for _,img in rows], hog))
                for key,rows in classification_sets.items()}
    for name, (model, labels) in models.items():
        class_results[name] = {key: classification(model, labels, truth, values)
                               for key,(truth,values) in features.items()}
        for segment in (("active",) if name == "active" else ("active","calibrated")):
            texts = decode(model, labels, robo_sequence[segment])
            robo_reads[f"{name}/{segment}"] = plate_metrics(texts, robo_refs, {"all":list(range(len(robo_refs)))})["all"]
    gate = {
        "confirmation_more_exact_registrations": comparison["confirmation"]["registrations_any_exact"] >
                                                baseline["confirmation"]["registrations_any_exact"],
        "confirmation_group_exact_better": comparison["confirmation"]["group_exact"] >
                                           baseline["confirmation"]["group_exact"],
        "confirmation_group_cer_interval_below_zero": delta_interval[1] < 0,
        "manual_holdout_group_exact_no_loss": comparison["manual_holdout"]["group_exact"] >=
                                             baseline["manual_holdout"]["group_exact"],
        "manual_holdout_geometry_no_loss": (selected.endswith("/active") or
                                            kaggle_seg["calibrated"]["f1"] >= kaggle_seg["active"]["f1"]),
        "manual_oracle_accuracy_no_loss": class_results[selected.split("/")[0]]["kaggle_manual_oracle_20"]["accuracy"]
                                         >= class_results["active"]["kaggle_manual_oracle_20"]["accuracy"],
    }
    if _model_hash(model_path) != active_hash:
        raise RuntimeError("Active model changed during the evaluation.")
    training_counts = {"kaggle": dict(sorted(Counter(row.label for row in kaggle).items())),
                       "roboflow": accepted, "combined": {c: int(np.sum(ky == i)) + accepted[c]
                                                         for i,c in enumerate(VALID_CLASSES)}}
    payload = {
        "archive": export, "quarantine": leakage, "stretch": stretch,
        "kaggle_training_on_disk": len(old_on_disk), "kaggle_training_groups": len(set(groups)),
        "training_counts": training_counts, "active_classes": [active["classes"][i] for i in
                                                                  active["pipeline"].named_steps["knn"].classes_],
        "fixed_knn": model_settings, "calibration": calibration,
        "segmentation": {"kaggle_holdout": kaggle_seg, "roboflow_valid": robo_seg},
        "classification": class_results, "kaggle_recognition": variants, "roboflow_crop_recognition": robo_reads,
        "kaggle_coverage": coverage, "kaggle_yolo_appariements": sum(c is not None for c in yolo_crops),
        "selected_using_kaggle_selection": selected, "promotion_checks": gate,
        "confirmation_group_cer_delta_ci95": delta_interval, "active_model_sha256": active_hash,
        "per_kaggle_image": [{**row, "predictions": {k: values["end_to_end"][i] for k,values in predicted.items()}}
                             for i,row in enumerate(refs)],
        "activated": False, "seconds": perf_counter()-started,
    }
    (reports / "roboflow_recognition_evaluation.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                                                                encoding="utf-8")
    if all(gate.values()):
        # Produce the evaluated bundle for the separate production interoperability check.
        name, segment = selected.split("/")
        candidate = {"model_type": active["model_type"], "pipeline": models[name][0],
                     "classes": VALID_CLASSES, "hog_params": hog, "best_params": model_settings,
                     "recognition_segmentation": active.get("recognition_segmentation", {})}
        if segment == "calibrated":
            candidate["recognition_roboflow_calibration"] = {"ranker": ranker, "margin": margin}
        joblib.dump(candidate, reports / "roboflow_candidate.joblib")
    print(json.dumps({"selected": selected, "gate": gate, "seconds": payload["seconds"]}), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        go()
