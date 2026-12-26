"""Train and compare recognition models exclusively on train and validation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import tempfile
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

import cv2
import joblib
import numpy as np
from sklearn.metrics import f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.detection.detector import PlateDetector
from src.detection.plate_extractor import crop_plate_from_original
from src.evaluation.detection_eval import compute_iou_xyxy
from src.evaluation.global_eval import levenshtein_sdi
from src.recognition.character_review import apply_training_review
from src.recognition.hog_features import augment_char_image, extract_hog_features
from src.segmentation.char_labeler import VALID_CLASSES
from src.segmentation.char_segmenter import segment_plate
from src.utils import load_config, resolve_path


def _image(path, flags):
    image = cv2.imread(str(path), flags)
    if image is None:
        raise ValueError(f"Image unreadable: {path}")
    return image


def _characters(root, split):
    return [(label, _image(path, cv2.IMREAD_GRAYSCALE))
            for label in VALID_CLASSES for path in sorted((root / split / label).glob("*.png"))]


def _audit(records):
    labels = defaultdict(set)
    for label, image in records:
        labels[image.tobytes()].add(label)
    counts = dict(sorted(Counter(label for label, _ in records).items()))
    return {"counts": counts,
            "missing": [label for label in VALID_CLASSES if label not in counts],
            "under_10": {label: count for label, count in counts.items() if count < 10},
            "conflicting_images": sum(len(group) > 1 for group in labels.values())}


def _augment(records, minimum, seed):
    groups = defaultdict(list)
    for label, image in records:
        groups[label].append(image)
    rng = np.random.default_rng(seed)
    augmented = list(records)
    for label, images in sorted(groups.items()):
        for i in range(max(0, minimum - len(images))):
            image = augment_char_image(images[i % len(images)], rng)
            if i % 2:
                side = int(rng.integers(16, 25))
                reduced = cv2.resize(image, (side, side), interpolation=cv2.INTER_AREA)
                image = cv2.resize(reduced, (32, 32), interpolation=cv2.INTER_CUBIC)
            augmented.append((label, image))
    return augmented


def _load_validation(config):
    root = resolve_path(config["plate_extraction"]["ground_truth_dir"])
    with (root / "val_plate_references.csv").open(newline="", encoding="utf-8") as stream:
        all_refs = list(csv.DictReader(stream))
    if {r["plate"] for r in all_refs} != {p.stem for p in (root / "val").glob("*.png")}:
        raise ValueError("Reference CSV must cover every validation crop.")
    refs = [ref for ref in all_refs if ref["status"] == "readable"]
    metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    by_stem = defaultdict(list)
    for row in metadata["splits"]["val"]["plates"]:
        by_stem[row["stem"]].append(row)
    raw = resolve_path(config["paths"]["raw_images_dir"])
    options = config["plate_extraction"]
    detector = PlateDetector(config=config)
    matches = {}
    for stem, gt_rows in by_stem.items():
        image = _image(raw / f"{stem}.png", cv2.IMREAD_COLOR)
        detections, _ = detector.detect(image)
        remaining = {Path(row["crop_file"]).stem: row["bbox_xyxy"] for row in gt_rows}
        for detection in detections:
            if not remaining:
                break
            box = detection["bbox_xyxy"]
            name = max(remaining, key=lambda plate: compute_iou_xyxy(box, remaining[plate]))
            if compute_iou_xyxy(box, remaining[name]) >= config["evaluation"]["iou_match_threshold"]:
                del remaining[name]
                matches[name], _ = crop_plate_from_original(
                    image, box, padding_px=options["padding_px"], min_crop_size=options["min_crop_size"]
                )
    gt_crops = [_image(root / "val" / f"{r['plate']}.png", cv2.IMREAD_COLOR) for r in refs]
    det_crops = [matches.get(r["plate"]) for r in refs]
    for row, crop in zip(refs, gt_crops, strict=True):
        group = hashlib.sha256(row["text"].encode()).digest()[0]
        row["partition"] = "confirmation" if group % 3 == 0 else "selection"
        row["height"] = int(crop.shape[0])
    return refs, gt_crops, det_crops, dict(Counter(r["status"] for r in all_refs))


def _segment(crops, config, profile):
    options = {**config["segmentation"], **profile}
    seg_config = {**config, "segmentation": options}
    return [
        segment_plate(crop, seg_config).char_images_32
        if crop is not None and crop.shape[0] >= options["min_plate_height"]
        and crop.shape[1] >= options["min_plate_width"] else []
        for crop in crops
    ]


def _features(glyphs, hog):
    return np.vstack([extract_hog_features(glyph, hog_cfg=hog) for glyph in glyphs])


def _validation_features(characters, sequences, hog):
    glyphs = [image for _, image in characters]
    offsets = [len(glyphs)]
    for sequence in sequences:
        glyphs.extend(sequence)
        offsets.append(len(glyphs))
    return _features(glyphs, hog), offsets


def _decode(pred, offsets, classes):
    return ["".join(classes[i] for i in pred[a:b]) for a, b in zip(offsets, offsets[1:])]


def _plate_metrics(predictions, refs, indices):
    groups = defaultdict(list)
    exact = over = under = edits = characters = 0
    for i in indices:
        predicted, truth = predictions[i], refs[i]["text"]
        distance = levenshtein_sdi(predicted, truth)[0]
        exact += predicted == truth
        over += len(predicted) > len(truth)
        under += len(predicted) < len(truth)
        edits += distance
        characters += len(truth)
        groups[truth].append((predicted == truth, distance / len(truth)))
    if not groups:
        raise ValueError("Empty validation partition.")
    grouped = np.asarray([np.mean(values, axis=0) for values in groups.values()])
    return {"plates": len(indices), "registrations": len(groups), "exact": exact,
            "cer": edits / characters, "group_exact": float(grouped[:, 0].mean()),
            "group_cer": float(grouped[:, 1].mean()), "over": over, "under": under,
            "correct_length": len(indices) - over - under}


def _rank(metrics):
    return metrics["group_exact"], -metrics["group_cer"]


def _predictions(pred, offsets, classes, ref_count):
    plates = _decode(pred, offsets, classes)
    return {"ground_truth_crop": plates[:ref_count], "end_to_end": plates[ref_count:]}


def _results(pred, offsets, y_val, classes, refs, partitions):
    predictions = _predictions(pred, offsets, classes, len(refs))
    y_pred = [classes[i] for i in pred[:offsets[0]]]
    metrics = {kind: {name: _plate_metrics(texts, refs, ids) for name, ids in partitions.items()}
               for kind, texts in predictions.items()}
    metrics["characters"] = {
        "accuracy": sum(a == b for a, b in zip(y_val, y_pred, strict=True)) / len(y_val),
        "f1_macro": f1_score(y_val, y_pred, average="macro", zero_division=0),
        "f1_weighted": f1_score(y_val, y_pred, average="weighted", zero_division=0)
    }
    return metrics, predictions


def _model_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _save(bundle, path, original_hash):
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        staged = Path(directory) / path.name
        joblib.dump(bundle, staged, compress=3)
        if _model_hash(path) != original_hash:
            raise RuntimeError("Active K-NN changed during the experiment.")
        os.replace(staged, path)


def run_validation_optimization(config=None, *, promote=False):
    config = config or load_config()
    root = resolve_path(config["paths"]["characters_dir"])
    model_path = resolve_path(config["knn"]["model_output_path"])
    source_hash = _model_hash(model_path)
    baseline = joblib.load(model_path)
    reports = resolve_path(config["paths"]["reports_dir"])
    json_path = reports / "pre_phase8_recognition_optimization.json"
    review = apply_training_review(root, resolve_path("."))
    train, val = (_characters(root, split) for split in ("train", "val"))
    dataset = {split: _audit(records) for split, records in (("train", train), ("val", val))}
    shared = {img.tobytes() for _, img in train} & {img.tobytes() for _, img in val}
    train = [(label, img) for label, img in train if img.tobytes() not in shared]
    y_val = [label for label, _ in val]
    print(f"Revue train: {review}", flush=True)

    refs, ground_truth, detections, coverage = _load_validation(config)
    partitions = {name: [i for i, ref in enumerate(refs) if ref["partition"] == name]
                  for name in ("selection", "confirmation")}
    partitions["all"] = list(range(len(refs)))
    partitions["small_all"] = [i for i, ref in enumerate(refs) if ref["height"] <= 25]
    profiles = {"legacy": {}, "coherent_rows": {"method_profile": "coherent_rows",
                                               "min_plate_width": 20, "min_plate_height": 10}}
    crops = ground_truth + detections
    segmented = {name: _segment(crops, config, profile) for name, profile in profiles.items()}
    matrices, offsets = _validation_features(
        val, _segment(crops, config, baseline.get("recognition_segmentation", {})), baseline["hog_params"]
    )
    old_metrics, old_predictions = _results(
        baseline["pipeline"].predict(matrices), offsets, y_val, baseline["classes"], refs, partitions
    )
    hog = config["hog"]
    hog_options = {"9x8": hog, "12x8": {**hog, "orientations": 12},
                   "9x4": {**hog, "pixels_per_cell": [4, 4]}, "tight_ink": {**hog, "tight_ink_crop": True}}
    augmented = {n: _augment(train, n, config["project"]["seed"] + n) for n in (0, 16, 28)}
    selection = partitions["selection"]
    best = {}
    trial_count = 0
    with threadpool_limits(limits=2):
        for hog_name, hog_cfg in hog_options.items():
            val_matrices = {name: _validation_features(val, sequences, hog_cfg)
                            for name, sequences in segmented.items()}
            for minimum, records in augmented.items():
                X = _features([glyph for _, glyph in records], hog_cfg)
                y = [VALID_CLASSES.index(label) for label, _ in records]
                for k, metric, weight, scale in product(
                    (1, 3, 5, 7), ("euclidean", "manhattan", "cosine"), ("uniform", "distance"), (False, True)
                ):
                    if k == 1 and weight == "distance":
                        continue
                    candidate = Pipeline([
                        ("scaler", StandardScaler() if scale else "passthrough"),
                        ("knn", KNeighborsClassifier(n_neighbors=k, metric=metric, weights=weight)),
                    ])
                    candidate.fit(X, y)
                    trial_count += 1
                    for profile, (features, offsets) in val_matrices.items():
                        prediction = candidate.predict(features)
                        texts = _predictions(prediction, offsets, VALID_CLASSES, len(refs))
                        ranking = tuple(value for kind in ("end_to_end", "ground_truth_crop")
                                        for value in _rank(_plate_metrics(texts[kind], refs, selection)))
                        if profile in best and ranking <= best[profile]["rank"]:
                            continue
                        best[profile] = {
                            "rank": ranking, "pipeline": candidate, "prediction": prediction, "offsets": offsets,
                            "settings": {"hog_params": hog_cfg, "hog": hog_name,
                                         "best_params": {"n_neighbors": k, "metric": metric,
                                                         "weights": weight, "use_scaler": scale},
                                         "augmentation_minimum": minimum,
                                         "augmentation_added": len(records) - len(train)},
                        }
            print(f"HOG {hog_name}: {trial_count} configurations ajustees", flush=True)

    winner_name = max(best, key=lambda name: best[name]["rank"])
    scored = {}
    for profile, trial in best.items():
        metrics, predictions = _results(
            trial["prediction"], trial["offsets"], y_val, VALID_CLASSES, refs, partitions
        )
        scored[profile] = {**trial["settings"], "metrics": metrics, "predictions": predictions}
    winner = best[winner_name]
    candidate_metrics = scored[winner_name]["metrics"]
    improved = all(_rank(candidate_metrics["end_to_end"][part]) > _rank(old_metrics["end_to_end"][part])
                   for part in ("selection", "confirmation"))
    saved = improved and promote
    if saved:
        _save({"model_type": "KNeighborsClassifier", "pipeline": winner["pipeline"],
               "classes": VALID_CLASSES, "label_to_idx": {c: i for i, c in enumerate(VALID_CLASSES)},
               "hog_params": winner["settings"]["hog_params"], "best_params": winner["settings"]["best_params"],
               "recognition_segmentation": profiles[winner_name]}, model_path, source_hash)
    result = {
        "scope": ["train", "val"], "test_accessed": False, "model_saved": saved,
        "promotion_gate_passed": improved, "baseline_model_sha256": source_hash,
        "active_model_sha256": _model_hash(model_path), "character_review": review,
        "dataset": dataset, "cross_split_exact_glyphs": len(shared), "validation_coverage": coverage,
        "validation_plates": refs, "detections_matched_on_readable_plates": sum(x is not None for x in detections),
        "selection_rule": "end-to-end exact by registration, then CER by registration, with GT crop tie-breaker",
        "trial_count": trial_count, "winning_profile": winner_name, "baseline_metrics": old_metrics,
        "baseline_predictions": old_predictions, "candidates": scored,
    }
    reports.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _write_report(result, reports / "pre_phase8_recognition_optimization.md")
    return result


def _write_report(result, path):
    old = result["baseline_metrics"]
    winner = result["winning_profile"]
    candidate = result["candidates"][winner]
    review = result["character_review"]
    coverage = result["validation_coverage"]
    lines = [
        "# Reconnaissance des plaques avant la phase 8", "",
        f"Revue visuelle de {review['reviewed']} crops train. {review.get('relabeled', 0)} labels corrigés, "
        f"{review.get('promoted', 0)} crops ajoutés depuis la file de revue et "
        f"{review.get('removed_artifacts', 0)} parasites écartés.", "",
    ]
    for split, data in result["dataset"].items():
        rare = ", ".join(f"{c} ({n})" for c, n in data["under_10"].items())
        lines.append(f"- {split} — {sum(data['counts'].values())} caractères, "
                     f"{len(data['counts'])} classes présentes, {data['conflicting_images']} conflits de labels "
                     f"sur des crops identiques. Classes absentes — {', '.join(data['missing']) or 'aucune'}. "
                     f"Moins de 10 exemples — {rare}.")
    lines.extend([
        f"- Glyphes identiques entre train et validation écartés de l’ajustement — {result['cross_split_exact_glyphs']}.",
        "", "## Validation", "",
        f"{coverage['readable']} plaques transcrites visuellement, dont "
        f"{result['detections_matched_on_readable_plates']} détectées avec une IoU d’au moins 0,50. "
        f"{sum(coverage.values()) - coverage['readable']} plaques écartées du score "
        "(lecture incertaine, badge, identifiants multiples ou recoupement connu avec le train).",
        "Les vues portant le même texte restent dans la même partition. Une détection manquante "
        "contribue une prédiction vide.", "",
        "| Périmètre | Partition | Exact avant | Exact après | CER avant | CER après | Sur-segmentation avant → après |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for kind, title in (("end_to_end", "YOLO → texte"), ("ground_truth_crop", "Crop annoté → texte")):
        for partition in ("selection", "confirmation", "all", "small_all"):
            a, b = old[kind][partition], candidate["metrics"][kind][partition]
            lines.append(f"| {title} | {partition} | {a['exact']}/{a['plates']} | {b['exact']}/{b['plates']} | "
                         f"{a['cer']:.2%} | {b['cer']:.2%} | {a['over']} → {b['over']} |")
    lines.extend([
        "", "La partition small_all regroupe les plaques de hauteur annotée ≤ 25 px. "
        "La sur-segmentation est estimée à partir du nombre de segments et de la longueur du texte.",
        "", "| Configuration | Exact de bout en bout par immatriculation | CER par immatriculation |",
        "|---|---:|---:|",
    ])
    scores = {"Baseline": old, **{name: row["metrics"] for name, row in result["candidates"].items()}}
    for label, metrics in scores.items():
        row = metrics["end_to_end"]["all"]
        lines.append(f"| {label} | {row['group_exact']:.2%} | {row['group_cer']:.2%} |")
    lines.extend([
        "", "| Profil OpenCV | Crops annotés avec trop de segments | Trop peu | Longueur correcte |",
        "|---|---:|---:|---:|",
    ])
    for profile, entry in result["candidates"].items():
        row = entry["metrics"]["ground_truth_crop"]["all"]
        lines.append(f"| {profile} | {row['over']} | {row['under']} | {row['correct_length']} |")
    lines.extend([
        "", "| Modèle | Accuracy caractères | Macro-F1 | F1 pondéré |",
        "|---|---:|---:|---:|",
    ])
    for label, metrics in (("Baseline", old), ("Candidat", candidate["metrics"])):
        m = metrics["characters"]
        lines.append(f"| {label} | {m['accuracy']:.2%} | {m['f1_macro']:.2%} | {m['f1_weighted']:.2%} |")
    lines.extend([
        "", "Les labels historiques de caractères de validation proviennent de l’annotation automatique. "
        "Cette comparaison mesure la classification de crops déjà segmentés.",
        "", f"**Candidat choisi** · profil {winner}, HOG {candidate['hog']}, "
        f"K-NN {candidate['best_params']}, {candidate['augmentation_added']} glyphes synthétiques issus du train.",
        f"{result['trial_count']} configurations ajustées sur train et comparées pour chaque profil.",
        "", "Le classement privilégie le taux exact de bout en bout par immatriculation, puis le CER. "
        "La promotion exige un gain de bout en bout sur la sélection et sur la confirmation.",
        f"**Modèle activé** · {'oui' if result['model_saved'] else 'non'}.",
        "", "## Limites", "",
        "- Les vues répétées réduisent le nombre d’immatriculations distinctes. Des vues similaires entre train "
        "et validation peuvent subsister.",
        "- Les classes rares restent peu diversifiées. Les plaques très floues, inclinées ou à formats mixtes "
        "restent difficiles et les contours de validation ne disposent pas d’annotations par caractère.",
        "- Les mesures historiques sur test appartiennent à la phase 7. Cette expérience a utilisé train et validation.", "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--promote", action="store_true", help="Activate only a validated improvement.")
    result = run_validation_optimization(promote=parser.parse_args().promote)
    print(json.dumps({key: result[key] for key in ("winning_profile", "model_saved", "promotion_gate_passed")}))
