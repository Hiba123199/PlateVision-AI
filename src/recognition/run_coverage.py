"""Expand and evaluate K-NN class coverage without changing the active contour filter."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import cv2
import joblib
import numpy as np
from sklearn.metrics import f1_score, pairwise_distances
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from src.evaluation.global_eval import levenshtein_sdi
from src.preprocessing.yolo_preparation import _build_leakage_free_groups
from src.recognition.glyph_postprocess import center_stroke_direction, predict_glyphs, recognize_glyphs
from src.recognition.hog_features import augment_char_image, extract_hog_features
from src.recognition.run_diagnostic import examine_crops, progresses
from src.recognition.train_knn import build_knn_pipeline
from src.recognition.validation_optimizer import _characters, _load_validation, _model_hash, _plate_metrics, _save
from src.segmentation.char_labeler import VALID_CLASSES
from src.segmentation.char_segmenter import _normalize_plate_size, resize_char_32x32
from src.utils import load_config, resolve_path


@dataclass
class TrainingGlyph:
    path: Path
    plate: str
    image: np.ndarray

    @property
    def label(self):
        return self.path.parent.name


def provenance(root):
    with (root / "manual_validation.csv").open(newline="", encoding="utf-8-sig") as stream:
        return {row["sample_id"]: Path(row["plate_file"]).stem for row in csv.DictReader(stream)
                if row["split"] == "train"}


def read_train(root, sources):
    records = []
    for path in sorted((root / "train").glob("*/*.png")):
        plate_match = re.match(r"Cars\d+_gt_\d+", path.name)
        plate = plate_match[0] if plate_match else sources.get(path.name[:10], "")
        if not plate or path.parent.name not in VALID_CLASSES:
            raise ValueError(f"Unknown training provenance: {path}")
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"Unreadable training crop: {path}")
        records.append(TrainingGlyph(path, plate, image))
    return records


def apply_verified_crops(root, plate_root, sources):
    manifest = root / "coverage_train_review.csv"
    with manifest.open(newline="", encoding="utf-8-sig") as stream:
        reviews = list(csv.DictReader(stream))
    per_crop = defaultdict(list)
    for record in read_train(root, sources):
        per_crop[record.plate, record.image.tobytes()].append(record)
    changes, gallery = [], []
    gray_plates = {}
    for row in reviews:
        plate, label = row["plate"], row["label"]
        if not re.fullmatch(r"Cars\d+_gt_\d+", plate) or label not in VALID_CLASSES:
            raise ValueError(f"Invalid training review row: {row}")
        if plate not in gray_plates:
            raw = cv2.imread(str(plate_root / "train" / f"{plate}.png"), cv2.IMREAD_COLOR)
            if raw is None:
                raise FileNotFoundError(plate)
            gray_plates[plate] = cv2.cvtColor(_normalize_plate_size(raw, 96), cv2.COLOR_BGR2GRAY)
        gray = gray_plates[plate]
        box = [int(row[key]) for key in ("x", "y", "width", "height")]
        x, y, w, h = box
        if min(x, y) < 0 or min(w, h) <= 0 or x + w > gray.shape[1] or y + h > gray.shape[0]:
            raise ValueError(f"Invalid normalized box: {row}")
        crop = resize_char_32x32(gray, box, row["polarity"])
        destination = root / "train" / label / f"{plate}_coverage_{x}_{y}.png"
        current = per_crop[plate, crop.tobytes()]
        wrong = [record for record in current if record.label != label]
        archived_labels = sorted({record.label for record in wrong})
        same = any(record.label == label for record in current)
        with tempfile.TemporaryDirectory(dir=root) as directory:
            staged = Path(directory) / "glyph.png"
            if not same:
                if destination.exists():
                    raise ValueError(f"Conflicting verified crop: {destination}")
                destination.parent.mkdir(exist_ok=True)
                if not cv2.imwrite(str(staged), crop):
                    raise OSError(f"Cannot encode {destination}")
                os.replace(staged, destination)
                per_crop[plate, crop.tobytes()].append(TrainingGlyph(destination, plate, crop))
            for record in wrong:
                archive = root / "review_queue" / "train" / f"coverage_{record.label}_{record.path.name}"
                if archive.exists():
                    if archive.read_bytes() != record.path.read_bytes():
                        raise ValueError(f"Conflicting archived crop: {archive}")
                    record.path.unlink()
                else:
                    os.replace(record.path, archive)
                current.remove(record)
        changes.append({**row, "materialized": any(item.path == destination for item in current),
                        "wrong_labels_archived": archived_labels})
        gallery.append((plate, label, crop))
    return changes, gallery


def train_groups(config):
    manifest = resolve_path(config["paths"]["processed_dir"]) / "split_manifest.json"
    train_items = json.loads(manifest.read_text(encoding="utf-8"))["splits"]["train"]["items"]
    return {row["stem"]: i for i, group in enumerate(_build_leakage_free_groups(train_items)) for row in group}


def augment_fold(records, seed):
    """Balance minority classes with bounded changes to geometry, contrast and resolution."""
    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    for record in records:
        groups[record.label].append(record.image)
    synthetic = []
    for label, glyphs in sorted(groups.items()):
        count = min(max(0, 26 - len(glyphs)), 5 * len(glyphs))
        for i in range(count):
            image = augment_char_image(glyphs[i % len(glyphs)], rng)
            if i % 3 == 0:
                side = int(rng.integers(18, 27))
                reduced = cv2.resize(image, (side, side), interpolation=cv2.INTER_AREA)
                image = cv2.resize(reduced, (32, 32), interpolation=cv2.INTER_CUBIC)
            if i % 3 == 1:
                image = cv2.GaussianBlur(image, (3, 3), float(rng.uniform(0.40, 0.75)))
            synthetic.append((label, image))
    return synthetic


def fit_data(records, hog, seed):
    synthetic = augment_fold(records, seed)
    images = [record.image for record in records] + [image for _, image in synthetic]
    labels = np.array([VALID_CLASSES.index(record.label) for record in records]
                      + [VALID_CLASSES.index(label) for label, _ in synthetic])
    return np.stack([extract_hog_features(image, hog_cfg=hog) for image in images]), labels, synthetic


def train_candidate(records, groups, hog, seed):
    folds = []
    y_real = np.array([VALID_CLASSES.index(record.label) for record in records])
    features = np.stack([extract_hog_features(record.image, hog_cfg=hog) for record in records])
    for i, (fit, check) in enumerate(GroupKFold(n_splits=3).split(features, y_real, groups)):
        matrix, labels, _ = fit_data([records[j] for j in fit], hog, seed + i)
        folds.append((matrix, labels, check))
    results, winner = [], None
    for k, metric, scale in product((1, 3, 5), ("manhattan", "cosine"), (False, True)):
        settings = {"n_neighbors": k, "metric": metric, "weights": "distance", "use_scaler": scale}
        predictions = np.empty_like(y_real)
        for matrix, labels, check in folds:
            model = build_knn_pipeline(**settings)
            model.fit(matrix, labels)
            predictions[check] = model.predict(features[check])
        macro = float(f1_score(y_real, predictions, average="macro", zero_division=0))
        accuracy = float(np.mean(predictions == y_real))
        trial = {**settings, "macro_f1": macro, "accuracy": accuracy}
        results.append(trial)
        rank = (macro, accuracy)
        if winner is None or rank > winner[0]:
            winner = rank, settings, predictions.copy()
    _, settings, oof = winner
    model = build_knn_pipeline(**settings)
    X, y, synthetic = fit_data(records, hog, seed)
    model.fit(X, y)
    # Estimate distances from real glyphs to the nearest real sample of the same class
    # in other source groups. Synthetic siblings never calibrate their own radius.
    transformed = model[:-1].transform(features)
    distances = pairwise_distances(transformed, metric=settings["metric"])
    group_ids = np.asarray(groups)
    legitimate = (group_ids[:, None] != group_ids) & (y_real[:, None] == y_real)
    nearest = np.min(np.where(legitimate, distances, np.inf), axis=1)
    finite = np.isfinite(nearest)
    global_limit = float(np.quantile(nearest[finite], 0.85))
    limits = {}
    for i, label in enumerate(VALID_CLASSES):
        estimates = nearest[(y_real == i) & finite]
        radius = float(np.quantile(estimates, 0.85)) if estimates.size >= 6 else global_limit
        limits[label] = max(radius, 0.55 * global_limit, 1e-6)
    return model, settings, results, limits, y, y_real, oof, Counter(label for label, _ in synthetic)


def read_variant(segments, model, classes, hog, policy):
    texts, actions = [], []
    for segment in segments:
        if segment is None:
            texts.append("")
            actions.append([])
        else:
            _, votes, changes = recognize_glyphs(segment, model, classes, hog, policy)
            texts.append("".join(v.char for v in votes))
            actions.append(changes)
    return texts, actions


def shape_thresholds(records):
    directions = defaultdict(list)
    for record in records:
        if record.label in "MW":
            value = center_stroke_direction(record.image)
            if value is not None:
                directions[record.label].append(value)
    m, w = (float(np.median(directions[label])) for label in ("M", "W"))
    if m >= w:
        return {}
    gap = w - m
    return {"M": m + gap / 4, "W": w - gap / 4}


def paired_cer_interval(before, after, refs, seed):
    changes = defaultdict(list)
    for old, new, ref in zip(before, after, refs, strict=True):
        text = ref["text"]
        changes[text].append((levenshtein_sdi(new, text)[0] - levenshtein_sdi(old, text)[0]) / len(text))
    groups = np.array([np.mean(values) for values in changes.values()])
    samples = np.random.default_rng(seed).choice(groups, (5000, len(groups)), replace=True).mean(axis=1)
    return [float(value) for value in np.quantile(samples, [0.025, 0.975])]


def write_review_image(path, glyphs):
    columns, cell_w, cell_h = 8, 115, 101
    rows = (len(glyphs) + columns - 1) // columns
    image = np.full((rows * cell_h, columns * cell_w), 248, dtype=np.uint8)
    for i, (plate, label, glyph) in enumerate(glyphs):
        x, y = i % columns * cell_w, i // columns * cell_h
        image[y + 4:y + 64, x + 6:x + 66] = cv2.resize(glyph, (60, 60), interpolation=cv2.INTER_NEAREST)
        cv2.putText(image, f"{label} | {plate}", (x + 4, y + 81), cv2.FONT_HERSHEY_SIMPLEX, 0.34, 30, 1, cv2.LINE_AA)
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Cannot write {path}")


def run(promote=False):
    config = load_config()
    seed = config["project"]["seed"]
    root = resolve_path(config["paths"]["characters_dir"])
    model_path = resolve_path(config["knn"]["model_output_path"])
    initial_hash = _model_hash(model_path)
    active = joblib.load(model_path)
    seg_profile = active.get("recognition_segmentation", {})
    if not seg_profile.get("filter_plate_artifacts"):
        raise ValueError("The active plate artifact filter is required for this comparison.")
    hog = active["hog_params"]
    sources = provenance(root)
    prior = Counter(record.label for record in read_train(root, sources))
    review, glyphs = apply_verified_crops(root, resolve_path(config["plate_extraction"]["ground_truth_dir"]), sources)
    train = read_train(root, sources)
    val = _characters(root, "val")
    labels_by_pixels = defaultdict(set)
    for record in train:
        labels_by_pixels[record.image.tobytes()].add(record.label)
    seen = {image.tobytes() for _, image in val}
    eligible = []
    for record in train:
        digest = record.image.tobytes()
        if digest not in seen and len(labels_by_pixels[digest]) == 1:
            seen.add(digest)
            eligible.append(record)
    group_by_stem = train_groups(config)
    groups = [group_by_stem[record.plate.split("_gt_")[0]] for record in eligible]
    print(f"Verified {len(review)} crops; fitting {len(eligible)} distinct real glyphs", flush=True)
    with threadpool_limits(limits=2):
        candidate, settings, tuning, limits, y, y_real, oof, augmented = train_candidate(eligible, groups, hog, seed)
    print(f"Train group validation complete: {settings}", flush=True)

    refs, gt, det, coverage = _load_validation(config)
    segments = examine_crops(gt + det, config, seg_profile)
    policy = {"distance_limits": limits, "training_labels": y, "repair_splits": True, "reject_artifacts": True}
    thresholds = shape_thresholds(eligible)
    variants = {
        "active": (active["pipeline"], active["classes"], active.get("recognition_glyph_policy")),
        "refit": (candidate, VALID_CLASSES, None),
        "candidate": (candidate, VALID_CLASSES, policy),
        "candidate_shape": (candidate, VALID_CLASSES, {**policy, "repair_shape_thresholds": thresholds}),
    }
    n = len(refs)
    parts = {name: [i for i, ref in enumerate(refs) if ref["partition"] == name]
             for name in ("selection", "confirmation")}
    parts["all"] = list(range(n))
    metrics, readings = {}, {}
    for name, (model, classes, options) in variants.items():
        texts, decisions = read_variant(segments, model, classes, hog, options)
        readings[name] = texts, decisions
        metrics[name] = {
            scope: {part: _plate_metrics(values, refs, indices) for part, indices in parts.items()}
            for scope, values in (("crops", texts[:n]), ("end_to_end", texts[n:]))
        }
        votes = predict_glyphs([image for _, image in val], model, classes, hog)
        metrics[name]["character_accuracy"] = sum(label == vote.char for (label, _), vote in zip(val, votes, strict=True)) / len(val)
    interval = paired_cer_interval(readings["active"][0][n:], readings["candidate"][0][n:], refs, seed)
    sufficient = progresses(metrics["candidate"], metrics["active"]) and interval[1] < 0
    saved = sufficient and promote
    if saved:
        _save({**active, "pipeline": candidate, "classes": VALID_CLASSES,
               "label_to_idx": {label: i for i, label in enumerate(VALID_CLASSES)}, "best_params": settings,
               "recognition_glyph_policy": policy}, model_path, initial_hash)

    active_classes = [active["classes"][i] for i in active["pipeline"].named_steps["knn"].classes_]
    trained_classes = [VALID_CLASSES[i] for i in candidate.named_steps["knn"].classes_]
    train_counts = Counter(record.label for record in train)
    fit_counts = Counter(record.label for record in eligible)
    val_counts = Counter(label for label, _ in val)
    result = {
        "scope": ["train", "val"], "test_accessed": False, "validation_coverage": coverage,
        "baseline_model_sha256": initial_hash, "active_model_sha256": _model_hash(model_path),
        "matched_detections": sum(crop is not None for crop in det), "model_saved": saved,
        "promotion_gate_passed": sufficient, "paired_cer_delta_ci95": interval,
        "active_before_classes": active_classes, "candidate_classes": trained_classes,
        "coverage": {
            label: {"train_before": prior[label], "train_reviewed": train_counts[label], "fit_distinct": fit_counts[label],
                    "augmented": augmented[label], "validation_glyphs": val_counts[label],
                    "train_oof_correct": int(np.sum((y_real == i) & (oof == i)))}
            for i, label in enumerate(VALID_CLASSES)
        },
        "review": review, "train_groups": len(set(groups)), "parameters": settings, "train_search": tuning,
        "distance_limits": limits, "metrics": metrics,
        "exploratory_shape_thresholds": thresholds,
        "validation_cases": [
            {**ref, "readings": {
                name: {"crop": texts[i], "detected": texts[n + i],
                       "crop_decisions": decisions[i], "detected_decisions": decisions[n + i]}
                for name, (texts, decisions) in readings.items()
            }}
            for i, ref in enumerate(refs)
        ],
    }
    reports = resolve_path(config["paths"]["reports_dir"])
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "recognition_coverage.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_review_image(reports / "recognition_coverage_review.png", glyphs)
    print(json.dumps({"model_saved": saved, "end_to_end": {k: v["end_to_end"]["all"] for k, v in metrics.items()}}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--promote", action="store_true", help="Replace the model only if the validation guard passes.")
    run(promote=parser.parse_args().promote)
