"""Compare linear and RBF SVM with the active K-NN on real validation plates."""

from __future__ import annotations

import json
from itertools import product

import cv2
import joblib
import numpy as np
from sklearn.metrics import f1_score
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from src.recognition.run_coverage import paired_cer_interval
from src.recognition.run_diagnostic import examine_crops
from src.recognition.run_synthetic import can_promote, enrichment_order, mixed_data, plate_metrics, read_corpus, real_data
from src.recognition.validation_optimizer import _features, _load_validation, _model_hash, _predictions, _validation_features
from src.segmentation.char_labeler import VALID_CLASSES
from src.utils import load_config, resolve_path


MIXTURES = (0.0, 0.5, 2.0)
LINEAR_GRID = [
    {"kernel": "linear", "C": c, "class_weight": weights}
    for c, weights in product((0.01, 0.1, 1.0, 10.0), (None, "balanced"))
]
RBF_GRID = [
    {"kernel": "rbf", "C": c, "gamma": gamma, "class_weight": weights}
    for c, gamma, weights in product((0.5, 3.0, 12.0), (0.0006, "scale", 0.012), (None, "balanced"))
]


def make_classifier(params):
    return make_pipeline(StandardScaler(), SVC(**params, cache_size=240))


def character_scores(truth, predictions):
    return {
        "accuracy": float(np.mean(np.asarray(truth) == predictions)),
        "macro_f1": float(f1_score(truth, predictions, labels=np.unique(truth), average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(truth, predictions, average="weighted", zero_division=0)),
    }


def rank(scores):
    return scores["macro_f1"], scores["accuracy"]


def search_kernel(fold_features, y_real, grid):
    """Reuse each kernel matrix across C and weighting settings within a fold."""
    predictions = {i: np.empty_like(y_real) for i in range(len(grid))}
    kernel = grid[0]["kernel"]
    for X_fit, y_fit, X_held, held in fold_features:
        if kernel == "linear":
            fit_scores, held_scores = X_fit @ X_fit.T, X_held @ X_fit.T
        else:
            fit_distances = euclidean_distances(X_fit, squared=True)
            held_distances = euclidean_distances(X_held, X_fit, squared=True)
        for setting in dict.fromkeys(params.get("gamma") for params in grid):
            if kernel == "rbf":
                gamma = 1 / (X_fit.shape[1] * X_fit.var()) if setting == "scale" else setting
                fit_scores = np.exp(-gamma * fit_distances)
                held_scores = np.exp(-gamma * held_distances)
            for i, params in enumerate(grid):
                if params.get("gamma") == setting:
                    model = SVC(kernel="precomputed", C=params["C"], class_weight=params["class_weight"])
                    model.fit(fit_scores, y_fit)
                    predictions[i][held] = model.predict(held_scores)
    return predictions


def train_candidates(X_real, y_real, groups, X_synth, y_synth, seed):
    """Choose one setting per mixture/kernel using only real, source-grouped training folds."""
    splitter = GroupKFold(n_splits=3)
    candidates, trials = {}, []
    for ratio in MIXTURES:
        folds = []
        for i, (fit, held) in enumerate(splitter.split(X_real, y_real, groups)):
            order = enrichment_order(y_real[fit], y_synth, seed + i) if ratio else np.empty(0, dtype=int)
            X, y = mixed_data(X_real[fit], y_real[fit], X_synth, y_synth, order, ratio)
            scaler = StandardScaler()
            fit_features = scaler.fit_transform(X).astype(np.float64)
            held_features = scaler.transform(X_real[held]).astype(np.float64)
            folds.append((fit_features, y, held_features, held))
        final_order = enrichment_order(y_real, y_synth, seed) if ratio else np.empty(0, dtype=int)
        X, y = mixed_data(X_real, y_real, X_synth, y_synth, final_order, ratio)
        for grid in (LINEAR_GRID, RBF_GRID):
            predictions = search_kernel(folds, y_real, grid)
            winner = None
            for i, params in enumerate(grid):
                oof = predictions[i]
                scores = character_scores(y_real, oof)
                trial = {"synthetic_per_real": ratio, "params": params, "grouped_train": scores}
                trials.append(trial)
                if winner is None or rank(scores) > rank(winner[0]["grouped_train"]):
                    winner = trial, oof.copy()
            trial, oof = winner
            params = trial["params"]
            model = make_classifier(params)
            model.fit(X, y)
            key = f'{params["kernel"]}_s{round(100 * ratio):03d}'
            candidates[key] = (model, {
                **trial,
                "real_samples": len(y_real),
                "synthetic_samples": len(y) - len(y_real),
                "synthetic_fraction": (len(y) - len(y_real)) / len(y),
                "trained_classes": [VALID_CLASSES[i] for i in model.classes_],
                "grouped_train_classes": {
                    label: {"samples": int(np.sum(y_real == i)), "correct": int(np.sum((oof == i) & (y_real == i)))}
                    for i, label in enumerate(VALID_CLASSES)
                },
            })
            print(f"{key}: {params} | train macro-F1 {trial['grouped_train']['macro_f1']:.4f}", flush=True)
    return candidates, trials


def run():
    config = load_config()
    cv2.setNumThreads(1)
    seed = int(config["project"]["seed"]) + 518
    root = resolve_path(config["paths"]["characters_dir"])
    model_path = resolve_path(config["knn"]["model_output_path"])
    initial_hash = _model_hash(model_path)
    active = joblib.load(model_path)
    profile = active.get("recognition_segmentation", {})
    if not {**config["segmentation"], **profile}.get("filter_plate_artifacts"):
        raise ValueError("Expected the active OpenCV artifact filter.")
    if active.get("recognition_glyph_policy"):
        raise ValueError("This benchmark expects the existing contour filter without a model-specific glyph policy.")
    hog = active["hog_params"]
    archive = root / "synthetic_plate_training.zip"
    synthetic, corpus = read_corpus(archive)
    _, train, groups, val_chars = real_data(root, config)
    X_real = _features([row.image for row in train], hog)
    y_real = np.asarray([VALID_CLASSES.index(row.label) for row in train])
    X_synth = _features([image for _, image in synthetic], hog)
    y_synth = np.asarray([label for label, _ in synthetic])
    print(f"{len(y_real)} real training glyphs and {len(y_synth)} verified synthetic glyphs", flush=True)
    with threadpool_limits(limits=2):
        candidates, trials = train_candidates(X_real, y_real, groups, X_synth, y_synth, seed)
        selected = max(candidates, key=lambda key: rank(candidates[key][1]["grouped_train"]))
        print(f"Selected before scoring validation: {selected}", flush=True)
        refs, gt, det, coverage = _load_validation(config)
        segments = examine_crops(gt + det, config, profile)
        sequences = [entry.char_images_32 if entry is not None else [] for entry in segments]
        matrix, offsets = _validation_features(val_chars, sequences, hog)
        models = {"active_knn": (active["pipeline"], active["classes"]),
                  **{name: (bundle[0], VALID_CLASSES) for name, bundle in candidates.items()}}
        parts = {part: [i for i, ref in enumerate(refs) if ref["partition"] == part]
                 for part in ("selection", "confirmation")}
        parts["all"] = list(range(len(refs)))
        results, readings = {}, {}
        y_validation = np.asarray([label for label, _ in val_chars])
        for name, (classifier, classes) in models.items():
            encoded = classifier.predict(matrix)
            individual = [classes[int(i)] for i in encoded[:offsets[0]]]
            texts = _predictions(encoded, offsets, classes, len(refs))
            readings[name] = texts
            results[name] = {
                "characters": character_scores(y_validation, individual),
                "annotation_crop": plate_metrics(texts["ground_truth_crop"], refs, parts),
                "end_to_end": plate_metrics(texts["end_to_end"], refs, parts),
            }
    reference = results["active_knn"]["end_to_end"]
    comparisons = {}
    for name in candidates:
        interval = paired_cer_interval(readings["active_knn"]["end_to_end"], readings[name]["end_to_end"], refs, seed)
        comparisons[name] = {
            "paired_group_cer_delta_ci95": interval,
            "passed_distinct_registration_gate": can_promote(results[name]["end_to_end"], reference, interval),
        }

    payload = {
        "scope": ["train_real", "train_synthetic", "val_real"], "test_accessed": False,
        "model_sha256_before": initial_hash, "model_sha256_after": _model_hash(model_path),
        "active_model_modified": False, "selected_on_grouped_train": selected,
        "selected_passed_gate": comparisons[selected]["passed_distinct_registration_gate"],
        "selected_training_macro_f1": candidates[selected][1]["grouped_train"]["macro_f1"],
        "active_segmentation": profile, "hog_parameters": hog,
        "real_training_glyphs": len(train), "synthetic_available": corpus["accepted_glyphs"],
        "synthetic_archive_sha256": _model_hash(archive), "train_source_groups": len(set(groups)),
        "validation_coverage": coverage, "matched_detections": sum(crop is not None for crop in det),
        "validation_character_support": {str(label): int(np.sum(y_validation == label)) for label in np.unique(y_validation)},
        "active_trained_classes": [active["classes"][int(i)] for i in active["pipeline"].classes_],
        "trials": trials, "candidates": {key: item[1] for key, item in candidates.items()},
        "validation_comparison": comparisons, "results": results,
        "per_plate": [{**ref, "readings": {
            key: {name: values[i] for name, values in texts.items()} for key, texts in readings.items()
        }} for i, ref in enumerate(refs)],
    }
    reports = resolve_path(config["paths"]["reports_dir"])
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "svm_recognition_comparison.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"selected": selected, "selected_passed_gate": payload["selected_passed_gate"],
                      "confirmation": {k: v["end_to_end"]["confirmation"]["registrations_any_exact"]
                                       for k, v in results.items()}}))


if __name__ == "__main__":
    run()
