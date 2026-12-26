"""Audit the active recognition pipeline and evaluate fixed corrections on validation."""

from __future__ import annotations

import argparse
import base64
import csv
import json
import os
import shutil
import tempfile
from collections import Counter, defaultdict
from html import escape
from pathlib import Path

import cv2
import joblib
import numpy as np
from sklearn.base import clone

from src.recognition.hog_features import augment_char_image, extract_hog_features, normalize_char_image
from src.recognition.validation_optimizer import _characters, _load_validation, _model_hash, _plate_metrics, _save
from src.segmentation.char_labeler import VALID_CLASSES
from src.segmentation.char_segmenter import segment_plate
from src.utils import load_config, resolve_path


def apply_review(root: Path) -> list[dict[str, str]]:
    """Move verified label errors and archive identified debris while preserving the crops."""
    review_path = root / "recognition_diagnostic_review.csv"
    with review_path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    operations = []
    for row in rows:
        relative = Path(row["source"])
        label = row["label"]
        if (len(relative.parts) != 2 or relative.parts[0] not in VALID_CLASSES
                or relative.suffix != ".png" or label not in {*VALID_CLASSES, "REJECT"}):
            raise ValueError(f"Invalid review row: {row}")
        source = root / "train" / relative
        target = (root / "review_queue" / "train" / f"diagnostic_{relative.parts[0]}_{relative.name}"
                  if label == "REJECT" else root / "train" / label / relative.name)
        if source == target or (not source.is_file() and not target.is_file()):
            raise ValueError(f"Missing source or conflicting label: {source}")
        if source.is_file() and target.is_file() and source.read_bytes() != target.read_bytes():
            raise ValueError(f"Conflicting reviewed crop: {target}")
        operations.append((source, target))
    with tempfile.TemporaryDirectory(dir=root) as directory:
        staged = Path(directory) / "crop.png"
        for source, target in operations:
            if source.is_file():
                target.parent.mkdir(exist_ok=True, parents=True)
                if not target.is_file():
                    shutil.copy2(source, staged)
                    os.replace(staged, target)
                source.unlink()
    return rows


def audit_hog(train, val, baseline, config):
    hog = baseline["hog_params"]
    target_size = tuple(hog["image_size"])
    parameters = ("image_size", "orientations", "pixels_per_cell", "cells_per_block", "block_norm", "transform_sqrt")
    groups = defaultdict(set)
    validation_pixels = {normalize_char_image(image, target_size).tobytes() for _, image in val}
    counts = Counter(label for label, _ in train)
    invalid = mismatches = 0
    cleaned = []
    for label, image in train:
        normalized = normalize_char_image(image, target_size)
        features = extract_hog_features(normalized, hog_cfg=hog)
        if not np.array_equal(features, extract_hog_features(image, hog_cfg=hog)):
            mismatches += 1
        if np.std(image) < 2 or not np.isfinite(features).all() or not np.any(features):
            invalid += 1
            continue
        groups[normalized.tobytes()].add(label)
        cleaned.append((label, normalized))
    for _, image in val:
        preprocessed = normalize_char_image(image, target_size)
        if not np.array_equal(extract_hog_features(image, hog_cfg=hog),
                              extract_hog_features(preprocessed, hog_cfg=hog)):
            mismatches += 1
    cross = groups.keys() & validation_pixels
    conflicting = {pixels for pixels, labels in groups.items() if len(labels) > 1}
    eligible = [(label, image) for label, image in cleaned if image.tobytes() not in cross | conflicting]
    estimator = baseline["pipeline"].named_steps["knn"]
    dimensions = extract_hog_features(eligible[0][1], hog_cfg=hog).size
    if dimensions != baseline["pipeline"].n_features_in_:
        raise ValueError("HOG feature count does not match the active K-NN.")
    return eligible, {
        "train_count": len(train), "validation_count": len(val),
        "train_for_fit": len(eligible), "invalid_train_glyphs": invalid,
        "train_pixel_duplicates": len(cleaned) - len(groups),
        "conflicting_train_pixel_groups": len(conflicting),
        "cross_split_pixel_groups": len(cross),
        "small_classes": {label: n for label, n in sorted(counts.items()) if n < 10},
        "normalization_mismatches": mismatches,
        "hog_dimensions": dimensions,
        "base_training_rows": estimator.n_samples_fit_,
        "base_trained_labels": [baseline["classes"][i] for i in estimator.classes_],
        "bundle_hog": {key: hog[key] for key in parameters},
        "yaml_hog_differences": [key for key in parameters if hog[key] != config["hog"][key]],
    }


def refit_classifier(train, baseline, seed):
    classes = sorted({label for label, _ in train})
    groups = defaultdict(list)
    for label, image in train:
        groups[label].append(image)
    records = list(train)
    hog = baseline["hog_params"]
    rng = np.random.default_rng(seed)
    if hog.get("augment_train", False):
        for label in classes:
            glyphs = groups[label]
            for i in range(max(0, int(hog.get("min_train_samples_per_class", 8)) - len(glyphs))):
                records.append((label, augment_char_image(glyphs[i % len(glyphs)], rng)))
    class_index = {label: i for i, label in enumerate(classes)}
    classifier = clone(baseline["pipeline"])
    classifier.fit(np.stack([extract_hog_features(image, hog_cfg=hog) for _, image in records]),
                   [class_index[label] for label, _ in records])
    return {**baseline, "classes": classes, "label_to_idx": class_index, "pipeline": classifier}, len(records) - len(train)


def examine_crops(crops, config, profile):
    options = {**config["segmentation"], **profile}
    merged = {**config, "segmentation": options}
    return [
        segment_plate(crop, merged) if crop is not None
        and crop.shape[0] >= options["min_plate_height"] and crop.shape[1] >= options["min_plate_width"] else None
        for crop in crops
    ]


def classify(glyphs, bundle):
    if not glyphs:
        return []
    features = np.stack([extract_hog_features(image, hog_cfg=bundle["hog_params"]) for image in glyphs])
    classifier = bundle["pipeline"]
    predictions = classifier.predict(features)
    scores = classifier.predict_proba(features).max(axis=1)
    return [(bundle["classes"][i], float(score)) for i, score in zip(predictions, scores, strict=True)]


def measure(segments, bundle, refs, splits, val):
    n = len(refs)
    glyph_groups = [seg.char_images_32 if seg else [] for seg in segments]
    all_predictions = iter(classify([image for glyphs in glyph_groups for image in glyphs], bundle))
    predictions = [[next(all_predictions) for _ in glyphs] for glyphs in glyph_groups]
    texts = ["".join(char for char, _ in row) for row in predictions]
    metrics = {
        scope: {part: _plate_metrics(values, refs, indices) for part, indices in splits.items()}
        for scope, values in (("crops", texts[:n]), ("end_to_end", texts[n:]))
    }
    val_pred = classify([image for _, image in val], bundle)
    metrics["character_accuracy"] = sum(label == pred for (label, _), (pred, _) in zip(val, val_pred, strict=True)) / len(val)
    return metrics, predictions, texts


def _png_tag(image, alt):
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("Cannot encode a diagnostic image.")
    payload = base64.b64encode(encoded.tobytes()).decode("ascii")
    return f'<img src="data:image/png;base64,{payload}" alt="{escape(alt)}">'


def segment_panel(seg, digits, title):
    if seg is None:
        return f'<section><h3>{escape(title)}</h3><p>Aucun extrait segmentable.</p></section>'
    overlay = seg.normalized_bgr.copy()
    facts = []
    for index, (x, y, w, h) in enumerate(seg.char_bboxes, 1):
        cv2.rectangle(overlay, (x, y), (x + w - 1, y + h - 1), (60, 180, 45), 2)
        cv2.putText(overlay, str(index), (x, max(12, y - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (0, 120, 0), 1, cv2.LINE_AA)
    for (x, y, w, h), reason in seg.discarded_bboxes:
        cv2.rectangle(overlay, (x, y), (x + w - 1, y + h - 1), (0, 100, 255), 2)
        facts.append(reason)
    glyphs = "".join(
        f'<figure>{_png_tag(image, f"Segment {i}")}<figcaption>{i} · <b>{escape(char)}</b> '
        f'· {score:.0%}</figcaption></figure>'
        for i, (image, (char, score)) in enumerate(zip(seg.char_images_32, digits, strict=True), 1)
    )
    text = "".join(char for char, _ in digits)
    screened = f"<p>Orange · {escape(', '.join(facts))}</p>" if facts else ""
    return (f'<section><h3>{escape(title)} · {escape(text) or "∅"}</h3>{_png_tag(overlay, "Contours numérotés")}'
            f'<div class="glyphs">{glyphs}</div>{screened}</section>')


def write_gallery(path, refs, traces):
    n = len(refs)
    pieces = ["""<!doctype html><html lang="fr"><meta charset="utf-8"><title>PlateVision · Diagnostic</title>
<style>body{font:16px system-ui;max-width:1280px;margin:auto;padding:2rem;background:#f4f6fc;color:#16213d}
article{border-top:1px solid #c6d1e6;padding-block:1rem}.panels,.glyphs{display:flex;gap:.8rem;flex-wrap:wrap}
section{flex:1 1 300px;background:white;padding:.8rem;border-radius:12px}section img{max-width:100%;height:auto}
.glyphs figure{margin:.25rem 0;text-align:center;font-size:.76rem}.glyphs img{width:48px;image-rendering:pixelated}
h3{margin:.3rem 0 .6rem}details{margin:.7rem 0}summary{cursor:pointer}</style>
<h1>Diagnostic visuel de la segmentation</h1>
<p>Vert · segments reconnus. Orange · candidats filtrés avec leur motif. Les scores sous les caractères
sont les scores de vote K-NN. Les références servent à l’évaluation.</p>"""]
    for i, row in enumerate(refs):
        pieces.append(f'<article><h2>{escape(row["plate"])} · {escape(row["text"])}</h2>')
        for at, name in ((i + n, "Détection YOLO"), (i, "Extrait annoté")):
            pieces.append(f'<details {"open" if at >= n else ""}><summary>{name}</summary><div class="panels">')
            pieces.extend(segment_panel(segments[at], predictions[at], title)
                          for title, segments, predictions in traces)
            pieces.append("</div></details>")
        pieces.append("</article>")
    pieces.append("</html>")
    path.write_text("\n".join(pieces), encoding="utf-8")


def progresses(candidate, reference):
    """Require no loss of exact matches and no increase of either CER on each partition."""
    for partition in ("selection", "confirmation"):
        new = candidate["end_to_end"][partition]
        old = reference["end_to_end"][partition]
        if (new["exact"] < old["exact"] or new["group_exact"] < old["group_exact"]
                or new["cer"] > old["cer"] or new["group_cer"] > old["group_cer"]):
            return False
    new = candidate["end_to_end"]["all"]
    old = reference["end_to_end"]["all"]
    return new["group_exact"] > old["group_exact"] or new["group_cer"] < old["group_cer"]


def run(promote=False):
    config = load_config()
    root = resolve_path(config["paths"]["characters_dir"])
    model_path = resolve_path(config["knn"]["model_output_path"])
    original_hash = _model_hash(model_path)
    baseline = joblib.load(model_path)
    review = apply_review(root)
    print(f"Reviewed train decisions: {len(review)}", flush=True)
    train, val = (_characters(root, split) for split in ("train", "val"))
    eligible, audit = audit_hog(train, val, baseline, config)
    retrained, added = refit_classifier(eligible, baseline, config["project"]["seed"])
    audit["augmented_train_glyphs"] = added
    refs, gt, det, coverage = _load_validation(config)
    splits = {name: [i for i, ref in enumerate(refs) if ref["partition"] == name]
              for name in ("selection", "confirmation")}
    splits["all"] = list(range(len(refs)))
    splits["small"] = [i for i, ref in enumerate(refs) if ref["height"] <= 25]
    contract = baseline.get("recognition_segmentation", {})
    guard = {**contract, "filter_plate_artifacts": True}
    legacy_segments = examine_crops(gt + det, config, contract)
    filtered_segments = examine_crops(gt + det, config, guard)
    setups = {
        "active": (baseline, legacy_segments, contract),
        "filter": (baseline, filtered_segments, guard),
        "refit": (retrained, legacy_segments, contract),
        "combined": (retrained, filtered_segments, guard),
    }
    measured = {name: measure(segments, bundle, refs, splits, val)
                for name, (bundle, segments, _) in setups.items()}
    reference = measured["active"][0]
    # Choose on selection alone, then use confirmation as the promotion guard.
    def rank(name):
        row = measured[name][0]["end_to_end"]["selection"]
        return row["group_exact"], -row["group_cer"]

    selected = max(("filter", "refit", "combined"), key=rank)
    improved = progresses(measured[selected][0], reference)
    saved = improved and promote
    if saved:
        model, _, profile = setups[selected]
        _save({**model, "recognition_segmentation": profile}, model_path, original_hash)
    n = len(refs)
    result = {
        "scope": ["train", "val"], "test_accessed": False,
        "validation_coverage": coverage, "matched_detections": sum(crop is not None for crop in det),
        "review": review, "audit": audit, "fixed_knn_parameters": baseline["best_params"],
        "selected": selected, "promotion_gate_passed": improved, "model_saved": saved,
        "baseline_sha256": original_hash, "active_sha256": _model_hash(model_path),
        "metrics": {name: value[0] for name, value in measured.items()},
        "cases": [
            {**ref,
             "predictions": {name: {"annotated_crop": data[2][i], "detected": data[2][i + n]}
                             for name, data in measured.items()},
             "discarded_annotated": filtered_segments[i].discarded_bboxes if filtered_segments[i] else [],
             "discarded_detected": filtered_segments[i + n].discarded_bboxes if filtered_segments[i + n] else []}
            for i, ref in enumerate(refs)
        ],
    }
    reports = resolve_path(config["paths"]["reports_dir"])
    reports.mkdir(parents=True, exist_ok=True)
    stem = reports / "recognition_diagnostic"
    stem.with_suffix(".json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_gallery(stem.with_suffix(".html"), refs, [
        ("Modèle actif de référence", legacy_segments, measured["active"][1]),
        ("Filtrage seul", filtered_segments, measured["filter"][1]),
        ("Filtrage et K-NN réentraîné", filtered_segments, measured["combined"][1]),
    ])
    print(json.dumps({"selected": selected, "model_saved": saved}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--promote", action="store_true", help="Activate only if the validation gate passes.")
    run(promote=parser.parse_args().promote)
