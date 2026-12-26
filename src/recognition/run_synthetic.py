"""Build a separated synthetic corpus and compare training mixtures against real plates."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import joblib
import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from src.recognition.glyph_postprocess import predict_glyphs
from src.recognition.hog_features import extract_hog_features
from src.recognition.run_coverage import paired_cer_interval, provenance, read_train, read_variant, train_groups
from src.recognition.run_diagnostic import examine_crops
from src.recognition.synthetic_plates import font_files, render_plate, verified_segments
from src.recognition.train_knn import build_knn_pipeline
from src.recognition.validation_optimizer import _characters, _load_validation, _model_hash, _plate_metrics, _save
from src.segmentation.char_labeler import VALID_CLASSES
from src.segmentation.char_segmenter import segment_plate
from src.utils import load_config, resolve_path


RATIOS = (0.0, 0.25, 0.50, 1.0, 2.0)


def png_bytes(image):
    ok, data = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("Cannot encode synthetic artifact.")
    return data.tobytes()


def preview_image(rendered, verified, segmentation):
    image = segmentation.normalized_bgr.copy()
    for glyph in verified:
        x, y, w, h = glyph.box
        cv2.rectangle(image, (x, y), (x + w - 1, y + h - 1), (30, 165, 20), 2)
    return {"image": image, "text": rendered.text, "n": len(verified)}


def write_previews(path, previews):
    columns, cell_width, cell_height = 4, 280, 106
    canvas = np.full((3 * cell_height, columns * cell_width, 3), 246, dtype=np.uint8)
    for i, sample in enumerate(previews):
        x, y = i % columns * cell_width, i // columns * cell_height
        image = sample["image"]
        scale = min(266 / image.shape[1], 78 / image.shape[0])
        view = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        canvas[y + 6:y + 6 + view.shape[0], x + 5:x + 5 + view.shape[1]] = view
        cv2.putText(canvas, f'{sample["text"]} | {sample["n"]} verified', (x + 5, y + 99),
                    cv2.FONT_HERSHEY_SIMPLEX, .45, (35, 35, 35), 1, cv2.LINE_AA)
    if not cv2.imwrite(str(path), canvas):
        raise OSError(path)


def generate_corpus(output, previews_path, config, count, seed):
    rng = np.random.default_rng(seed)
    fonts = font_files()
    summary = Counter()
    accepted = Counter()
    corpus, plate_records, previews = [], [], defaultdict(list)
    seg_cfg = config["segmentation"]
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        staged = Path(directory) / "corpus.zip"
        with ZipFile(staged, "w", ZIP_DEFLATED) as archive:
            for i in range(count):
                required = VALID_CLASSES[i % len(VALID_CLASSES)]
                rendered = render_plate(rng, fonts[int(rng.integers(len(fonts)))], required)
                name = f"synthetic_{i:05d}"
                summary["rendered"] += 1
                summary["expected_glyphs"] += len(rendered.text)
                image = rendered.image
                h, w = image.shape[:2]
                segmentation = (segment_plate(image, config)
                                if h >= seg_cfg["min_plate_height"] and w >= seg_cfg["min_plate_width"] else None)
                matched = verified_segments(rendered, segmentation) if segmentation is not None else []
                if segmentation is None:
                    summary["skipped_size"] += 1
                else:
                    summary["segments"] += len(segmentation.char_bboxes)
                    summary["wrong_polarity"] += segmentation.polarity != rendered.polarity
                summary["plates_with_verified"] += bool(matched)
                plate_name, mask_name = f"plates/{name}.png", f"masks/{name}.png"
                archive.writestr(plate_name, png_bytes(image))
                archive.writestr(mask_name, png_bytes(rendered.ids))
                entries = []
                for glyph in matched:
                    path = f"characters/{glyph.label}/{name}_{glyph.index:02d}.png"
                    archive.writestr(path, png_bytes(glyph.image))
                    accepted[glyph.label] += 1
                    corpus.append((VALID_CLASSES.index(glyph.label), glyph.image))
                    entries.append({"file": path, "class": glyph.label, "mask_id": glyph.index,
                                    "segment_xywh": glyph.box, "reference_xywh": glyph.reference_box,
                                    "iou": round(glyph.iou, 5)})
                plate_records.append({"id": name, "image": plate_name, "mask": mask_name, "text": rendered.text,
                                      "scene": rendered.scene, "glyphs": entries,
                                      "normalized_size": list(segmentation.gray.shape[::-1]) if segmentation else None})
                if matched:
                    level = "small" if h <= 25 else "medium" if h <= 45 else "large"
                    key = level, rendered.scene["two_rows"]
                    if len(previews[key]) < 2:
                        previews[key].append(preview_image(rendered, matched, segmentation))
            archive.writestr("manifest.json", json.dumps({
                "seed": seed, "fonts": [item.name for item in fonts], "plates": plate_records, "summary": dict(summary),
                "verification": {"min_ink_recall": .78, "max_foreign_ink_ratio": .10, "min_box_iou": .55}
            }, indent=2))
        os.replace(staged, output)
    write_previews(previews_path, [sample for group in previews.values() for sample in group])
    return corpus, {**summary, "accepted_glyphs": len(corpus), "accepted_by_class": dict(sorted(accepted.items())),
                    "fonts": [item.name for item in fonts]}


def read_corpus(path):
    corpus, accepted = [], Counter()
    with ZipFile(path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        for plate in manifest["plates"]:
            for glyph in plate["glyphs"]:
                label = glyph["class"]
                buffer = np.frombuffer(archive.read(glyph["file"]), dtype=np.uint8)
                image = cv2.imdecode(buffer, cv2.IMREAD_GRAYSCALE)
                if image is None or image.shape != (32, 32) or plate["text"][glyph["mask_id"] - 1] != label:
                    raise ValueError(f"Invalid synthetic crop: {glyph}")
                corpus.append((VALID_CLASSES.index(label), image))
                accepted[label] += 1
    plates = manifest["plates"]
    summary = {
        "rendered": len(plates), "expected_glyphs": sum(len(plate["text"]) for plate in plates),
        "plates_with_verified": sum(bool(plate["glyphs"]) for plate in plates),
        "skipped_size": sum(plate["normalized_size"] is None for plate in plates),
        **manifest.get("summary", {}), "accepted_glyphs": len(corpus),
        "accepted_by_class": dict(sorted(accepted.items())), "fonts": manifest["fonts"],
    }
    return corpus, summary


def real_data(root, config):
    records = read_train(root, provenance(root))
    validation = _characters(root, "val")
    labels = defaultdict(set)
    for row in records:
        labels[row.image.tobytes()].add(row.label)
    seen = {image.tobytes() for _, image in validation}
    usable = []
    for record in records:
        pixels = record.image.tobytes()
        if pixels not in seen and len(labels[pixels]) == 1:
            usable.append(record)
            seen.add(pixels)
    group_by_source = train_groups(config)
    groups = [group_by_source[row.plate.split("_gt_")[0]] for row in usable]
    return records, usable, groups, validation


def enrichment_order(real_labels, synthetic_labels, seed):
    """Give each class three new glyphs before balancing the remaining training mix."""
    rng = np.random.default_rng(seed)
    pools = {i: list(rng.permutation(np.flatnonzero(synthetic_labels == i))) for i in range(len(VALID_CLASSES))}
    totals = Counter(real_labels)
    ranking = []
    for _ in range(3):
        for label, rows in pools.items():
            if rows:
                ranking.append(rows.pop())
                totals[label] += 1
    while pools:
        label = min(pools, key=lambda i: (totals[i], i))
        if not pools[label]:
            del pools[label]
            continue
        ranking.append(pools[label].pop())
        totals[label] += 1
    return np.asarray(ranking, dtype=int)


def mixed_data(X_real, y_real, X_synth, y_synth, order, ratio):
    n = round(len(y_real) * ratio)
    if n > len(order):
        raise ValueError(f"Need {n} verified synthetic characters for ratio {ratio}, found {len(order)}.")
    chosen = order[:n]
    return np.concatenate([X_real, X_synth[chosen]]), np.concatenate([y_real, y_synth[chosen]])


def compare_grouped_train(X_real, y_real, groups, X_synth, y_synth, params, seed):
    folds = GroupKFold(n_splits=3)
    predictions = {ratio: np.empty_like(y_real) for ratio in RATIOS}
    for i, (train, check) in enumerate(folds.split(X_real, y_real, groups)):
        order = enrichment_order(y_real[train], y_synth, seed + i)
        for ratio in RATIOS:
            X, y = mixed_data(X_real[train], y_real[train], X_synth, y_synth, order, ratio)
            model = build_knn_pipeline(**params)
            model.fit(X, y)
            predictions[ratio][check] = model.predict(X_real[check])
    return {ratio: {"macro_f1": float(f1_score(y_real, values, average="macro", zero_division=0)),
                    "accuracy": float(np.mean(values == y_real))} for ratio, values in predictions.items()}


def plate_metrics(texts, refs, partitions):
    result = {}
    for name, indices in partitions.items():
        metrics = _plate_metrics(texts, refs, indices)
        groups = defaultdict(list)
        for i in indices:
            text = refs[i]["text"]
            groups[text].append(texts[i] == text)
        metrics["registrations_any_exact"] = sum(any(values) for values in groups.values())
        metrics["registrations_all_exact"] = sum(all(values) for values in groups.values())
        result[name] = metrics
    return result


def can_promote(candidate, active, interval):
    """Demand a gain on distinct registrations in confirmation and no partition regression."""
    checks = ("group_exact", "registrations_any_exact")
    for name in ("selection", "confirmation"):
        if any(candidate[name][key] < active[name][key] for key in checks):
            return False
        if candidate[name]["group_cer"] > active[name]["group_cer"]:
            return False
    return (candidate["confirmation"]["registrations_any_exact"] >
            active["confirmation"]["registrations_any_exact"]
            and candidate["all"]["group_exact"] > active["all"]["group_exact"]
            and interval[1] < 0)


def ratio_key(ratio):
    return f"s{round(100 * ratio):03d}"


def run(count=1120, promote=False, reuse=False):
    config = load_config()
    seed = int(config["project"]["seed"]) + 518
    cv2.setNumThreads(1)
    root = resolve_path(config["paths"]["characters_dir"])
    reports = resolve_path(config["paths"]["reports_dir"])
    reports.mkdir(parents=True, exist_ok=True)
    model_path = resolve_path(config["knn"]["model_output_path"])
    reference_hash = _model_hash(model_path)
    active = joblib.load(model_path)
    profile = active.get("recognition_segmentation", {})
    if not profile.get("filter_plate_artifacts"):
        raise ValueError("Expected the active OpenCV artifact filter.")
    seg_config = {**config, "segmentation": {**config["segmentation"], **profile}}
    archive = root / "synthetic_plate_training.zip"
    if reuse:
        synthetic, coverage = read_corpus(archive)
    else:
        synthetic, coverage = generate_corpus(archive, reports / "synthetic_plate_examples.png", seg_config, count, seed)
    print(f"Corpus ready: {coverage['rendered']} plates, {len(synthetic)} verified glyphs", flush=True)
    full_train, real, groups, val_chars = real_data(root, config)
    hog = active["hog_params"]
    params = active["best_params"]
    X_real = np.stack([extract_hog_features(row.image, hog_cfg=hog) for row in real])
    y_real = np.asarray([VALID_CLASSES.index(row.label) for row in real])
    X_synth = np.stack([extract_hog_features(image, hog_cfg=hog) for _, image in synthetic])
    y_synth = np.asarray([label for label, _ in synthetic])
    if set(y_synth) != set(range(len(VALID_CLASSES))):
        raise ValueError("Generated glyph corpus does not cover the 36 classes.")
    with threadpool_limits(limits=2):
        cv = compare_grouped_train(X_real, y_real, groups, X_synth, y_synth, params, seed)
        selected_ratio = max(RATIOS[1:], key=lambda r: (cv[r]["macro_f1"], cv[r]["accuracy"], -r))
        order = enrichment_order(y_real, y_synth, seed)
        models, mixtures = {}, {}
        for ratio in RATIOS:
            X, y = mixed_data(X_real, y_real, X_synth, y_synth, order, ratio)
            key = ratio_key(ratio)
            model = build_knn_pipeline(**params)
            model.fit(X, y)
            models[key] = (model, VALID_CLASSES, None)
            mixtures[key] = {
                "ratio_to_real": ratio, "real": len(y_real), "synthetic": len(y) - len(y_real),
                "synthetic_fraction": (len(y) - len(y_real)) / len(y),
                "trained_classes": [VALID_CLASSES[i] for i in model.named_steps["knn"].classes_],
                "synthetic_counts": {label: int(np.sum(y[len(y_real):] == i))
                                     for i, label in enumerate(VALID_CLASSES)},
                "train_grouped_cv": cv[ratio],
            }
        print(f"Train grouped selection: {ratio_key(selected_ratio)}", flush=True)
        refs, gt, det, val_coverage = _load_validation(config)
        segmented = examine_crops(gt + det, config, profile)
        partitions = {part: [i for i, ref in enumerate(refs) if ref["partition"] == part]
                      for part in ("selection", "confirmation")}
        partitions["all"] = list(range(len(refs)))
        models = {"active": (active["pipeline"], active["classes"], active.get("recognition_glyph_policy")), **models}
        results, predictions = {}, {}
        n = len(refs)
        for name, (model, labels, policy) in models.items():
            texts, _ = read_variant(segmented, model, labels, hog, policy)
            votes = predict_glyphs([image for _, image in val_chars], model, labels, hog)
            results[name] = {
                "end_to_end": plate_metrics(texts[n:], refs, partitions),
                "annotation_crop": plate_metrics(texts[:n], refs, partitions),
                "character_accuracy": float(np.mean([label == vote.char
                    for (label, _), vote in zip(val_chars, votes, strict=True)])),
            }
            predictions[name] = texts
    selected = ratio_key(selected_ratio)
    interval = paired_cer_interval(predictions["active"][n:], predictions[selected][n:], refs, seed)
    eligible = can_promote(results[selected]["end_to_end"], results["active"]["end_to_end"], interval)
    saved = eligible and promote
    if saved:
        _save({
            "model_type": active["model_type"], "classes": VALID_CLASSES,
            "label_to_idx": {c: i for i, c in enumerate(VALID_CLASSES)}, "pipeline": models[selected][0],
            "hog_params": hog, "best_params": params, "recognition_segmentation": profile,
        }, model_path, reference_hash)
    payload = {
        "scope": ["train_real", "train_synthetic", "val_real"], "test_accessed": False,
        "corpus": coverage, "archive_path": archive.relative_to(resolve_path(".")).as_posix(),
        "archive_sha256": _model_hash(archive), "seed": seed, "real_crops_on_disk": len(full_train),
        "real_crops_used": len(real), "train_source_groups": len(set(groups)),
        "real_counts": dict(sorted(Counter(row.label for row in real).items())),
        "model_sha256_before": reference_hash, "model_sha256_after": _model_hash(model_path),
        "model_saved": saved, "promotion_gate_passed": eligible, "active_segmentation": profile,
        "fixed_knn": params, "selected_by_training_cv": selected, "paired_group_cer_delta_ci95": interval,
        "active_classes": [active["classes"][i] for i in active["pipeline"].named_steps["knn"].classes_],
        "matched_detections": sum(crop is not None for crop in det), "validation_coverage": val_coverage,
        "mixtures": mixtures, "results": results,
        "per_plate": [{**ref, "readings": {name: {"ground_truth_crop": texts[i], "end_to_end": texts[n + i]}
                                          for name, texts in predictions.items()}} for i, ref in enumerate(refs)],
    }
    (reports / "synthetic_recognition.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"selected": selected, "model_saved": saved,
                      "results": {k: v["end_to_end"]["all"] for k, v in results.items()}}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plates", type=int, default=1120)
    parser.add_argument("--promote", action="store_true")
    parser.add_argument("--reuse-corpus", action="store_true")
    args = parser.parse_args()
    run(args.plates, promote=args.promote, reuse=args.reuse_corpus)
