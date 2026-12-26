"""Audit the received archive and measure the Kaggle-only K-NN reference."""

from collections import Counter
from pathlib import Path
import json
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import cv2
import joblib
import numpy as np
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

from src.recognition.run_coverage import paired_cer_interval, read_variant
from src.recognition.run_diagnostic import examine_crops
from src.recognition.run_synthetic import plate_metrics, real_data
from src.recognition.train_knn import build_knn_pipeline
from src.recognition.validation_optimizer import _features, _load_validation, _model_hash
from src.segmentation.char_labeler import VALID_CLASSES
from src.utils import load_config, resolve_path


def archive_audit(archive, raw, manifest):
    images = {p.stem: p for p in (archive / "images").glob("*.png")}
    annotations = {p.stem: p for p in (archive / "annotations").glob("*.xml")}
    summary = {
        "image_files": len(images), "xml_files": len(annotations),
        "unpaired_names": sorted(images.keys() ^ annotations.keys()),
        "same_image_inventory_as_kaggle": images.keys() == {p.stem for p in (raw / "images").glob("*.png")},
        "same_xml_inventory_as_kaggle": annotations.keys() == {p.stem for p in (raw / "annotations").glob("*.xml")},
        "inspected_splits": {},
    }
    for split in ("train", "val"):
        counts, labels = Counter(), Counter()
        sizes, contrasts = [], []
        for row in manifest["splits"][split]["items"]:
            stem = row["stem"]
            counts["items"] += 1
            if stem not in images or stem not in annotations:
                counts["missing_pair"] += 1
                continue
            png, xml = images[stem], annotations[stem]
            data, markup = png.read_bytes(), xml.read_bytes()
            counts["identical_images"] += data == (raw / "images" / png.name).read_bytes()
            counts["identical_xml"] += markup == (raw / "annotations" / xml.name).read_bytes()
            image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            if image is None:
                counts["unreadable_image"] += 1
                continue
            h, w = image.shape
            root = ET.fromstring(markup)
            counts["xml_image_size_mismatch"] += (
                int(root.findtext("size/width")), int(root.findtext("size/height"))
            ) != (w, h)
            counts["xml_filename_mismatch"] += root.findtext("filename") != png.name
            for obj in root.findall("object"):
                label = obj.findtext("name", "").strip()
                labels[label] += 1
                x, y, right, bottom = [int(obj.findtext(f"bndbox/{key}")) for key in ("xmin", "ymin", "xmax", "ymax")]
                if not (0 <= x < right <= w and 0 <= y < bottom <= h):
                    counts["invalid_boxes"] += 1
                    continue
                if label == "licence":
                    sizes.append((right - x, bottom - y))
                    crop = image[y:bottom, x:right]
                    contrasts.append(float(np.percentile(crop, 95) - np.percentile(crop, 5)))
        size = np.array(sizes)
        summary["inspected_splits"][split] = {
            "counts": dict(counts), "annotation_classes": dict(labels),
            "character_annotations": {label: labels[label] for label in VALID_CLASSES},
            "valid_plate_boxes": len(sizes),
            "plate_width_min_median_max": [float(v) for v in np.percentile(size[:, 0], [0, 50, 100])],
            "plate_height_min_median_max": [float(v) for v in np.percentile(size[:, 1], [0, 50, 100])],
            "plate_height_under_20px": int(np.sum(size[:, 1] < 20)),
            "plate_contrast_p95_minus_p05_median": float(np.median(contrasts)),
        }
    return summary


def oracle_validation(root):
    with ZipFile(root / "manual_reference_20_crops.zip") as archive:
        rows = []
        for name in archive.namelist():
            path = Path(name)
            if len(path.parts) != 2 or path.suffix.lower() != ".png":
                continue
            image = cv2.imdecode(np.frombuffer(archive.read(name), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            rows.append((path.stem.split("_")[-1], image))
        return rows


def comparison(config, reports, active):
    root = resolve_path(config["paths"]["characters_dir"])
    all_records, usable, groups, validation = real_data(root, config)
    hog, params = active["hog_params"], active["best_params"]
    features = _features([record.image for record in usable], hog)
    labels = [VALID_CLASSES.index(record.label) for record in usable]
    model = build_knn_pipeline(**params)
    model.fit(features, labels)

    refs, crops, detections, coverage = _load_validation(config)
    segments = examine_crops(crops + detections, config, active.get("recognition_segmentation", {}))
    partitions = {key: [i for i, row in enumerate(refs) if row["partition"] == key]
                  for key in ("selection", "confirmation")}
    partitions["all"] = list(range(len(refs)))
    n = len(refs)
    glyph_sets = {"existing_glyphs": validation, "manual_boxes": oracle_validation(reports)}
    glyph_inputs = {
        key: ([label for label, _ in rows], _features([img for _, img in rows], hog))
        for key, rows in glyph_sets.items()
    }
    scores, readings = {}, {}
    for source, classifier, classes, policy in (
        ("active", active["pipeline"], active["classes"], active.get("recognition_glyph_policy")),
        ("retrained_kaggle_only", model, VALID_CLASSES, None),
    ):
        texts, _ = read_variant(segments, classifier, classes, hog, policy)
        classification = {}
        for key, (truth, matrix) in glyph_inputs.items():
            predicted = [classes[i] for i in classifier.predict(matrix)]
            correct = sum(a == b for a, b in zip(truth, predicted, strict=True))
            classification[key] = {"samples": len(truth), "correct": correct, "accuracy": correct / len(truth),
                                   "macro_f1": float(f1_score(truth, predicted, average="macro", zero_division=0))}
        readings[source] = texts[n:]
        scores[source] = {"classification": classification,
                          "reference_crop": plate_metrics(texts[:n], refs, partitions),
                          "end_to_end": plate_metrics(texts[n:], refs, partitions)}
    return {
        "kaggle_crop_counts": {"on_disk": len(all_records), "used": len(usable), "train_groups": len(set(groups)),
                               "counts_by_class": dict(sorted(Counter(record.label for record in usable).items()))},
        "fixed_knn": params, "validation_coverage": coverage, "matched_yolo": sum(x is not None for x in detections),
        "scores": scores,
        "group_cer_delta_ci_95": paired_cer_interval(readings["active"], readings["retrained_kaggle_only"], refs, 42),
        "per_plate": [{**ref, **{key: texts[i] for key, texts in readings.items()}} for i, ref in enumerate(refs)],
    }


def main():
    config = load_config()
    cv2.setNumThreads(1)
    reports = resolve_path(config["paths"]["reports_dir"])
    processed = resolve_path(config["paths"]["processed_dir"])
    raw = resolve_path(config["paths"]["raw_images_dir"]).parent
    manifest = json.loads((processed / "split_manifest.json").read_text(encoding="utf-8"))
    audit = archive_audit(resolve_path("data/archive (1)"), raw, manifest)
    source_file = resolve_path(config["knn"]["model_output_path"])
    original_hash = _model_hash(source_file)
    active = joblib.load(source_file)
    with threadpool_limits(limits=2):
        old_only = comparison(config, reports, active)
    if _model_hash(source_file) != original_hash:
        raise RuntimeError("The active K-NN changed during the audit.")
    result = {"archive": audit, "kaggle_only": old_only, "active_model_sha256": original_hash,
              "new_dataset_training": None, "combined_training": None, "activated": False}
    (reports / "received_archive_audit.json").write_text(json.dumps(result, indent=2, ensure_ascii=False),
                                                       encoding="utf-8")
    print(json.dumps({"archive": audit, "scores": old_only["scores"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
