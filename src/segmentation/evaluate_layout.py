"""Compare the active segmentation and the independent candidate on validation."""

import argparse
from collections import Counter, defaultdict
from html import escape
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from src.detection.plate_extractor import crop_plate_from_original
from src.evaluation.detection_eval import compute_iou_xyxy
from src.recognition.pipeline import PlateRecognitionPipeline
from src.recognition.run_manual_audit import local_polygons
from src.recognition.run_diagnostic import _png_tag
from src.segmentation.char_segmenter import segment_plate
from src.segmentation.layout_segmenter import segment_layout
from src.utils import load_config, resolve_path


def box_polygon(box):
    x, y, w, h = box
    return [[x, y], [x+w, y], [x+w, y+h], [x, y+h]]


def project(polygons, matrix):
    if not len(polygons):
        return np.empty((0, 4, 2), np.float32)
    return cv2.perspectiveTransform(np.asarray(polygons, np.float32).reshape(-1, 1, 2), matrix).reshape(-1, 4, 2)


def measure(expected, actual):
    """Match polygons one-to-one at IoU >= .50, then diagnose geometric errors."""
    iou = np.zeros((len(expected), len(actual)))
    linked = np.zeros_like(iou, dtype=bool)
    for i, target in enumerate(expected):
        for j, segment in enumerate(actual):
            area, _ = cv2.intersectConvexConvex(target, segment)
            a, b = cv2.contourArea(target), cv2.contourArea(segment)
            if area > 0 and min(a, b) > 0:
                iou[i, j] = area / (a + b - area)
                linked[i, j] = area / a >= .17 and area / b >= .20
    rows, cols = linear_sum_assignment(-(iou + 100 * (iou >= .50)))
    pairs = [(int(i), int(j)) for i, j in zip(rows, cols) if iou[i, j] >= .50]
    reference_degree = linked.sum(axis=1)
    segment_degree = linked.sum(axis=0)
    reading_order = [i for i, _ in sorted(pairs, key=lambda pair: pair[1])]
    return {
        "reference": len(expected), "segments": len(actual), "matches": len(pairs),
        "iou_sum": round(sum(iou[i, j] for i, j in pairs), 6),
        "exact_layout": int(len(pairs) == len(expected) == len(actual)
                            and reading_order == sorted(reading_order)),
        "split_glyphs": int((reference_degree > 1).sum()),
        "merged_segments": int((segment_degree > 1).sum()),
        "missing_glyphs": int((reference_degree == 0).sum()),
        "parasites": int((segment_degree == 0).sum()),
        "order_inversions": int(sum(i > j for k, i in enumerate(reading_order) for j in reading_order[k+1:])),
        "pairs": pairs,
        "linked_references": [np.flatnonzero(col).tolist() for col in linked.T],
    }


def summarize(cases):
    numeric = ("reference", "segments", "matches", "iou_sum", "exact_layout", "split_glyphs",
               "merged_segments", "missing_glyphs", "parasites", "order_inversions")
    total = {key: sum(c[key] for c in cases) for key in numeric}
    ref, seg, hits = (total[key] for key in ("reference", "segments", "matches"))
    total.update(plates=len(cases), precision=hits/seg if seg else 0, recall=hits/ref if ref else 0,
                 f1=2*hits/(ref+seg) if ref+seg else 0, mean_matched_iou=total["iou_sum"]/hits if hits else 0)
    if cases and "ms" in cases[0]:
        total["median_ms"] = float(np.median([row["ms"] for row in cases]))
    return total


def overlay(image, polygons, color):
    canvas = image.copy()
    for i, polygon in enumerate(polygons, 1):
        pts = np.rint(polygon).astype(np.int32)
        cv2.polylines(canvas, [pts], True, color, 1, cv2.LINE_AA)
        cv2.putText(canvas, str(i), tuple(pts[0] + [0, -3]), cv2.FONT_HERSHEY_SIMPLEX,
                    .37, color, 1, cv2.LINE_AA)
    return canvas


def panel(title, image, matrix, expected, boxes, glyphs, truth, stats, method, mask):
    reference = overlay(image, project(expected, matrix), (30, 158, 240))
    comparison = overlay(reference, [box_polygon(box) for box in boxes], (45, 209, 66))
    grade = {j: i for i, j in stats["pairs"]}
    figures = []
    for j, crop in enumerate(glyphs):
        linked = "".join(truth[i] for i in stats["linked_references"][j])
        label = truth[grade[j]] if j in grade else f"≈{linked}" if linked else "∅"
        figures.append(f'<figure>{_png_tag(crop, "Glyphe")}<figcaption>{j+1} · {escape(label)}'
                       '</figcaption></figure>')
    return (f'<section><h3>{title}</h3><p>{escape(method)} · '
            f'{stats["matches"]}/{stats["reference"]} appariés · {stats["segments"]} segments</p>'
            f'{_png_tag(comparison, "Contours automatiques et manuels")}<div class="glyphs">'
            f'{"".join(figures)}</div><details><summary>Masque</summary>{_png_tag(mask, "Masque")}</details></section>')


PAGE = """<!doctype html><html lang="fr"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PlateVision · Audit géométrique de segmentation</title>
<style>body{font:15px system-ui;color:#dbeafe;background:#0f172a;margin:24px auto;padding:0 16px;max-width:1460px}
article{margin:24px 0;background:#1e293b;border-radius:12px;padding:16px}
.columns{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,320px),1fr));gap:16px}
section{min-width:0;padding:10px;background:#111827;border-radius:8px}
img{max-width:100%;height:auto;image-rendering:pixelated}
.glyphs{display:flex;flex-wrap:wrap;gap:5px;margin:10px 0}figure{margin:0;text-align:center}
figcaption{font-size:11px}h2,h3{margin-top:0}summary{cursor:pointer}a{color:#93c5fd}
</style><h1>Audit géométrique de segmentation</h1>
<p>Orange pour la référence manuelle, vert pour les segments OpenCV.
Les étiquettes représentent les caractères correspondants selon la géométrie. ∅ indique un parasite.
≈ signale un recouvrement insuffisant pour un appariement univoque à IoU ≥ 0,50.</p>"""


def audit(partition):
    config = load_config()
    pipeline = PlateRecognitionPipeline(config=config)
    characters = resolve_path(config["paths"]["characters_dir"])
    reports = resolve_path(config["paths"]["reports_dir"])
    ground = resolve_path(config["plate_extraction"]["ground_truth_dir"])
    raw = resolve_path(config["paths"]["raw_images_dir"])
    files = {"development": "manual_reference_20.json",
             "holdout": "manual_reference_segmentation_holdout.json"}
    manifests = {key: json.loads((characters / name).read_text(encoding="utf-8-sig"))
                 for key, name in files.items()}
    if any(m["source_split"] != "val" for m in manifests.values()):
        raise ValueError("All reference images must come from validation.")
    groups = [{row["text"] for row in m["plates"]} for m in manifests.values()]
    if groups[0] & groups[1]:
        raise ValueError("The two reference sets share registrations.")
    metadata = json.loads((ground / "metadata.json").read_text(encoding="utf-8"))
    validation = {Path(row["crop_file"]).stem: row for row in metadata["splits"]["val"]["plates"]}
    manifest = manifests[partition]
    cases, page = [], [PAGE, f"<p>Partition : {partition}</p>"]
    aggregate = defaultdict(list)
    methods = defaultdict(list)
    chosen = defaultdict(Counter)
    for row in manifest["plates"]:
        ident = f'Cars{row["id"]}'
        reference_box = validation[f"{ident}_gt_0"]["bbox_xyxy"]
        image = cv2.imread(str(raw / f"{ident}.png"))
        if image is None:
            raise ValueError(f"Image manquante : {ident}")
        rw, rh = np.subtract(reference_box[2:], reference_box[:2])
        expected = np.asarray(local_polygons(row, np.array(manifest["coordinate_size"]),
                                             np.array(reference_box[:2]), [rw, rh], [rw, rh], [rw, rh]), np.float32)
        truth = row["text"]
        detections, _ = pipeline.detector.detect(image)
        best = max(detections, key=lambda det: compute_iou_xyxy(det["bbox_xyxy"], reference_box), default=None)
        iou = compute_iou_xyxy(best["bbox_xyxy"], reference_box) if best else 0.0
        detected = iou >= config["evaluation"]["iou_match_threshold"]
        record = {"image": ident, "text": truth, "detection_iou": iou, "detected": detected}
        page.append(f"<article><h2>{ident} · {escape(truth)}</h2>"
                    f"<p>Crop de référence {rw} × {rh} px · IoU YOLO {iou:.3f}</p>")
        for origin, bbox in (("reference", reference_box), ("yolo", best["bbox_xyxy"] if detected else None)):
            if bbox is None:
                page.append("<p>Aucune détection YOLO appariée.</p>")
                continue
            page.append(f'<h3>{"Crop de référence" if origin == "reference" else "Coordonnées YOLO"}</h3>'
                        '<div class="columns">')
            started = perf_counter()
            crop, (x, y, _, _) = crop_plate_from_original(
                image, bbox, padding_px=pipeline.padding_px if origin == "yolo" else 0,
                min_crop_size=pipeline.min_crop_size)
            active = None
            if crop is not None and crop.shape[0] >= pipeline.min_plate_height and crop.shape[1] >= pipeline.min_plate_width:
                active = segment_plate(crop, pipeline.config)
            active_ms = (perf_counter() - started) * 1000
            started = perf_counter()
            candidate = segment_layout(image, bbox)
            candidate_ms = (perf_counter() - started) * 1000
            record[origin] = {}
            if active is not None:
                sx = active.gray.shape[1] / crop.shape[1]
                sy = active.gray.shape[0] / crop.shape[0]
                matrix = np.array([[sx, 0, -sx*x], [0, sy, -sy*y], [0, 0, 1]])
                actual = project([box_polygon(b) for b in active.char_bboxes], np.linalg.inv(matrix))
                baseline = measure(expected, actual)
                page.append(panel("OpenCV actif", active.normalized_bgr, matrix, expected, active.char_bboxes,
                                  active.char_images_32, truth, baseline, f"{active.method} · {active.polarity}",
                                  active.binary))
            else:
                baseline = measure(expected, [])
                page.append("<section><h3>OpenCV actif</h3><p>Crop absent ou trop petit.</p></section>")
            baseline["ms"] = active_ms
            matrix = candidate.original_to_plate
            inverse = np.linalg.inv(matrix)
            alternatives = {}
            for choice in candidate.hypotheses:
                key = f"{choice.method}/{choice.polarity}"
                actual = project([box_polygon(b) for b in choice.boxes], inverse)
                result = measure(expected, actual)
                alternatives[key] = {**result, "score_geometry": choice.score}
                methods[origin, key].append(result)
            choice = candidate.selected
            key = f"{choice.method}/{choice.polarity}"
            chosen[origin][key] += 1
            reconstructed = {**alternatives[key], "ms": candidate_ms}
            page.append(panel("OpenCV reconstruit", candidate.plate, matrix, expected, choice.boxes,
                              candidate.glyphs(), truth, reconstructed, f"{key} · {candidate.rectification}", choice.mask))
            page.append("</div>")
            record[origin] = {"active": baseline, "candidate": reconstructed, "hypotheses": alternatives,
                              "chosen": key, "rectification": candidate.rectification,
                              "candidate_crop": candidate.crop_xyxy, "candidate_rows": len(choice.rows)}
            aggregate[origin, "active"].append(baseline)
            aggregate[origin, "candidate"].append(reconstructed)
        page.append("</article>")
        cases.append(record)
        print(ident, *(f"{where} {record[where]['active']['matches']}/{record[where]['candidate']['matches']} "
                       f"({record[where]['chosen']})" for where in ("reference", "yolo") if where in record), flush=True)
    results = {"partition": partition, "detected": sum(c["detected"] for c in cases), "cases": cases,
               "summary": {f"{a}/{b}": summarize(vals) for (a, b), vals in aggregate.items()},
               "hypotheses": {f"{a}/{b}": summarize(vals) for (a, b), vals in methods.items()},
               "chosen": dict(chosen)}
    outfile = reports / f"segmentation_layout_{partition}"
    outfile.with_suffix(".json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    outfile.with_suffix(".html").write_text("\n".join(page) + "</html>", encoding="utf-8")
    print(json.dumps(results["summary"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("partition", choices=("development", "holdout"))
    audit(parser.parse_args().partition)
