"""Read-only oracle-box audit on 20 hand-annotated validation plates."""

from __future__ import annotations

import json
from collections import Counter
from html import escape
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import joblib
import numpy as np

from src.evaluation.detection_eval import compute_iou_xyxy
from src.evaluation.global_eval import compute_cer
from src.recognition.hog_features import extract_hog_features
from src.recognition.pipeline import PlateRecognitionPipeline
from src.recognition.run_diagnostic import _png_tag
from src.recognition.validation_optimizer import _model_hash
from src.segmentation.char_segmenter import _normalize_plate_size, resize_char_32x32, segment_plate
from src.utils import load_config, resolve_path


def _png(img):
    ok, data = cv2.imencode(".png", img)
    if not ok:
        raise ValueError("Failed to encode crop.")
    return data.tobytes()


def local_polygons(row, annotation_size, origin, image_size, norm_size, source_size):
    """Transfer hand-drawn coordinates from the reference view to a target crop."""
    polygons = row.get("polygons")
    if polygons is None:
        polygons = [[a, b, c, b, c, d, a, d] for a, b, c, d in row["boxes"]]
    projected = []
    for shape in polygons:
        points = np.asarray(shape, dtype=float).reshape(-1, 2)
        points = (points / annotation_size * source_size + origin) / image_size * norm_size
        projected.append(points)
    return projected


def rectangles(polygons):
    return [[float(v) for v in (*p.min(axis=0), *(p.max(axis=0) - p.min(axis=0)))] for p in polygons]


def manual_crops(gray, row, polygons):
    polarity = row.get("polarity", "dark_on_light")
    h, w = gray.shape
    out = []
    for points in polygons:
        x, y = np.maximum(0, np.floor(points.min(axis=0)).astype(int))
        right, bottom = np.minimum((w, h), np.ceil(points.max(axis=0)).astype(int))
        if x >= right or y >= bottom:
            out.append(None)
            continue
        if "polygons" not in row:
            image = resize_char_32x32(gray, [x, y, right - x, bottom - y], polarity)
        else:
            region = gray[y:bottom, x:right].copy()
            mask = np.zeros(region.shape, np.uint8)
            cv2.fillPoly(mask, [np.rint(points - (x, y)).astype(np.int32)], 255)
            if not np.any(mask):
                out.append(None)
                continue
            region[mask == 0] = np.percentile(region[mask > 0], 82 if polarity == "dark_on_light" else 18)
            image = resize_char_32x32(region, [0, 0, region.shape[1], region.shape[0]], polarity)
        out.append(image)
    return out


def classify(images, pipe, visualize=False):
    rows = []
    for image in images:
        if image is None:
            rows.append(None)
            continue
        if visualize:
            vector, view = extract_hog_features(image, pipe.hog_params, visualize=True)
        else:
            vector = extract_hog_features(image, pipe.hog_params)
            view = None
        rows.append((image, vector, view))
    vectors = [row[1] for row in rows if row is not None]
    if not vectors:
        return [None for _ in images]
    matrix = np.stack(vectors)
    model = pipe.knn_pipeline
    encoded = iter(model.predict(matrix))
    confidence = iter(model.predict_proba(matrix).max(axis=1))
    nearest = iter(model.named_steps["knn"].kneighbors(model[:-1].transform(matrix), n_neighbors=1)[0][:, 0])
    output = []
    for row in rows:
        if row is None:
            output.append(None)
        else:
            image, vector, view = row
            if view is not None:
                view = cv2.applyColorMap(cv2.normalize(view, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U),
                                         cv2.COLORMAP_VIRIDIS)
            output.append({
                "prediction": pipe.classes[int(next(encoded))], "vote": float(next(confidence)),
                "distance": float(next(nearest)), "nonzero_hog": int(np.count_nonzero(vector)),
                "finite": bool(np.isfinite(vector).all()), "hog_norm": float(np.linalg.norm(vector)),
                "image": image, "hog": view,
            })
    return output


def intersection(a, b):
    x, y, w, h = a
    u, v, bw, bh = b
    return max(0, min(x + w, u + bw) - max(x, u)) * max(0, min(y + h, v + bh) - max(y, v))


def alignment(manual, automatic, reference, predictions, image_shape):
    """Associate boxes geometrically. Reference strings never participate in association."""
    h, w = image_shape
    by_reference = [[] for _ in manual]
    by_segment = [[] for _ in automatic]
    overlaps = {}
    for i, truth in enumerate(manual):
        for j, box in enumerate(automatic):
            area = intersection(truth, box)
            if area / (truth[2] * truth[3]) >= .17 and area / (box[2] * box[3]) >= .20:
                by_reference[i].append(j)
                by_segment[j].append(i)
                overlaps[i, j] = area / (truth[2] * truth[3] + box[2] * box[3] - area)
    types = []
    for i, neighbors in enumerate(by_reference):
        box = manual[i]
        in_view = intersection(box, [0, 0, w, h]) / (box[2] * box[3])
        if in_view < .90:
            status = "clipped"
        elif not neighbors:
            status = "missing"
        elif len(neighbors) > 1:
            status = "split"
        elif len(by_segment[neighbors[0]]) > 1:
            status = "merged"
        elif overlaps[i, neighbors[0]] < .50:
            status = "poor_overlap"
        elif predictions[neighbors[0]] != reference[i]:
            status = "matched_wrong"
        else:
            status = "matched_correct"
        types.append(status)
    by_reading_order = [linked[0] for j, linked in enumerate(by_segment) if len(linked) == 1
                        and types[linked[0]] in {"matched_correct", "matched_wrong"}]
    inversions = sum(a > b for i, a in enumerate(by_reading_order) for b in by_reading_order[i + 1:])
    return {
        "reference_status": types, "segment_truth_index": by_segment,
        "extras": sum(not values for values in by_segment), "reading_order_inversions": inversions,
        "reference_to_segment": by_reference, "one_to_one_ious": [
            overlaps[i, neighbors[0]] for i, neighbors in enumerate(by_reference)
            if types[i] in {"matched_correct", "matched_wrong"}
        ],
    }


def _boxes(image, boxes, labels, color):
    out = image.copy()
    for (x, y, w, h), label in zip(boxes, labels, strict=True):
        left, top, right, bottom = map(round, (x, y, x + w, y + h))
        cv2.rectangle(out, (left, top), (right - 1, bottom - 1), color, 1)
        cv2.putText(out, label, (left, max(10, top - 2)), cv2.FONT_HERSHEY_SIMPLEX, .40, color, 1, cv2.LINE_AA)
    return out


def _compact(row):
    return {key: value for key, value in row.items() if key not in {"image", "hog"}} if row else None


def summary(texts, refs):
    return {"exact": sum(a == b for a, b in zip(texts, refs, strict=True)), "plates": len(refs),
            **compute_cer(texts, refs)}


def compare_manual_controls(crop, gt, row, annotation_size, polygons, original, pipe):
    """Change one input condition at a time, at fixed manually annotated geometry."""
    truth = row["text"]
    baseline = sum(v["prediction"] == char for v, char in zip(original, truth, strict=True))
    resolution = None
    if crop.shape[0] >= 30:
        low_h = 18
        low_w = round(crop.shape[1] * low_h / crop.shape[0])
        low = cv2.resize(crop, (low_w, low_h), interpolation=cv2.INTER_AREA)
        normal = _normalize_plate_size(low, pipe.config["segmentation"]["normalized_plate_height"])
        gray = cv2.cvtColor(normal, cv2.COLOR_BGR2GRAY)
        size = np.asarray(gray.shape[::-1])
        new_boxes = local_polygons(row, annotation_size, 0, size, size, size)
        votes = classify(manual_crops(gray, row, new_boxes), pipe)
        resolution = {"samples": len(truth), "baseline_correct": baseline,
                      "perturbed_correct": sum(v["prediction"] == char for v, char in zip(votes, truth, strict=True))}
    polarity = None
    if gt.polarity != row.get("polarity", "dark_on_light"):
        votes = classify(manual_crops(gt.gray, {**row, "polarity": gt.polarity}, polygons), pipe)
        polarity = {"samples": len(truth), "baseline_correct": baseline,
                    "perturbed_correct": sum(v["prediction"] == char for v, char in zip(votes, truth, strict=True))}
    return resolution, polarity


def _grid_auto(seg, predictions, matched, text):
    ids = [str(i + 1) for i in range(len(seg.char_bboxes))]
    image = _boxes(seg.normalized_bgr, seg.char_bboxes, ids, (45, 185, 55))
    for (x, y, w, h), _ in seg.discarded_bboxes:
        cv2.rectangle(image, (x, y), (x + w - 1, y + h - 1), (0, 135, 255), 1)
    gallery = []
    for i, (crop, prediction) in enumerate(zip(seg.char_images_32, predictions, strict=True)):
        expected = ("".join(text[j] for j in matched["segment_truth_index"][i]) or "∅") if matched else "?"
        gallery.append(f'<figure>{_png_tag(crop, f"Segment {i + 1}")}'
                       f'<figcaption>{i + 1} · {escape(expected)} → <b>{escape(prediction)}</b></figcaption></figure>')
    return (_png_tag(image, "Contours OpenCV numérotés")
            + f'<div class="glyphs">{"".join(gallery)}</div>'
            + f'<p>Polarité {seg.polarity} · seuil {seg.method} · {len(seg.discarded_bboxes)} contours filtrés (orange).</p>'
            + f'<details><summary>Masque binaire et morphologie</summary>{_png_tag(seg.binary, "Binaire")}'
              f'{_png_tag(seg.morphed, "Morphologie")}</details>')


def _gallery_head():
    return """<!doctype html><html lang="fr"><meta charset="utf-8"><title>PlateVision · Référence manuelle</title>
<style>body{font:15px system-ui;max-width:1260px;margin:auto;padding:1.5rem;color:#16213b;background:#f5f6fb}
article{border-top:1px solid #ccd6ed;padding-block:1rem}article img{max-width:100%;height:auto}
.panels,.glyphs{display:flex;gap:.6rem;flex-wrap:wrap}section{flex:1 1 350px;background:white;border-radius:10px;padding:.65rem}
figure{margin:.2rem;text-align:center;font-size:.75rem}figure img{width:46px;image-rendering:pixelated}
h2,h3{margin:.3rem 0}details{margin:.65rem 0}.bad{color:#a1222d}</style>
<h1>Référence manuelle · 20 plaques de validation</h1>
<p>Chaque vignette se lit « étiquette réelle → prédiction ». ∅ indique un contour
sans caractère de référence. Une chaîne de plusieurs lettres sous une seule vignette signale
une boîte qui chevauche plusieurs glyphes. Le point d’interrogation signale l’absence
de référence pour Cars2. Les vues HOG proviennent des crops manuels.</p>"""


def run():
    config = load_config()
    pipe = PlateRecognitionPipeline(config)
    active_hash = _model_hash(pipe.knn_path)
    cv2.setNumThreads(1)
    root = resolve_path(config["plate_extraction"]["ground_truth_dir"])
    models = joblib.load(pipe.knn_path)
    trained = {models["classes"][i] for i in models["pipeline"].named_steps["knn"].classes_}
    manifest = resolve_path(config["paths"]["characters_dir"]) / "manual_reference_20.json"
    annotations = json.loads(manifest.read_text(encoding="utf-8-sig"))
    references = annotations["plates"]
    if len(references) != 20 or len({row["text"] for row in references}) != 20 or annotations["source_split"] != "val":
        raise ValueError("Expected twenty distinct validation registrations.")
    plate_data = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    val_meta = {Path(row["crop_file"]).stem: row for row in plate_data["splits"]["val"]["plates"]}
    reports = resolve_path(config["paths"]["reports_dir"])
    raw = resolve_path(config["paths"]["raw_images_dir"])
    annotation_size = np.asarray(annotations["coordinate_size"])
    chosen = pipe.config["segmentation"]
    normalized_h = chosen["normalized_plate_height"]
    corpus_path = reports / "manual_reference_20_crops.zip"
    html = [_gallery_head()]
    cases, descriptors = [], []
    controls = {"downsample_to_18px_height": Counter(), "automatic_polarity_on_manual_boxes": Counter()}
    with ZipFile(corpus_path, "w", ZIP_DEFLATED) as archive:
        archive.writestr("annotations.json", manifest.read_bytes())
        for row in references:
            stem = f'Cars{row["id"]}'
            name = f"{stem}_gt_0"
            metadata = val_meta[name]
            truth = row["text"]
            crop = cv2.imread(str(root / "val" / f"{name}.png"))
            vehicle = cv2.imread(str(raw / f"{stem}.png"))
            gt = segment_plate(crop, pipe.config)
            full = pipe.predict(vehicle)
            raw_size = np.asarray(crop.shape[:2][::-1])
            gt_size = np.asarray(gt.gray.shape[::-1])
            polygon = local_polygons(row, annotation_size, 0, raw_size, gt_size, raw_size)
            if len(polygon) != len(truth) or any(np.any(p.min(axis=0) < 0) or np.any(p.max(axis=0) > gt_size + 1e-6)
                                                  for p in polygon):
                raise ValueError(f"Invalid manual glyphs: {name}")
            manual = classify(manual_crops(gt.gray, row, polygon), pipe, visualize=True)
            manual_text = "".join(v["prediction"] for v in manual if v)
            resolution_control, polarity_control = compare_manual_controls(crop, gt, row, annotation_size, polygon, manual, pipe)
            if resolution_control:
                controls["downsample_to_18px_height"].update({**resolution_control, "plates": 1})
            if polarity_control:
                controls["automatic_polarity_on_manual_boxes"].update({**polarity_control, "plates": 1})
            gt_auto = classify(gt.char_images_32, pipe)
            gt_text = "".join(v["prediction"] for v in gt_auto)
            gt_match = alignment(rectangles(polygon), gt.char_bboxes, truth, gt_text, gt.gray.shape)
            match = max(full.plates, key=lambda p: compute_iou_xyxy(p.bbox_xyxy, metadata["bbox_xyxy"]), default=None)
            iou = compute_iou_xyxy(match.bbox_xyxy, metadata["bbox_xyxy"]) if match else 0.
            if iou < config["evaluation"]["iou_match_threshold"]:
                match = None
            detected_manual_text, detected_text = "", ""
            detected_match, detected_meta = None, None
            txt = [f'<article><h2>{name} · {escape(truth)}</h2>',
                   f'<p>Crop annoté {crop.shape[1]}×{crop.shape[0]} px · '
                   f'IoU YOLO {iou:.3f} · référence manuelle lue <b>{escape(manual_text)}</b>.</p><div class="panels">']
            overlay = _boxes(gt.normalized_bgr, rectangles(polygon), list(truth), (215, 95, 20))
            txt += ['<section><h3>Glyphes manuels et HOG</h3>', _png_tag(overlay, "Boîtes annotées manuellement"),
                    '<div class="glyphs">']
            for i, (character, glyph, bbox) in enumerate(zip(truth, manual, rectangles(polygon), strict=True), 1):
                archive.writestr(f"{name}/{i:02d}_{character}.png", _png(glyph["image"]))
                archive.writestr(f"{name}/hog/{i:02d}_{character}.png", _png(glyph["hog"]))
                _, normalized_ink = cv2.threshold(glyph["image"], 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
                descriptors.append({**_compact(glyph), "label": character, "plate": name,
                                    "normalized_ink_box": list(cv2.boundingRect(normalized_ink)),
                                    "native_width": bbox[2] * raw_size[0] / gt_size[0],
                                    "native_height": bbox[3] * raw_size[1] / gt_size[1],
                                    "native_aspect": (bbox[2] * raw_size[0] / gt_size[0]) /
                                                     (bbox[3] * raw_size[1] / gt_size[1])})
                bad = 'class="bad"' if character != glyph["prediction"] else ""
                txt.append(f'<figure>{_png_tag(glyph["image"], f"Caractère {character}")}'
                           f'{_png_tag(glyph["hog"], "HOG")}<figcaption {bad}>{i} · {character} → '
                           f'<b>{glyph["prediction"]}</b> · {glyph["vote"]:.0%}</figcaption></figure>')
            txt.append(f'</div></section><section><h3>OpenCV sur annotation · {escape(gt_text) or "∅"}</h3>'
                       + _grid_auto(gt, gt_text, gt_match, truth) + '</section>')
            if match is not None:
                detected_text = match.plate_text
                detected_meta = {"crop_size": match.crop_size, "confidence": match.detection_confidence,
                                 "status": match.status}
                if match.crop_bgr is not None:
                    norm = _normalize_plate_size(match.crop_bgr, normalized_h)
                    dgray = cv2.cvtColor(norm, cv2.COLOR_BGR2GRAY)
                    transferred = local_polygons(row, annotation_size,
                                                 np.array(metadata["bbox_xyxy"][:2]) - np.array(match.bbox_xyxy[:2]),
                                                 np.asarray(match.crop_size), np.asarray(dgray.shape[::-1]), raw_size)
                    transfer_votes = classify(manual_crops(dgray, row, transferred), pipe)
                    detected_manual_text = "".join(v["prediction"] for v in transfer_votes if v)
                    seg = match.segmentation_result
                    if seg is not None:
                        detected_match = alignment(rectangles(transferred), seg.char_bboxes, truth, detected_text, seg.gray.shape)
                        detected_meta.update({"threshold": seg.method, "polarity": seg.polarity,
                                              "filtered": len(seg.discarded_bboxes)})
                        txt.append(f'<section><h3>OpenCV sur YOLO · {escape(detected_text) or "∅"}</h3>'
                                   + _grid_auto(seg, detected_text, detected_match, truth) + '</section>')
                    else:
                        detected_match = alignment(rectangles(transferred), [], truth, "", dgray.shape)
                txt.append(f'<p>Lecture des boîtes manuelles transférées sur YOLO · {escape(detected_manual_text) or "∅"}</p>')
            else:
                txt.append("<p>Aucune détection appariée.</p>")
            html.extend(txt + ["</div></article>"])
            cases.append({
                "plate": name, "truth": truth, "gt_size": raw_size.tolist(), "normalized_size": gt_size.tolist(),
                "manual_polarity": row.get("polarity", "dark_on_light"),
                "gt_polarity": gt.polarity, "gt_threshold": gt.method, "gt_filtered": len(gt.discarded_bboxes),
                "iou": iou, "detected": detected_meta, "manual_gt": manual_text,
                "automatic_gt": gt_text, "manual_yolo": detected_manual_text, "automatic_yolo": detected_text,
                "gt_alignment": gt_match, "yolo_alignment": detected_match,
            })
    if "Cars2_gt_0" not in val_meta:
        raise ValueError("Cars2 is not in the validation split.")
    example = pipe.predict(cv2.imread(str(raw / "Cars2.png")))
    example_segments = []
    html.append("<article><h2>Cars2 · examen qualitatif hors des 20 plaques</h2>")
    html.append("<p>Les lettres visibles entourent un emblème. La transcription exacte n’est pas utilisée pour le score.</p>")
    for plate in example.plates:
        seg = plate.segmentation_result
        example_segments.append({"text": plate.plate_text, "confidence": plate.detection_confidence,
                                 "size": plate.crop_size, "polarity": seg.polarity if seg else None,
                                 "threshold": seg.method if seg else None})
        if seg:
            html.append(f'<h3>{escape(plate.plate_text or "∅")} · YOLO {plate.detection_confidence:.1%}</h3>')
            html.append(_grid_auto(seg, plate.plate_text, None, ""))
    html.append("</article></html>")
    (reports / "manual_recognition_audit.html").write_text("\n".join(html), encoding="utf-8")
    matched_cases = [row for row in cases if row["detected"] is not None]
    fields = ("manual_gt", "automatic_gt", "manual_yolo", "automatic_yolo")
    paired = {
        "all": {field: summary([row[field] for row in cases], [row["truth"] for row in cases]) for field in fields},
        "matched": {field: summary([row[field] for row in matched_cases],
                                   [row["truth"] for row in matched_cases]) for field in fields},
    }
    alignment_counts = {}
    for label, key in (("gt", "gt_alignment"), ("yolo", "yolo_alignment")):
        counter = Counter()
        extras = inversions = 0
        for row in cases:
            aligned = row[key]
            if aligned is None:
                counter["no_detection"] += len(row["truth"])
            else:
                counter.update(aligned["reference_status"])
                extras += aligned["extras"]
                inversions += aligned["reading_order_inversions"]
        alignment_counts[label] = {**counter, "extras": extras, "reading_order_inversions": inversions}
    result = {
        "model_sha256": active_hash, "classes_trained": sorted(trained), "hog_parameters": pipe.hog_params,
        "matches": len(matched_cases), "paired": paired, "alignment": alignment_counts,
        "manual_controls": controls,
        "cases": cases, "manual_glyphs": descriptors, "cars2": example_segments,
    }
    (reports / "manual_recognition_audit.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"matches": len(matched_cases), "paired": paired, "alignment": alignment_counts}))


if __name__ == "__main__":
    run()
