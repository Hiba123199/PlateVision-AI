"""Image annotations and portable results for the Streamlit interface."""

from __future__ import annotations

import json
from dataclasses import asdict
from io import BytesIO
from pathlib import PureWindowsPath
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import numpy as np

from app.analysis import AppPlate, AppResult
from src.recognition.pipeline import PipelineResult, PlatePipelineOutput
from src.segmentation.char_segmenter import PlateSegmentationResult


PLATE_STATUS = {
    "recognized": "Prédiction disponible",
    "plate_too_small": "Plaque trop petite pour la segmentation",
    "segmentation_empty": "Aucun caractère isolé",
    "crop_failed": "Extraction de la plaque impossible",
}


def decode_image(content: bytes) -> np.ndarray | None:
    if not content:
        return None
    try:
        return cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR)
    except cv2.error:
        return None


def _draw_label(image: np.ndarray, x: int, y: int, label: str, color: tuple[int, int, int]) -> None:
    scale = max(0.42, min(0.8, image.shape[1] / 800))
    (width, height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    left = max(0, min(x, image.shape[1] - width - 9))
    top = max(0, y - height - baseline - 7)
    cv2.rectangle(image, (left, top), (left + width + 8, top + height + baseline + 6), color, -1)
    cv2.putText(image, label, (left + 4, top + height + 3), cv2.FONT_HERSHEY_SIMPLEX,
                scale, (20, 29, 24), 1, cv2.LINE_AA)


def annotate_detections(image: np.ndarray, plates: list[PlatePipelineOutput]) -> np.ndarray:
    """Use an amber box for results that still need checking."""
    annotated = image.copy()
    for plate in plates:
        x1, y1, x2, y2 = (round(value) for value in plate.bbox_xyxy)
        accepted = plate.status == "lecture_proposee" if isinstance(plate, AppPlate) else bool(plate.plate_text)
        color = (193, 232, 101) if accepted else (100, 207, 255)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, max(2, image.shape[1] // 400))
        _draw_label(annotated, x1, y1, f"P{plate.plate_index + 1:02d}  YOLO {plate.detection_confidence:.1%}", color)
    return annotated


def annotate_contours(segmentation: PlateSegmentationResult) -> np.ndarray:
    image = segmentation.normalized_bgr.copy()
    for index, (x, y, w, h) in enumerate(segmentation.char_bboxes, start=1):
        color = (193, 232, 101)
        cv2.rectangle(image, (x, y), (x + w - 1, y + h - 1), color, 1)
        _draw_label(image, x, y, str(index), color)
    return image


def png_bytes(image: np.ndarray) -> bytes:
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("Encodage PNG impossible.")
    return encoded.tobytes()


def _plate_payload(plate: PlatePipelineOutput) -> dict:
    common = {
        "id": plate.plate_index + 1,
        "bbox_xyxy_px": plate.bbox_xyxy,
        "detection_confidence": plate.detection_confidence,
        "status": plate.status,
        "crop_size_px": plate.crop_size,
    }
    if isinstance(plate, AppPlate):
        paddle = plate.ocr_results["paddleocr"]
        return {
            **common,
            "engine": "paddleocr",
            "prediction": paddle.decision.prediction or None,
            "accepted_text": paddle.decision.published,
            "ocr_confidence": paddle.decision.score,
            "review_reasons": paddle.decision.reasons,
            "timing_ms": {"extraction": plate.extraction_ms, "preprocessing": plate.preprocess_ms,
                          "recognition": plate.recognition_ms},
            "ocr_engines": {name: asdict(reading) for name, reading in plate.ocr_results.items()},
            **({"experimental_knn": _plate_payload(plate.experimental_knn)}
               if plate.experimental_knn is not None else {}),
        }
    return {
        **common,
        "knn_prediction": plate.plate_text or None,
        "timing_ms": {"extraction": plate.extraction_ms, "segmentation": plate.segmentation_ms,
                      "recognition": plate.recognition_ms},
        "segmentation_coords": "normalized_plate",
        "characters": [
            {"prediction": char.char, "knn_score": char.confidence, "bbox_xywh_px": char.bbox_xywh}
            for char in plate.characters
        ],
    }


def result_json(source_name: str, result: PipelineResult) -> bytes:
    payload = {
        "image": PureWindowsPath(source_name).name,
        "image_size_px": result.image_size,
        "status": result.status,
        "timing_ms": result.timing_ms,
        "prediction_notice": "Les chaînes K-NN sont des prédictions. Le score YOLO indique la confiance de détection.",
        "plates": [_plate_payload(plate) for plate in result.plates],
    }
    if isinstance(result, AppResult):
        if result.mode == "paddleocr":
            payload["timing_ms"] = {key: value for key, value in result.timing_ms.items()
                                    if key not in {"knn_ms", "easyocr_ms", "segmentation_ms"}}
        payload.update(mode=result.mode, engine_errors=result.engine_errors,
                       prediction_notice="accepted_text est renseigné uniquement quand les critères OCR sont satisfaits.")
    return (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def result_zip(metadata: bytes, annotated: bytes, result: PipelineResult) -> bytes:
    target = BytesIO()
    with ZipFile(target, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("resultats.json", metadata)
        archive.writestr("vehicule-annote.png", annotated)
        for plate in result.plates:
            prefix = f"plaque-{plate.plate_index + 1:02d}"
            if plate.crop_bgr is not None:
                archive.writestr(f"{prefix}/extraction.png", png_bytes(plate.crop_bgr))
            if isinstance(plate, AppPlate):
                for name, view in plate.prepared_views.items():
                    if view is not None:
                        archive.writestr(f"{prefix}/vue-{name}.png", png_bytes(view.image))
                        if len(view.lines) > 1:
                            for index, line in enumerate(view.lines, 1):
                                archive.writestr(f"{prefix}/vue-{name}-ligne-{index:02d}.png", png_bytes(line))
                if plate.experimental_knn is not None:
                    _write_segmentation(archive, f"{prefix}/knn", plate.experimental_knn.segmentation_result)
            else:
                _write_segmentation(archive, prefix, plate.segmentation_result)
    return target.getvalue()


def _write_segmentation(archive, prefix, seg):
    if seg is None:
        return
    archive.writestr(f"{prefix}/contours.png", png_bytes(annotate_contours(seg)))
    archive.writestr(f"{prefix}/gris.png", png_bytes(seg.gray))
    archive.writestr(f"{prefix}/debruite.png", png_bytes(seg.denoised))
    archive.writestr(f"{prefix}/binaire.png", png_bytes(seg.binary))
    archive.writestr(f"{prefix}/masque.png", png_bytes(seg.morphed))
    for index, glyph in enumerate(seg.char_images_32, start=1):
        archive.writestr(f"{prefix}/caracteres/{index:02d}.png", png_bytes(glyph))
