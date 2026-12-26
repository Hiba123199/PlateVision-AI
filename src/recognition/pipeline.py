"""End-to-end license plate detection and K-NN recognition pipeline (CPU-optimized)."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import cv2
import joblib
import numpy as np

from src.detection.detector import PlateDetector
from src.detection.plate_extractor import crop_plate_from_original
from src.recognition.glyph_postprocess import recognize_glyphs
from src.segmentation.char_segmenter import PlateSegmentationResult, segment_plate
from src.utils import load_config, resolve_path


@dataclass
class RecognizedCharacter:
    """Single segmented and K-NN-recognized character."""

    char: str
    confidence: float
    bbox_xywh: list[int]
    image_32: np.ndarray


@dataclass
class PlatePipelineOutput:
    """Pipeline output for one detected license plate."""

    plate_index: int
    bbox_xyxy: list[float]
    detection_confidence: float
    crop_bgr: np.ndarray | None
    crop_size: list[int]
    status: str  # recognized | plate_too_small | segmentation_empty | crop_failed
    plate_text: str
    characters: list[RecognizedCharacter]
    segmentation_result: PlateSegmentationResult | None
    extraction_ms: float
    segmentation_ms: float
    recognition_ms: float


@dataclass
class PipelineResult:
    """Full end-to-end vehicle image recognition output."""

    status: str  # success | partial_success | no_plate_detected | segmentation_failed
    image_size: list[int]
    plates: list[PlatePipelineOutput]
    annotated_image_bgr: np.ndarray
    timing_ms: dict[str, float]


def draw_pipeline_annotations(
    image_bgr: np.ndarray,
    plates: list[PlatePipelineOutput],
) -> np.ndarray:
    """Draw bounding boxes, detection scores, and K-NN recognized strings onto an image copy."""
    vis = image_bgr.copy()
    for p in plates:
        x1, y1, x2, y2 = (int(round(v)) for v in p.bbox_xyxy)
        if p.status == "recognized" and p.plate_text:
            color = (0, 210, 0)
            label = f"{p.plate_text} ({p.detection_confidence:.2f})"
        else:
            color = (0, 165, 255)
            label = f"[{p.status}] ({p.detection_confidence:.2f})"

        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 2)
        y_top = max(0, y1 - th - baseline - 6)
        cv2.rectangle(vis, (x1, y_top), (x1 + tw + 8, y_top + th + baseline + 4), color, -1)
        cv2.putText(
            vis,
            label,
            (x1 + 4, y_top + th + 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )
    return vis


class PlateRecognitionPipeline:
    """Complete YOLOv8n -> OpenCV Segmentation -> HOG -> K-NN license plate recognition pipeline."""

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        yolo_weights: str | Path | None = None,
        knn_model_path: str | Path | None = None,
        detector: PlateDetector | None = None,
    ) -> None:
        self.config = config if config is not None else load_config()
        self.detector = detector if detector is not None else PlateDetector(weights_path=yolo_weights, config=self.config)

        knn_rel = knn_model_path if knn_model_path is not None else self.config["knn"]["model_output_path"]
        self.knn_path = resolve_path(knn_rel)
        if not self.knn_path.exists():
            raise FileNotFoundError(f"Trained K-NN joblib model not found: {self.knn_path}")

        bundle = joblib.load(self.knn_path)
        self.knn_pipeline = bundle["pipeline"]
        self.classes: list[str] = list(bundle["classes"])
        self.hog_params: dict[str, Any] = dict(bundle["hog_params"])
        self.glyph_policy = bundle.get("recognition_glyph_policy")
        self.config = {
            **self.config,
            "segmentation": {**self.config["segmentation"], **bundle.get("recognition_segmentation", {})},
        }

        ext_cfg = self.config["plate_extraction"]
        self.padding_px = int(ext_cfg.get("padding_px", 0))
        self.min_crop_size = int(ext_cfg.get("min_crop_size", 4))

        seg_cfg = self.config["segmentation"]
        self.min_plate_width = int(seg_cfg.get("min_plate_width", 28))
        self.min_plate_height = int(seg_cfg.get("min_plate_height", 12))

    def recognize_plate_segments(self, segmentation: PlateSegmentationResult):
        return recognize_glyphs(segmentation, self.knn_pipeline, self.classes, self.hog_params, self.glyph_policy,
                                pad_color=int(self.config["segmentation"].get("char_pad_color", 255)))

    def predict(
        self,
        image_bgr: np.ndarray,
        conf_threshold: float | None = None,
        iou_threshold: float | None = None,
        *,
        precomputed_detections: list[dict[str, Any]] | None = None,
    ) -> PipelineResult:
        """Run full detection, extraction, segmentation, HOG extraction, and K-NN recognition."""
        if image_bgr is None or image_bgr.size == 0:
            raise ValueError("Input image is empty or None.")

        t_pipeline_start = time.perf_counter()
        orig_h, orig_w = image_bgr.shape[:2]

        if precomputed_detections is None:
            detections, detection_ms = self.detector.detect(
                image_bgr, conf_threshold=conf_threshold, iou_threshold=iou_threshold
            )
        else:
            detections, detection_ms = precomputed_detections, 0.0

        if not detections:
            total_ms = (time.perf_counter() - t_pipeline_start) * 1000.0
            return PipelineResult(
                status="no_plate_detected",
                image_size=[int(orig_w), int(orig_h)],
                plates=[],
                annotated_image_bgr=image_bgr.copy(),
                timing_ms={
                    "detection_ms": round(detection_ms, 2),
                    "extraction_ms": 0.0,
                    "segmentation_ms": 0.0,
                    "recognition_ms": 0.0,
                    "total_ms": round(total_ms, 2),
                },
            )

        plates_out: list[PlatePipelineOutput] = []
        total_ext_ms = 0.0
        total_seg_ms = 0.0
        total_rec_ms = 0.0

        for idx, det in enumerate(detections):
            t_ext0 = time.perf_counter()
            crop_bgr, clamped = crop_plate_from_original(
                image_bgr,
                det["bbox_xyxy"],
                padding_px=self.padding_px,
                min_crop_size=self.min_crop_size,
            )
            ext_ms = (time.perf_counter() - t_ext0) * 1000.0
            total_ext_ms += ext_ms

            if crop_bgr is None:
                plates_out.append(
                    PlatePipelineOutput(
                        plate_index=idx,
                        bbox_xyxy=[float(v) for v in det["bbox_xyxy"]],
                        detection_confidence=float(det["confidence"]),
                        crop_bgr=None,
                        crop_size=[0, 0],
                        status="crop_failed",
                        plate_text="",
                        characters=[],
                        segmentation_result=None,
                        extraction_ms=round(ext_ms, 2),
                        segmentation_ms=0.0,
                        recognition_ms=0.0,
                    )
                )
                continue

            ch, cw = crop_bgr.shape[:2]
            if cw < self.min_plate_width or ch < self.min_plate_height:
                plates_out.append(
                    PlatePipelineOutput(
                        plate_index=idx,
                        bbox_xyxy=[float(v) for v in clamped],
                        detection_confidence=float(det["confidence"]),
                        crop_bgr=crop_bgr,
                        crop_size=[int(cw), int(ch)],
                        status="plate_too_small",
                        plate_text="",
                        characters=[],
                        segmentation_result=None,
                        extraction_ms=round(ext_ms, 2),
                        segmentation_ms=0.0,
                        recognition_ms=0.0,
                    )
                )
                continue

            t_seg0 = time.perf_counter()
            seg_res = segment_plate(crop_bgr, config=self.config)
            seg_ms = (time.perf_counter() - t_seg0) * 1000.0
            total_seg_ms += seg_ms
            t_rec0 = time.perf_counter()
            seg_res, predictions, _ = self.recognize_plate_segments(seg_res)
            rec_ms = (time.perf_counter() - t_rec0) * 1000.0 if predictions or self.glyph_policy else 0.0
            total_rec_ms += rec_ms

            if not seg_res.char_images_32:
                plates_out.append(
                    PlatePipelineOutput(
                        plate_index=idx,
                        bbox_xyxy=[float(v) for v in clamped],
                        detection_confidence=float(det["confidence"]),
                        crop_bgr=crop_bgr,
                        crop_size=[int(cw), int(ch)],
                        status="segmentation_empty",
                        plate_text="",
                        characters=[],
                        segmentation_result=seg_res,
                        extraction_ms=round(ext_ms, 2),
                        segmentation_ms=round(seg_ms, 2),
                        recognition_ms=round(rec_ms, 2),
                    )
                )
                continue

            rec_chars: list[RecognizedCharacter] = []
            for vote, bbox, c32 in zip(predictions, seg_res.char_bboxes, seg_res.char_images_32, strict=True):
                rec_chars.append(
                    RecognizedCharacter(
                        char=vote.char,
                        confidence=round(vote.score, 4),
                        bbox_xywh=list(bbox),
                        image_32=c32,
                    )
                )

            plate_text = "".join(c.char for c in rec_chars)
            plates_out.append(
                PlatePipelineOutput(
                    plate_index=idx,
                    bbox_xyxy=[float(v) for v in clamped],
                    detection_confidence=float(det["confidence"]),
                    crop_bgr=crop_bgr,
                    crop_size=[int(cw), int(ch)],
                    status="recognized",
                    plate_text=plate_text,
                    characters=rec_chars,
                    segmentation_result=seg_res,
                    extraction_ms=round(ext_ms, 2),
                    segmentation_ms=round(seg_ms, 2),
                    recognition_ms=round(rec_ms, 2),
                )
            )

        recognized_count = sum(1 for p in plates_out if p.status == "recognized")
        if recognized_count == len(plates_out):
            overall_status = "success"
        elif recognized_count > 0:
            overall_status = "partial_success"
        else:
            overall_status = "segmentation_failed"

        annotated = draw_pipeline_annotations(image_bgr, plates_out)
        total_ms = (time.perf_counter() - t_pipeline_start) * 1000.0

        return PipelineResult(
            status=overall_status,
            image_size=[int(orig_w), int(orig_h)],
            plates=plates_out,
            annotated_image_bgr=annotated,
            timing_ms={
                "detection_ms": round(detection_ms, 2),
                "extraction_ms": round(total_ext_ms, 2),
                "segmentation_ms": round(total_seg_ms, 2),
                "recognition_ms": round(total_rec_ms, 2),
                "total_ms": round(total_ms, 2),
            },
        )
