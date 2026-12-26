"""Local inference orchestration for the three Streamlit analysis modes."""

from dataclasses import dataclass, field
from time import perf_counter

import cv2

from src.detection.detector import PlateDetector
from src.detection.plate_extractor import crop_plate_from_original
from src.recognition.pipeline import PipelineResult, PlatePipelineOutput, PlateRecognitionPipeline
from src.recognition.plate_ocr import OCRDecision, PreparedPlate, SequenceReading, decision, make_engine, prepare, read_prepared
from src.utils import load_config


MODE_LABELS = {"paddleocr": "PaddleOCR", "comparison": "Comparaison", "knn": "HOG + K-NN"}
ENGINE_LABELS = {"paddleocr": "PaddleOCR", "easyocr": "EasyOCR", "knn": "HOG + K-NN"}
VIEW_LABELS = {"native": "Vue agrandie", "opencv": "Vue OpenCV"}
OCR_THRESHOLDS = {"paddleocr": 0.90, "easyocr": 1.01}
UNCERTAINTY = {
    "lecture_vide": "lecture vide",
    "longueur_atypique": "longueur atypique",
    "score_ocr_faible": "score OCR sous le seuil",
    "vues_en_desaccord": "désaccord entre les vues",
    "detection_fragile": "détection peu confiante",
}


@dataclass
class EngineReading:
    views: dict[str, SequenceReading]
    decision: OCRDecision

    @property
    def inference_ms(self):
        return sum(view.cpu_ms for view in self.views.values())


@dataclass
class AppPlate(PlatePipelineOutput):
    prepared_views: dict[str, PreparedPlate | None] = field(default_factory=dict)
    ocr_results: dict[str, EngineReading] = field(default_factory=dict)
    experimental_knn: PlatePipelineOutput | None = None
    preprocess_ms: float = 0.0


@dataclass
class AppResult(PipelineResult):
    mode: str = "paddleocr"
    engine_errors: dict[str, str] = field(default_factory=dict)


class AppRecognition:
    """Load each recognizer on first use and share each YOLO result across engines."""

    def __init__(self, config=None):
        self.config = config if config is not None else load_config()
        self.detector = PlateDetector(config=self.config)
        self.legacy = None
        self.engines = {}

    def _legacy(self):
        if self.legacy is None:
            self.legacy = PlateRecognitionPipeline(config=self.config, detector=self.detector)
        return self.legacy

    def _engine(self, name):
        if name not in self.engines:
            self.engines[name] = make_engine(name)
        return self.engines[name]

    @property
    def hog_params(self):
        return self.legacy.hog_params if self.legacy is not None else None

    def predict(self, image, mode="paddleocr"):
        if mode not in MODE_LABELS:
            raise ValueError("Mode de reconnaissance inconnu.")
        if mode == "knn":
            return self._legacy().predict(image)

        engines = {"paddleocr": self._engine("paddleocr")}
        errors = {}
        legacy = None
        if mode == "comparison":
            try:
                engines["easyocr"] = self._engine("easyocr")
            except (OSError, RuntimeError, ValueError, ImportError) as error:
                errors["easyocr"] = str(error)
            try:
                legacy = self._legacy()
            except (OSError, RuntimeError, ValueError, ImportError) as error:
                errors["knn"] = str(error)

        started = perf_counter()
        detections, detection_ms = self.detector.detect(image)
        legacy_plates = []
        if legacy is not None:
            try:
                legacy_plates = legacy.predict(image, precomputed_detections=detections).plates
            except (OSError, RuntimeError, ValueError, cv2.error) as error:
                errors["knn"] = str(error)
        plates = [
            self._read_plate(image, index, detected, engines, errors, legacy_plates[index] if legacy_plates else None)
            for index, detected in enumerate(detections)
        ]
        totals = {
            "detection_ms": detection_ms,
            "extraction_ms": sum(plate.extraction_ms for plate in plates),
            "preprocess_ms": sum(plate.preprocess_ms for plate in plates),
            "segmentation_ms": sum(plate.experimental_knn.segmentation_ms
                                   for plate in plates if plate.experimental_knn is not None),
            "recognition_ms": sum(plate.recognition_ms for plate in plates),
            "easyocr_ms": sum(plate.ocr_results["easyocr"].inference_ms for plate in plates
                              if "easyocr" in plate.ocr_results),
            "knn_ms": sum(plate.experimental_knn.recognition_ms
                          for plate in plates if plate.experimental_knn is not None),
            "total_ms": (perf_counter() - started) * 1000,
        }
        status = "no_plate_detected" if not plates else (
            "success" if all(p.status == "lecture_proposee" for p in plates) else "readings_to_review"
        )
        return AppResult(status, list(image.shape[:2][::-1]), plates, image, totals, mode, errors)

    def _read_plate(self, image, index, detected, engines, errors, legacy):
        started = perf_counter()
        if legacy is None:
            options = self.config["plate_extraction"]
            crop, box = crop_plate_from_original(
                image, detected["bbox_xyxy"], padding_px=int(options.get("padding_px", 0)),
                min_crop_size=int(options.get("min_crop_size", 4)),
            )
            extract_ms = (perf_counter() - started) * 1000
        else:
            crop, box, extract_ms = legacy.crop_bgr, legacy.bbox_xyxy, legacy.extraction_ms
        started = perf_counter()
        prepared = {view: prepare(crop, view) for view in VIEW_LABELS}
        preprocess_ms = (perf_counter() - started) * 1000
        confidence = detected["confidence"]
        readings = {}
        for name, engine in engines.items():
            try:
                views = {view: read_prepared(engine, prepared[view]) for view in VIEW_LABELS}
            except Exception as error:
                if name == "paddleocr":
                    raise
                errors[name] = str(error)
                continue
            gate = decision(views["native"], views["opencv"], OCR_THRESHOLDS[name], confidence)
            readings[name] = EngineReading(views, gate)
        paddle = readings["paddleocr"]
        return AppPlate(
            plate_index=index, bbox_xyxy=box, detection_confidence=confidence, crop_bgr=crop,
            crop_size=list(crop.shape[:2][::-1]) if crop is not None else [0, 0],
            status=paddle.decision.status, plate_text=paddle.decision.prediction, characters=[],
            segmentation_result=None, extraction_ms=extract_ms, segmentation_ms=0.0,
            recognition_ms=paddle.inference_ms, prepared_views=prepared, ocr_results=readings,
            experimental_knn=legacy, preprocess_ms=preprocess_ms,
        )
