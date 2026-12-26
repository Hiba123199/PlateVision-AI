"""Record the production recognition configuration before final evaluation."""

from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import os
import platform

import joblib

from app.analysis import OCR_THRESHOLDS, VIEW_LABELS
from src.utils import load_config, resolve_path


OUT = "results/final_evaluation"
FREEZE = "freeze.json"
IMPLEMENTATION = (
    "app/analysis.py", "app/app.py", "app/presentation.py", "app/style.css", ".streamlit/config.toml",
    "src/detection/detector.py", "src/detection/plate_extractor.py",
    "src/preprocessing/image_preprocessing.py", "src/recognition/plate_ocr.py",
    "src/recognition/pipeline.py", "src/recognition/glyph_postprocess.py",
    "src/recognition/hog_features.py", "src/segmentation/char_segmenter.py",
    "src/segmentation/plate_artifacts.py", "src/segmentation/layout_segmenter.py",
)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def snapshot():
    config = load_config()
    knn_path = config["knn"]["model_output_path"]
    yolo_path = config["yolo"]["best_model_path"]
    paths = (
        yolo_path, knn_path, "configs/config.yaml", config["yolo"]["data_yaml"],
        "data/processed/split_manifest.json", "models/easyocr/english_g2.pth",
        "models/ocr/en_PP-OCRv5_mobile_rec_onnx/inference.onnx",
        "models/ocr/en_PP-OCRv5_mobile_rec_onnx/inference.yml", *IMPLEMENTATION,
    )
    knn = joblib.load(resolve_path(knn_path))
    return {
        "sha256": {path: digest(resolve_path(path)) for path in paths},
        "versions": {name:version(name) for name in ("ultralytics","torch","onnxruntime","easyocr","opencv-python",
                                                       "scikit-learn","scikit-image","numpy","streamlit")},
        "python": platform.python_version(),
        "device": {"os": platform.platform(), "processor": os.environ.get("PROCESSOR_IDENTIFIER",platform.processor())},
        "yolo": {k:config["yolo"][k] for k in ("model_variant","imgsz","device","cpu_threads","conf_threshold","iou_threshold")},
        "extraction": config["plate_extraction"],
        "ocr": {"paddleocr": "en_PP-OCRv5_mobile_rec_onnx (PaddlePaddle 3fafbc3)",
                "easyocr": "english_g2 (recognition only, greedy)",
                "primary_view": "native", "views": list(VIEW_LABELS),
                "thresholds": OCR_THRESHOLDS, "yolo_gate": .40, "length_range": [3,12],
                "agreement_required": True,"paddle_onnx_threads":2},
        "knn": {"parameters":knn["best_params"], "hog":knn["hog_params"],
                "classes": [knn["classes"][i] for i in knn["pipeline"].named_steps["knn"].classes_],
                "segmentation_override":knn.get("recognition_segmentation",{})},
        "test_protocol": {
            "partition": "Kaggle test, original full-resolution images and existing manual transcriptions",
            "detection": "class licence, descending confidence, unique best IoU match",
            "iou_match": config["evaluation"]["iou_match_threshold"],
            "ap": "Ultralytics standard score sweep on prepared test partition, separate from production threshold",
            "ocr_denominator": "readable plates including unmatched detections as empty strings",
            "acceptance_denominator": "all readable plates for coverage, accepted readable plates for precision",
            "timing": "warmed on validation only, shared detector, per-image CPU contributions by mode, no disk I/O",
            "training_or_tuning": False,
        },
    }


def freeze():
    target = resolve_path(OUT)
    target.mkdir(parents=True,exist_ok=True)
    freeze_path = target/FREEZE
    value = snapshot()
    if freeze_path.exists():
        verify()
        return freeze_path
    with freeze_path.open("x",encoding="utf-8") as handle:
        json.dump({"frozen_utc":datetime.now(timezone.utc).isoformat(), **value}, handle,
                  ensure_ascii=False,indent=2)
    return freeze_path


def verify():
    manifest = json.loads((resolve_path(OUT)/FREEZE).read_text(encoding="utf-8"))
    current = snapshot()
    checks = ("sha256","versions","python","yolo","extraction","ocr","knn","test_protocol")
    for key in checks:
        if current[key]!=manifest[key]:
            raise RuntimeError(f"Frozen evaluation profile differs: {key}")
    return manifest


if __name__=="__main__":
    print(freeze())
