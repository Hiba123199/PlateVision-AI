"""License plate detector wrapping YOLOv8-nano with 320x320 letterbox preprocessing."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from ultralytics import YOLO

from src.preprocessing.image_preprocessing import (
    inverse_transform_bboxes_letterbox,
    preprocess_image,
)
from src.utils import load_config, resolve_path


def configure_cpu_runtime(cpu_threads: int = 4) -> None:
    """Configure PyTorch and OpenMP thread counts for Intel Core i5 CPU execution."""
    threads = max(1, int(cpu_threads))
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)
    torch.set_num_threads(threads)


class PlateDetector:
    """CPU-optimized YOLOv8-nano license plate detector."""

    def __init__(
        self,
        weights_path: str | Path | None = None,
        config: dict[str, Any] | None = None,
    ) -> None:
        self.config = config if config is not None else load_config()
        yolo_cfg = self.config["yolo"]
        configure_cpu_runtime(int(yolo_cfg.get("cpu_threads", 4)))

        rel_weights = weights_path if weights_path is not None else yolo_cfg["best_model_path"]
        self.weights_path = resolve_path(rel_weights)
        if not self.weights_path.exists():
            raise FileNotFoundError(f"Model weights not found: {self.weights_path}")

        self.model = YOLO(str(self.weights_path))
        self.imgsz = int(yolo_cfg["imgsz"])
        self.device = str(yolo_cfg.get("device", "cpu"))
        self.default_conf = float(yolo_cfg.get("conf_threshold", 0.25))
        self.default_iou = float(yolo_cfg.get("iou_threshold", 0.45))
        self.class_names = {int(k): str(v) for k, v in self.config["dataset"]["classes"].items()}

        prep_cfg = self.config["preprocessing"]
        self.target_size = (int(prep_cfg["target_size"][0]), int(prep_cfg["target_size"][1]))
        self.letterbox_color = tuple(int(c) for c in prep_cfg["letterbox_color"])
        morph_cfg = prep_cfg["morphology"]
        self.apply_opening = bool(morph_cfg["apply_opening"])
        self.apply_closing = bool(morph_cfg["apply_closing"])
        self.kernel_size = (int(morph_cfg["kernel_size"][0]), int(morph_cfg["kernel_size"][1]))
        self.kernel_shape = str(morph_cfg["kernel_shape"])
        self.morph_iterations = int(morph_cfg["iterations"])

    def detect(
        self,
        image_bgr: np.ndarray,
        conf_threshold: float | None = None,
        iou_threshold: float | None = None,
    ) -> tuple[list[dict[str, Any]], float]:
        """Run preprocessing + YOLOv8n detection and map boxes back to original image coordinates."""
        if image_bgr is None or image_bgr.size == 0:
            raise ValueError("Input image is empty or None.")

        conf = self.default_conf if conf_threshold is None else float(conf_threshold)
        iou = self.default_iou if iou_threshold is None else float(iou_threshold)

        preprocessed, tf = preprocess_image(
            image_bgr,
            target_size=self.target_size,
            letterbox_color=self.letterbox_color,
            apply_opening=self.apply_opening,
            apply_closing=self.apply_closing,
            kernel_size=self.kernel_size,
            kernel_shape=self.kernel_shape,
            morph_iterations=self.morph_iterations,
        )

        t0 = time.perf_counter()
        results = self.model.predict(
            source=preprocessed,
            imgsz=self.imgsz,
            conf=conf,
            iou=iou,
            device=self.device,
            verbose=False,
        )
        inference_ms = (time.perf_counter() - t0) * 1000.0

        detections: list[dict[str, Any]] = []
        if results and results[0].boxes is not None and len(results[0].boxes) > 0:
            boxes_obj = results[0].boxes
            xyxy_lb = boxes_obj.xyxy.cpu().numpy().tolist()
            confs = boxes_obj.conf.cpu().numpy().tolist()
            cls_ids = boxes_obj.cls.cpu().numpy().astype(int).tolist()

            for lb_box, score, cid in zip(xyxy_lb, confs, cls_ids):
                restored = inverse_transform_bboxes_letterbox([lb_box], tf)
                if not restored:
                    continue
                detections.append(
                    {
                        "bbox_xyxy": [round(float(v), 2) for v in restored[0]],
                        "confidence": round(float(score), 4),
                        "class_id": int(cid),
                        "class_name": self.class_names.get(int(cid), str(cid)),
                    }
                )

        detections.sort(key=lambda d: d["confidence"], reverse=True)
        return detections, inference_ms


def draw_detections(
    image_bgr: np.ndarray,
    detections: list[dict[str, Any]],
    box_color: tuple[int, int, int] = (0, 220, 0),
    text_color: tuple[int, int, int] = (0, 0, 0),
) -> np.ndarray:
    """Draw predicted bounding boxes and confidence scores onto a BGR image copy."""
    vis = image_bgr.copy()
    for det in detections:
        x1, y1, x2, y2 = (int(round(v)) for v in det["bbox_xyxy"])
        label = f"{det['class_name']} {det['confidence']:.2f}"
        cv2.rectangle(vis, (x1, y1), (x2, y2), box_color, 2)

        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        y_top = max(0, y1 - th - baseline - 6)
        cv2.rectangle(vis, (x1, y_top), (x1 + tw + 6, y_top + th + baseline + 4), box_color, -1)
        cv2.putText(
            vis,
            label,
            (x1 + 3, y_top + th + 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            text_color,
            2,
            cv2.LINE_AA,
        )
    return vis


def generate_detection_samples(
    config: dict[str, Any] | None = None,
    split: str = "test",
    num_samples: int = 9,
) -> Path:
    """Run PlateDetector on sample raw images from a split and save visual grid."""
    if config is None:
        config = load_config()

    raw_images_dir = resolve_path(config["paths"]["raw_images_dir"])
    manifest_path = resolve_path(config["paths"]["processed_dir"]) / "split_manifest.json"
    figures_dir = resolve_path(config["paths"]["figures_dir"])
    figures_dir.mkdir(parents=True, exist_ok=True)

    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    items = manifest["splits"][split]["items"]
    seen_dhashes: set[str] = set()
    unique_items = []
    for it in items:
        dh = it.get("dhash")
        if dh and dh in seen_dhashes:
            continue
        if dh:
            seen_dhashes.add(dh)
        unique_items.append(it)

    rng = np.random.default_rng(int(config["project"]["seed"]))
    count = min(num_samples, len(unique_items))
    chosen_idx = sorted(rng.choice(len(unique_items), size=count, replace=False).tolist())
    items = unique_items

    detector = PlateDetector(config=config)
    cols = 3
    rows = int(np.ceil(count / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(15, 4.5 * rows))
    axes_flat = np.atleast_1d(axes).flatten()
    fig.suptitle(f"YOLOv8-nano Detections on {split.upper()} Images (Boxes & Confidence)", fontsize=14, fontweight="bold")

    for ax_idx, ax in enumerate(axes_flat):
        if ax_idx >= count:
            ax.axis("off")
            continue
        item = items[chosen_idx[ax_idx]]
        stem = item["stem"]
        img_path = raw_images_dir / f"{stem}.png"
        img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        detections, inf_ms = detector.detect(img_bgr)
        vis = draw_detections(img_bgr, detections)
        ax.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
        ax.set_title(f"{stem} | {len(detections)} det | {inf_ms:.1f} ms", fontsize=10)
        ax.axis("off")

    out_path = figures_dir / "detection_samples.png"
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
