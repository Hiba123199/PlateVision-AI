"""Evaluation, learning curves, confusion matrix, and CPU inference benchmarking for YOLOv8-nano."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ultralytics import YOLO

from src.detection.detector import PlateDetector, configure_cpu_runtime
from src.detection.train_yolo import _read_results_csv
from src.utils import load_config, resolve_path


def compute_iou_xyxy(box_a: list[float], box_b: list[float]) -> float:
    """Compute Intersection-over-Union between two [xmin, ymin, xmax, ymax] boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area
    return inter_area / union if union > 0.0 else 0.0


def _safe_f1(precision: float, recall: float) -> float:
    """Compute harmonic mean F1-score safely."""
    denom = precision + recall
    return (2.0 * precision * recall / denom) if denom > 0.0 else 0.0


def plot_learning_curves(results_csv: Path, output_path: Path) -> Path:
    """Plot YOLOv8n training/validation losses and validation detection metrics."""
    rows = _read_results_csv(results_csv)
    if not rows:
        raise FileNotFoundError(f"No training history rows found in {results_csv}")

    epochs = [int(r.get("epoch", i + 1)) for i, r in enumerate(rows)]
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig.suptitle("YOLOv8-nano Training Curves (320x320, CPU Intel Core i5)", fontsize=14, fontweight="bold")

    loss_specs = [
        (axes[0, 0], "train/box_loss", "val/box_loss", "Box Loss"),
        (axes[0, 1], "train/cls_loss", "val/cls_loss", "Classification Loss"),
        (axes[0, 2], "train/dfl_loss", "val/dfl_loss", "DFL Loss"),
    ]
    for ax, tr_key, val_key, title in loss_specs:
        if tr_key in rows[0]:
            ax.plot(epochs, [r[tr_key] for r in rows], label="Train", color="#2563eb", linewidth=2)
        if val_key in rows[0]:
            ax.plot(epochs, [r[val_key] for r in rows], label="Val", color="#ea580c", linewidth=2)
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.25)
        ax.legend()

    ax_pr = axes[1, 0]
    p_vals = [r.get("metrics/precision(B)", 0.0) for r in rows]
    r_vals = [r.get("metrics/recall(B)", 0.0) for r in rows]
    f1_vals = [_safe_f1(p, rc) for p, rc in zip(p_vals, r_vals)]
    ax_pr.plot(epochs, p_vals, label="Precision", color="#16a34a", linewidth=2)
    ax_pr.plot(epochs, r_vals, label="Recall", color="#7c3aed", linewidth=2)
    ax_pr.plot(epochs, f1_vals, label="F1-score", color="#0891b2", linewidth=2, linestyle="--")
    ax_pr.set_title("Validation Precision / Recall / F1")
    ax_pr.set_xlabel("Epoch")
    ax_pr.set_ylim(0.0, 1.05)
    ax_pr.grid(alpha=0.25)
    ax_pr.legend()

    ax_map50 = axes[1, 1]
    ax_map50.plot(epochs, [r.get("metrics/mAP50(B)", 0.0) for r in rows], label="mAP@50", color="#dc2626", linewidth=2)
    ax_map50.set_title("Validation mAP@50")
    ax_map50.set_xlabel("Epoch")
    ax_map50.set_ylim(0.0, 1.05)
    ax_map50.grid(alpha=0.25)
    ax_map50.legend()

    ax_map95 = axes[1, 2]
    ax_map95.plot(epochs, [r.get("metrics/mAP50-95(B)", 0.0) for r in rows], label="mAP@50:95", color="#0d9488", linewidth=2)
    ax_map95.set_title("Validation mAP@50:95")
    ax_map95.set_xlabel("Epoch")
    ax_map95.set_ylim(0.0, 1.05)
    ax_map95.grid(alpha=0.25)
    ax_map95.legend()

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def _evaluate_split_predictions_and_latency(
    detector: PlateDetector,
    config: dict[str, Any],
    split: str = "test",
    iou_match_thresh: float = 0.50,
) -> dict[str, Any]:
    """Run PlateDetector over raw images of a split to measure CPU latency and exact TP/FP/FN."""
    raw_images_dir = resolve_path(config["paths"]["raw_images_dir"])
    manifest_path = resolve_path(config["paths"]["processed_dir"]) / "split_manifest.json"
    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    # Read raw ground-truth boxes from XML via dataset_explorer
    from src.preprocessing.dataset_explorer import parse_voc_xml

    raw_ann_dir = resolve_path(config["paths"]["raw_annotations_dir"])
    items = manifest["splits"][split]["items"]

    # Warmup passes for stable CPU timing
    for item in items[: min(5, len(items))]:
        img_bgr = cv2.imread(str(raw_images_dir / f"{item['stem']}.png"), cv2.IMREAD_COLOR)
        if img_bgr is not None:
            detector.detect(img_bgr)

    latencies_ms: list[float] = []
    tp = 0
    fp = 0
    fn = 0
    total_gt = 0
    total_pred = 0

    for item in items:
        stem = item["stem"]
        img_bgr = cv2.imread(str(raw_images_dir / f"{stem}.png"), cv2.IMREAD_COLOR)
        parsed = parse_voc_xml(raw_ann_dir / f"{stem}.xml")
        gt_boxes = [
            [o["xmin"], o["ymin"], o["xmax"], o["ymax"]]
            for o in parsed["objects"]
            if o["xmax"] > o["xmin"] and o["ymax"] > o["ymin"]
        ]
        total_gt += len(gt_boxes)

        dets, inf_ms = detector.detect(img_bgr)
        latencies_ms.append(inf_ms)
        total_pred += len(dets)

        matched_gt: set[int] = set()
        for det in dets:
            best_iou = 0.0
            best_idx = -1
            for gt_idx, gt_box in enumerate(gt_boxes):
                if gt_idx in matched_gt:
                    continue
                iou = compute_iou_xyxy(det["bbox_xyxy"], gt_box)
                if iou > best_iou:
                    best_iou = iou
                    best_idx = gt_idx
            if best_iou >= iou_match_thresh and best_idx >= 0:
                tp += 1
                matched_gt.add(best_idx)
            else:
                fp += 1
        fn += len(gt_boxes) - len(matched_gt)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = _safe_f1(precision, recall)

    lat_arr = np.asarray(latencies_ms, dtype=np.float64)
    mean_ms = float(np.mean(lat_arr)) if lat_arr.size else 0.0

    return {
        "split": split,
        "num_images": len(items),
        "conf_threshold": detector.default_conf,
        "iou_match_threshold": iou_match_thresh,
        "total_ground_truth_plates": total_gt,
        "total_predicted_plates": total_pred,
        "confusion_counts": {"TP": tp, "FP": fp, "FN": fn},
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "inference_latency_ms": {
            "mean": round(mean_ms, 2),
            "median": round(float(np.median(lat_arr)), 2) if lat_arr.size else 0.0,
            "p95": round(float(np.percentile(lat_arr, 95)), 2) if lat_arr.size else 0.0,
            "min": round(float(np.min(lat_arr)), 2) if lat_arr.size else 0.0,
            "max": round(float(np.max(lat_arr)), 2) if lat_arr.size else 0.0,
        },
        "fps_cpu": round(1000.0 / mean_ms, 2) if mean_ms > 0.0 else 0.0,
    }


def plot_confusion_matrix(confusion_counts: dict[str, int], output_path: Path, title_suffix: str = "Test Split") -> Path:
    """Plot a clean 2x2 object-detection confusion matrix [Licence, Background]."""
    tp = confusion_counts["TP"]
    fp = confusion_counts["FP"]
    fn = confusion_counts["FN"]
    # Matrix layout matching Ultralytics convention: rows=Predicted, cols=True
    matrix = np.array([[tp, fp], [fn, 0]], dtype=np.int64)
    labels = ["licence", "background"]

    fig, ax = plt.subplots(figsize=(7.2, 5.8))
    im = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_yticklabels(labels, fontsize=11)
    ax.set_xlabel("True Class", fontsize=12, fontweight="bold")
    ax.set_ylabel("Predicted Class", fontsize=12, fontweight="bold")
    ax.set_title(f"YOLOv8-nano Confusion Matrix\n({title_suffix})", fontsize=12, fontweight="bold", pad=12)

    cell_tags = [["TP", "FP"], ["FN", "TN (N/A)"]]
    max_val = max(1, int(matrix.max()))
    for i in range(2):
        for j in range(2):
            val = matrix[i, j]
            text_color = "white" if val > max_val * 0.55 else "black"
            txt = f"{cell_tags[i][j]}\n{val}" if not (i == 1 and j == 1) else "N/A"
            ax.text(j, i, txt, ha="center", va="center", color=text_color, fontsize=12, fontweight="bold")

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def evaluate_yolov8(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run Ultralytics val/test evaluation, latency benchmark, curves, and confusion matrix."""
    if config is None:
        config = load_config()

    yolo_cfg = config["yolo"]
    configure_cpu_runtime(int(yolo_cfg.get("cpu_threads", 4)))

    best_pt = resolve_path(yolo_cfg["best_model_path"])
    if not best_pt.exists():
        raise FileNotFoundError(f"Best model weights not found at {best_pt}")

    data_yaml = resolve_path(yolo_cfg["data_yaml"])
    runs_dir = resolve_path(yolo_cfg.get("runs_dir", "results/yolo_runs"))
    figures_dir = resolve_path(config["paths"]["figures_dir"])
    reports_dir = resolve_path(config["paths"]["reports_dir"])
    figures_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(best_pt))
    ultralytics_metrics: dict[str, dict[str, float]] = {}

    for split_name in ("val", "test"):
        val_res = model.val(
            data=str(data_yaml),
            split=split_name,
            imgsz=int(yolo_cfg["imgsz"]),
            batch=int(yolo_cfg["batch"]),
            device=str(yolo_cfg.get("device", "cpu")),
            workers=int(yolo_cfg.get("workers", 0)),
            plots=True,
            project=str(runs_dir),
            name=f"eval_{split_name}",
            exist_ok=True,
            verbose=False,
        )
        res_dict = getattr(val_res, "results_dict", {}) or {}
        p = float(res_dict.get("metrics/precision(B)", 0.0))
        r = float(res_dict.get("metrics/recall(B)", 0.0))
        map50 = float(res_dict.get("metrics/mAP50(B)", 0.0))
        map50_95 = float(res_dict.get("metrics/mAP50-95(B)", 0.0))
        speed_dict = getattr(val_res, "speed", {}) or {}
        ultralytics_metrics[split_name] = {
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1_score": round(_safe_f1(p, r), 4),
            "mAP50": round(map50, 4),
            "mAP50_95": round(map50_95, 4),
            "ultralytics_speed_ms_per_img": {k: round(float(v), 2) for k, v in speed_dict.items()},
        }

    # Copy Ultralytics test confusion matrix too if generated
    ultra_cm = runs_dir / "eval_test" / "confusion_matrix.png"
    if ultra_cm.exists():
        shutil.copy2(ultra_cm, figures_dir / "yolov8_ultralytics_confusion_matrix.png")

    # Plot custom learning curves from training results.csv
    train_csv = runs_dir / "yolov8n_plate_320" / "results.csv"
    learning_curves_path = plot_learning_curves(train_csv, figures_dir / "yolov8_learning_curves.png")

    # End-to-end PlateDetector evaluation & CPU latency benchmark on original test images
    detector = PlateDetector(config=config)
    e2e_test_eval = _evaluate_split_predictions_and_latency(detector, config, split="test", iou_match_thresh=0.50)
    cm_path = plot_confusion_matrix(
        e2e_test_eval["confusion_counts"],
        figures_dir / "yolov8_confusion_matrix.png",
        title_suffix=f"Test Set, conf>={detector.default_conf:.2f}, IoU>=0.50",
    )

    summary = {
        "weights_path": str(yolo_cfg["best_model_path"]),
        "imgsz": int(yolo_cfg["imgsz"]),
        "device": str(yolo_cfg.get("device", "cpu")),
        "ultralytics_eval": ultralytics_metrics,
        "end_to_end_test_eval": e2e_test_eval,
        "figures": {
            "learning_curves": str(learning_curves_path.relative_to(resolve_path("."))),
            "confusion_matrix": str(cm_path.relative_to(resolve_path("."))),
        },
    }

    report_path = reports_dir / "detection_evaluation.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return summary


if __name__ == "__main__":
    print(json.dumps(evaluate_yolov8(), indent=2))
