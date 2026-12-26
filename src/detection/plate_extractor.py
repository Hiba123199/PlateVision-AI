"""Extract detected and ground-truth license plates from full-resolution original images."""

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

from src.detection.detector import PlateDetector
from src.preprocessing.dataset_explorer import parse_voc_xml
from src.utils import load_config, resolve_path


def crop_plate_from_original(
    image_bgr: np.ndarray,
    bbox_xyxy: list[float],
    padding_px: int = 0,
    min_crop_size: int = 4,
) -> tuple[np.ndarray | None, list[int]]:
    """Crop a bounding box safely from a full-resolution original image."""
    h, w = image_bgr.shape[:2]
    x1 = max(0, int(np.floor(bbox_xyxy[0])) - padding_px)
    y1 = max(0, int(np.floor(bbox_xyxy[1])) - padding_px)
    x2 = min(w, int(np.ceil(bbox_xyxy[2])) + padding_px)
    y2 = min(h, int(np.ceil(bbox_xyxy[3])) + padding_px)

    if (x2 - x1) < min_crop_size or (y2 - y1) < min_crop_size:
        return None, [x1, y1, x2, y2]

    crop = image_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return None, [x1, y1, x2, y2]
    return crop.copy(), [x1, y1, x2, y2]


def extract_plates(
    config: dict[str, Any] | None = None,
    extract_predicted: bool = True,
    extract_ground_truth: bool = True,
) -> dict[str, Any]:
    """Extract plates from original raw images preserving train/val/test split separation."""
    if config is None:
        config = load_config()

    raw_images_dir = resolve_path(config["paths"]["raw_images_dir"])
    raw_ann_dir = resolve_path(config["paths"]["raw_annotations_dir"])
    manifest_path = resolve_path(config["paths"]["processed_dir"]) / "split_manifest.json"
    figures_dir = resolve_path(config["paths"]["figures_dir"])
    reports_dir = resolve_path(config["paths"]["reports_dir"])
    figures_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    ext_cfg = config["plate_extraction"]
    padding_px = int(ext_cfg.get("padding_px", 0))
    min_crop_size = int(ext_cfg.get("min_crop_size", 4))

    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    detector = PlateDetector(config=config) if extract_predicted else None

    summary: dict[str, Any] = {"padding_px": padding_px}

    if extract_predicted and detector is not None:
        pred_root = resolve_path(ext_cfg["predicted_dir"])
        if pred_root.exists():
            shutil.rmtree(pred_root)
        pred_meta: dict[str, Any] = {"source": "yolov8n_predicted", "splits": {}}
        total_pred_crops = 0

        for split_name in ("train", "val", "test"):
            out_dir = pred_root / split_name
            out_dir.mkdir(parents=True, exist_ok=True)
            records: list[dict[str, Any]] = []
            images_with_detection = 0

            for item in manifest["splits"][split_name]["items"]:
                stem = item["stem"]
                img_path = raw_images_dir / f"{stem}.png"
                img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
                if img_bgr is None:
                    continue
                dets, _ = detector.detect(img_bgr)
                if dets:
                    images_with_detection += 1

                for idx, det in enumerate(dets):
                    crop, clamped_box = crop_plate_from_original(
                        img_bgr,
                        det["bbox_xyxy"],
                        padding_px=padding_px,
                        min_crop_size=min_crop_size,
                    )
                    if crop is None:
                        continue
                    crop_name = f"{stem}_pred_{idx}.png"
                    crop_path = out_dir / crop_name
                    cv2.imwrite(str(crop_path), crop)
                    ch, cw = crop.shape[:2]
                    records.append(
                        {
                            "stem": stem,
                            "split": split_name,
                            "crop_file": str(crop_path.relative_to(resolve_path("."))).replace("\\", "/"),
                            "orig_image_size": [int(img_bgr.shape[1]), int(img_bgr.shape[0])],
                            "bbox_xyxy": clamped_box,
                            "crop_size": [int(cw), int(ch)],
                            "confidence": det["confidence"],
                        }
                    )
                    total_pred_crops += 1

            pred_meta["splits"][split_name] = {
                "images_count": len(manifest["splits"][split_name]["items"]),
                "images_with_detection": images_with_detection,
                "extracted_plates_count": len(records),
                "plates": records,
            }

        pred_meta["total_extracted_plates"] = total_pred_crops
        with (pred_root / "metadata.json").open("w", encoding="utf-8") as f:
            json.dump(pred_meta, f, indent=2, ensure_ascii=False)
        summary["predicted"] = {
            "output_dir": str(ext_cfg["predicted_dir"]),
            "total_extracted_plates": total_pred_crops,
            "by_split": {s: pred_meta["splits"][s]["extracted_plates_count"] for s in ("train", "val", "test")},
        }

    if extract_ground_truth:
        gt_root = resolve_path(ext_cfg["ground_truth_dir"])
        if gt_root.exists():
            shutil.rmtree(gt_root)
        gt_meta: dict[str, Any] = {"source": "ground_truth_xml", "splits": {}}
        total_gt_crops = 0

        for split_name in ("train", "val", "test"):
            out_dir = gt_root / split_name
            out_dir.mkdir(parents=True, exist_ok=True)
            records = []

            for item in manifest["splits"][split_name]["items"]:
                stem = item["stem"]
                img_path = raw_images_dir / f"{stem}.png"
                ann_path = raw_ann_dir / f"{stem}.xml"
                img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
                if img_bgr is None or not ann_path.exists():
                    continue
                parsed = parse_voc_xml(ann_path)

                for idx, obj in enumerate(parsed["objects"]):
                    box = [obj["xmin"], obj["ymin"], obj["xmax"], obj["ymax"]]
                    crop, clamped_box = crop_plate_from_original(
                        img_bgr,
                        box,
                        padding_px=padding_px,
                        min_crop_size=min_crop_size,
                    )
                    if crop is None:
                        continue
                    crop_name = f"{stem}_gt_{idx}.png"
                    crop_path = out_dir / crop_name
                    cv2.imwrite(str(crop_path), crop)
                    ch, cw = crop.shape[:2]
                    records.append(
                        {
                            "stem": stem,
                            "split": split_name,
                            "crop_file": str(crop_path.relative_to(resolve_path("."))).replace("\\", "/"),
                            "orig_image_size": [int(img_bgr.shape[1]), int(img_bgr.shape[0])],
                            "bbox_xyxy": clamped_box,
                            "crop_size": [int(cw), int(ch)],
                        }
                    )
                    total_gt_crops += 1

            gt_meta["splits"][split_name] = {
                "images_count": len(manifest["splits"][split_name]["items"]),
                "extracted_plates_count": len(records),
                "plates": records,
            }

        gt_meta["total_extracted_plates"] = total_gt_crops
        with (gt_root / "metadata.json").open("w", encoding="utf-8") as f:
            json.dump(gt_meta, f, indent=2, ensure_ascii=False)
        summary["ground_truth"] = {
            "output_dir": str(ext_cfg["ground_truth_dir"]),
            "total_extracted_plates": total_gt_crops,
            "by_split": {s: gt_meta["splits"][s]["extracted_plates_count"] for s in ("train", "val", "test")},
        }

    _plot_extracted_plates_samples(config, figures_dir / "extracted_plates_samples.png")
    with (reports_dir / "plate_extraction_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    return summary


def _plot_extracted_plates_samples(config: dict[str, Any], output_path: Path, num_samples: int = 8) -> None:
    """Plot side-by-side sample extracted plates from test split (GT vs YOLOv8n Predicted)."""
    ext_cfg = config["plate_extraction"]
    gt_meta_path = resolve_path(ext_cfg["ground_truth_dir"]) / "metadata.json"
    pred_meta_path = resolve_path(ext_cfg["predicted_dir"]) / "metadata.json"
    if not gt_meta_path.exists() or not pred_meta_path.exists():
        return

    gt_plates = json.loads(gt_meta_path.read_text(encoding="utf-8"))["splits"]["test"]["plates"]
    pred_plates = json.loads(pred_meta_path.read_text(encoding="utf-8"))["splits"]["test"]["plates"]
    pred_by_stem: dict[str, dict[str, Any]] = {}
    for p in pred_plates:
        pred_by_stem.setdefault(p["stem"], p)

    paired = [(g, pred_by_stem[g["stem"]]) for g in gt_plates if g["stem"] in pred_by_stem]
    if not paired:
        return

    rng = np.random.default_rng(int(config["project"]["seed"]))
    count = min(num_samples, len(paired))
    chosen = sorted(rng.choice(len(paired), size=count, replace=False).tolist())

    fig, axes = plt.subplots(count, 2, figsize=(10, 2.2 * count))
    if count == 1:
        axes = np.expand_dims(axes, axis=0)
    fig.suptitle("Extracted Full-Resolution Plates (Test Split): Ground Truth vs YOLOv8n", fontsize=13, fontweight="bold")

    for row_idx, idx in enumerate(chosen):
        gt_item, pred_item = paired[idx]
        gt_img = cv2.imread(str(resolve_path(gt_item["crop_file"])), cv2.IMREAD_COLOR)
        pred_img = cv2.imread(str(resolve_path(pred_item["crop_file"])), cv2.IMREAD_COLOR)

        axes[row_idx, 0].imshow(cv2.cvtColor(gt_img, cv2.COLOR_BGR2RGB))
        axes[row_idx, 0].set_title(
            f"GT: {gt_item['stem']} ({gt_item['crop_size'][0]}x{gt_item['crop_size'][1]} px)",
            fontsize=9,
        )
        axes[row_idx, 0].axis("off")

        axes[row_idx, 1].imshow(cv2.cvtColor(pred_img, cv2.COLOR_BGR2RGB))
        axes[row_idx, 1].set_title(
            f"Pred (conf={pred_item['confidence']:.2f}): {pred_item['crop_size'][0]}x{pred_item['crop_size'][1]} px",
            fontsize=9,
        )
        axes[row_idx, 1].axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    print(json.dumps(extract_plates(), indent=2))
