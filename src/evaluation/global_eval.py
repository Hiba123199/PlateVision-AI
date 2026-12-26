"""Global end-to-end evaluation on the independent test set for PlateVision AI (Phase 7)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.evaluation.detection_eval import compute_iou_xyxy
from src.recognition.pipeline import PlateRecognitionPipeline
from src.segmentation.char_segmenter import segment_plate
from src.utils import load_config, resolve_path


def levenshtein_sdi(pred: str, gt: str) -> tuple[int, int, int, int]:
    """Compute Levenshtein edit distance and (substitutions, deletions, insertions) from gt to pred."""
    n, m = len(gt), len(pred)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    ops = [[(0, 0, 0)] * (m + 1) for _ in range(n + 1)]  # (S, D, I)

    for i in range(1, n + 1):
        dp[i][0] = i
        ops[i][0] = (0, i, 0)
    for j in range(1, m + 1):
        dp[0][j] = j
        ops[0][j] = (0, 0, j)

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if gt[i - 1] == pred[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
                ops[i][j] = ops[i - 1][j - 1]
            else:
                sub_cost = dp[i - 1][j - 1] + 1
                del_cost = dp[i - 1][j] + 1
                ins_cost = dp[i][j - 1] + 1
                best = min(sub_cost, del_cost, ins_cost)
                dp[i][j] = best
                if best == sub_cost:
                    s, d, ins = ops[i - 1][j - 1]
                    ops[i][j] = (s + 1, d, ins)
                elif best == del_cost:
                    s, d, ins = ops[i - 1][j]
                    ops[i][j] = (s, d + 1, ins)
                else:
                    s, d, ins = ops[i][j - 1]
                    ops[i][j] = (s, d, ins + 1)

    s, d, ins = ops[n][m]
    return int(dp[n][m]), int(s), int(d), int(ins)


def compute_cer(predictions: list[str], references: list[str]) -> dict[str, Any]:
    """Compute corpus Character Error Rate (CER) and edit breakdown over (pred, gt) pairs."""
    if not references:
        return {"cer": 0.0, "total_edits": 0, "total_ref_chars": 0, "S": 0, "D": 0, "I": 0}

    total_edits = 0
    total_ref = 0
    tot_s = 0
    tot_d = 0
    tot_i = 0

    for pred, gt in zip(predictions, references):
        dist, s, d, ins = levenshtein_sdi(pred, gt)
        total_edits += dist
        total_ref += len(gt)
        tot_s += s
        tot_d += d
        tot_i += ins

    cer = total_edits / float(total_ref) if total_ref > 0 else 0.0
    return {
        "cer": round(cer, 4),
        "char_accuracy_1_minus_cer": round(max(0.0, 1.0 - cer), 4),
        "total_edits": total_edits,
        "total_ref_chars": total_ref,
        "S": tot_s,
        "D": tot_d,
        "I": tot_i,
    }


def _load_test_references(csv_path: Path) -> dict[str, list[dict[str, Any]]]:
    """Load manually verified test plate ground-truth references grouped by image stem."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Verified test references CSV not found: {csv_path}")

    by_stem: dict[str, list[dict[str, Any]]] = {}
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            row["crop_width"] = int(row["crop_width"])
            row["crop_height"] = int(row["crop_height"])
            row["bbox_xyxy"] = [float(v) for v in json.loads(row["bbox_xyxy"])]
            by_stem.setdefault(row["image_stem"], []).append(row)
    return by_stem


def run_global_evaluation(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run complete un-modified pipeline evaluation across all 65 test images and 73 GT plates."""
    if config is None:
        config = load_config()

    eval_cfg = config["evaluation"]
    out_dir = resolve_path(eval_cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    refs_by_stem = _load_test_references(resolve_path(eval_cfg["test_references_csv"]))
    iou_thresh = float(eval_cfg.get("iou_match_threshold", 0.50))
    small_h_thresh = int(eval_cfg.get("small_plate_max_height_px", 25))

    raw_images_dir = resolve_path(config["paths"]["raw_images_dir"])
    manifest_path = resolve_path(config["paths"]["processed_dir"]) / "split_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    test_items = manifest["splits"]["test"]["items"]

    # Load existing Phase 2 detection summary & Phase 5 K-NN summary without re-training
    reports_dir = resolve_path(config["paths"]["reports_dir"])
    det_eval_json = json.loads((reports_dir / "detection_evaluation.json").read_text(encoding="utf-8"))
    knn_eval_json = json.loads((reports_dir / "phase5_knn_summary.json").read_text(encoding="utf-8"))

    pipeline = PlateRecognitionPipeline(config=config)

    # Warmup on CPU
    if test_items:
        warm_img = cv2.imread(str(raw_images_dir / f"{test_items[0]['stem']}.png"), cv2.IMREAD_COLOR)
        if warm_img is not None:
            pipeline.predict(warm_img)

    per_image_rows: list[dict[str, Any]] = []
    per_plate_rows: list[dict[str, Any]] = []
    false_positives: list[dict[str, Any]] = []

    lat_det, lat_ext, lat_seg, lat_rec, lat_tot = [], [], [], [], []
    tp_total = 0
    fp_total = 0
    fn_total = 0

    # GT-crop isolated segmentation + recognition tracking
    gt_seg_success = 0
    gt_seg_failed = 0
    gt_seg_too_small = 0
    gt_seg_stages: dict[str, int] = {}
    gt_readable_preds: list[str] = []
    gt_readable_refs: list[str] = []
    gt_readable_char_count_exact = 0
    gt_readable_char_count_under = 0
    gt_readable_char_count_over = 0
    gt_total_chars_expected = 0
    gt_total_chars_matched_count = 0

    # End-to-end readable plates tracking
    e2e_matched_preds: list[str] = []
    e2e_matched_refs: list[str] = []
    e2e_all_preds: list[str] = []
    e2e_all_refs: list[str] = []

    visual_cases: dict[str, tuple[str, np.ndarray, Any, str]] = {}

    for item in test_items:
        stem = item["stem"]
        img_path = raw_images_dir / f"{stem}.png"
        img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        gt_list = refs_by_stem.get(stem, [])

        res = pipeline.predict(img_bgr)
        lat_det.append(res.timing_ms["detection_ms"])
        lat_ext.append(res.timing_ms["extraction_ms"])
        lat_seg.append(res.timing_ms["segmentation_ms"])
        lat_rec.append(res.timing_ms["recognition_ms"])
        lat_tot.append(res.timing_ms["total_ms"])

        # Match predicted plates to GT boxes by highest IoU
        matched_gt_indices: set[int] = set()
        gt_to_pred: dict[int, Any] = {}

        for pred_plate in res.plates:
            best_iou = 0.0
            best_gi = -1
            for gi, gt_rec in enumerate(gt_list):
                if gi in matched_gt_indices:
                    continue
                iou = compute_iou_xyxy(pred_plate.bbox_xyxy, gt_rec["bbox_xyxy"])
                if iou > best_iou:
                    best_iou = iou
                    best_gi = gi

            if best_iou >= iou_thresh and best_gi >= 0:
                tp_total += 1
                matched_gt_indices.add(best_gi)
                gt_to_pred[best_gi] = (pred_plate, round(best_iou, 4))
            else:
                fp_total += 1
                fp_rec = {
                    "image_stem": stem,
                    "confidence": round(pred_plate.detection_confidence, 4),
                    "bbox_xyxy": [round(v, 1) for v in pred_plate.bbox_xyxy],
                    "crop_size": pred_plate.crop_size,
                    "pred_status": pred_plate.status,
                    "pred_text": pred_plate.plate_text,
                }
                false_positives.append(fp_rec)
                if "false_positive" not in visual_cases and pred_plate.detection_confidence >= 0.35:
                    visual_cases["false_positive"] = (
                        f"Faux Positif ({stem})",
                        res.annotated_image_bgr,
                        res,
                        f"Détection parasite '{pred_plate.plate_text}' (conf={pred_plate.detection_confidence:.2f})",
                    )

        fn_total += len(gt_list) - len(matched_gt_indices)

        per_image_rows.append(
            {
                "image_stem": stem,
                "gt_plates_count": len(gt_list),
                "pred_plates_count": len(res.plates),
                "tp": len(matched_gt_indices),
                "fp": len(res.plates) - len(matched_gt_indices),
                "fn": len(gt_list) - len(matched_gt_indices),
                "pipeline_status": res.status,
                "gt_texts": "|".join(g["gt_plate_text"] for g in gt_list),
                "pred_texts": "|".join(p.plate_text or f"[{p.status}]" for p in res.plates),
                "total_ms": res.timing_ms["total_ms"],
            }
        )

        # Evaluate each GT plate (both end-to-end matched AND isolated GT crop)
        for gi, gt_rec in enumerate(gt_list):
            gt_text = gt_rec["gt_plate_text"]
            is_readable = gt_rec["readability"] == "readable"
            is_small = gt_rec["crop_height"] <= small_h_thresh
            notes = gt_rec["notes"]

            # Isolated GT crop segmentation + HOG + K-NN
            gt_crop = cv2.imread(str(resolve_path(gt_rec["crop_file"])), cv2.IMREAD_COLOR)
            cw, ch = gt_rec["crop_width"], gt_rec["crop_height"]
            gt_crop_text = ""
            gt_crop_seg_stage = "skipped_too_small"
            gt_crop_char_count = 0

            if cw < pipeline.min_plate_width or ch < pipeline.min_plate_height:
                gt_seg_too_small += 1
            else:
                seg_gt = segment_plate(gt_crop, config=pipeline.config)
                seg_gt, gt_predictions, _ = pipeline.recognize_plate_segments(seg_gt)
                gt_crop_seg_stage = seg_gt.segmentation_stage
                gt_seg_stages[gt_crop_seg_stage] = gt_seg_stages.get(gt_crop_seg_stage, 0) + 1
                gt_crop_char_count = len(seg_gt.char_images_32)
                if gt_crop_char_count >= 2:
                    gt_seg_success += 1
                    gt_crop_text = "".join(vote.char for vote in gt_predictions)
                else:
                    gt_seg_failed += 1

            if is_readable:
                gt_readable_preds.append(gt_crop_text)
                gt_readable_refs.append(gt_text)
                gt_len = len(gt_text)
                gt_total_chars_expected += gt_len
                gt_total_chars_matched_count += max(0, gt_len - abs(gt_crop_char_count - gt_len))
                if gt_crop_char_count == gt_len:
                    gt_readable_char_count_exact += 1
                elif gt_crop_char_count < gt_len:
                    gt_readable_char_count_under += 1
                else:
                    gt_readable_char_count_over += 1

            # End-to-end matched result
            detected = gi in gt_to_pred
            if detected:
                p_obj, iou_val = gt_to_pred[gi]
                e2e_text = p_obj.plate_text
                e2e_status = p_obj.status
                e2e_conf = p_obj.detection_confidence
                e2e_chars = len(p_obj.characters)
                e2e_stage = p_obj.segmentation_result.segmentation_stage if p_obj.segmentation_result else p_obj.status
            else:
                e2e_text = ""
                e2e_status = "missed_detection"
                e2e_conf = 0.0
                e2e_chars = 0
                e2e_stage = "none"
                iou_val = 0.0

            edit_dist = None
            if is_readable:
                dist_all, _, _, _ = levenshtein_sdi(e2e_text, gt_text)
                e2e_all_preds.append(e2e_text)
                e2e_all_refs.append(gt_text)
                if detected:
                    e2e_matched_preds.append(e2e_text)
                    e2e_matched_refs.append(gt_text)
                    edit_dist = dist_all
                else:
                    edit_dist = len(gt_text)

                # Capture representative visual examples
                if "success_exact" not in visual_cases and detected and e2e_text == gt_text:
                    visual_cases["success_exact"] = (
                        f"Succès Exact ({stem})",
                        res.annotated_image_bgr,
                        res,
                        f"GT='{gt_text}' == Pred='{e2e_text}'",
                    )
                if "low_light" not in visual_cases and "low_light" in notes:
                    visual_cases["low_light"] = (
                        f"Faible Luminosité ({stem})",
                        res.annotated_image_bgr,
                        res,
                        f"GT='{gt_text}' vs Pred='{e2e_text}'",
                    )
                if "small_plate" not in visual_cases and is_small and (not detected or edit_dist > 2):
                    visual_cases["small_plate"] = (
                        f"Petite Plaque ({stem}, {cw}×{ch}px)",
                        res.annotated_image_bgr,
                        res,
                        f"GT='{gt_text}' -> {e2e_status} ('{e2e_text}')",
                    )
                if "lookalike" not in visual_cases and detected and 0 < (edit_dist or 0) <= 2 and len(e2e_text) == len(gt_text):
                    visual_cases["lookalike"] = (
                        f"Caractères Similaires ({stem})",
                        res.annotated_image_bgr,
                        res,
                        f"GT='{gt_text}' vs Pred='{e2e_text}' (CER={edit_dist}/{len(gt_text)})",
                    )

            per_plate_rows.append(
                {
                    "plate_id": gt_rec["plate_id"],
                    "image_stem": stem,
                    "crop_width": cw,
                    "crop_height": ch,
                    "is_small_plate": is_small,
                    "readability": gt_rec["readability"],
                    "notes": notes,
                    "gt_plate_text": gt_text,
                    "detected_e2e": detected,
                    "iou": iou_val,
                    "det_conf": e2e_conf,
                    "e2e_status": e2e_status,
                    "e2e_seg_stage": e2e_stage,
                    "e2e_chars_count": e2e_chars,
                    "e2e_pred_text": e2e_text,
                    "e2e_edit_distance": edit_dist if edit_dist is not None else "",
                    "e2e_exact_match": (e2e_text == gt_text) if is_readable else "",
                    "gt_crop_seg_stage": gt_crop_seg_stage,
                    "gt_crop_chars_count": gt_crop_char_count,
                    "gt_crop_pred_text": gt_crop_text,
                }
            )

    # Save CSV tables in results/evaluation/
    _write_csv(out_dir / "per_image_test_results.csv", per_image_rows)
    _write_csv(out_dir / "per_plate_test_results.csv", per_plate_rows)

    # Compute aggregate metrics
    e2e_p = tp_total / (tp_total + fp_total) if (tp_total + fp_total) else 0.0
    e2e_r = tp_total / (tp_total + fn_total) if (tp_total + fn_total) else 0.0
    e2e_f1 = (2 * e2e_p * e2e_r / (e2e_p + e2e_r)) if (e2e_p + e2e_r) else 0.0

    cer_e2e_matched = compute_cer(e2e_matched_preds, e2e_matched_refs)
    cer_e2e_all = compute_cer(e2e_all_preds, e2e_all_refs)
    cer_gt_crop = compute_cer(gt_readable_preds, gt_readable_refs)

    exact_matched = sum(1 for p, g in zip(e2e_matched_preds, e2e_matched_refs) if p == g)
    within1_matched = sum(1 for p, g in zip(e2e_matched_preds, e2e_matched_refs) if levenshtein_sdi(p, g)[0] <= 1)
    within2_matched = sum(1 for p, g in zip(e2e_matched_preds, e2e_matched_refs) if levenshtein_sdi(p, g)[0] <= 2)

    exact_all = sum(1 for p, g in zip(e2e_all_preds, e2e_all_refs) if p == g)
    exact_gt_crop = sum(1 for p, g in zip(gt_readable_preds, gt_readable_refs) if p == g)

    # Stratify performance by plate size & condition
    readable_rows = [r for r in per_plate_rows if r["readability"] == "readable"]
    small_rows = [r for r in readable_rows if r["is_small_plate"]]
    normal_rows = [r for r in readable_rows if not r["is_small_plate"]]
    low_light_rows = [r for r in readable_rows if "low_light" in r["notes"] or "dark" in r["notes"]]

    def _subset_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
        if not rows:
            return {"count": 0}
        det_hits = sum(1 for r in rows if r["detected_e2e"])
        preds = [r["e2e_pred_text"] for r in rows]
        refs = [r["gt_plate_text"] for r in rows]
        m_preds = [r["e2e_pred_text"] for r in rows if r["detected_e2e"]]
        m_refs = [r["gt_plate_text"] for r in rows if r["detected_e2e"]]
        return {
            "count": len(rows),
            "detection_recall": round(det_hits / len(rows), 4),
            "cer_all": compute_cer(preds, refs)["cer"],
            "cer_detected_only": compute_cer(m_preds, m_refs)["cer"] if m_refs else None,
            "exact_match_all": round(sum(1 for p, g in zip(preds, refs) if p == g) / len(rows), 4),
        }

    lat_tot_arr = np.asarray(lat_tot, dtype=np.float64)
    mean_total_ms = float(np.mean(lat_tot_arr)) if lat_tot_arr.size else 0.0

    summary = {
        "evaluation_scope": {
            "split": "test",
            "num_images": len(test_items),
            "total_gt_plates": len(per_plate_rows),
            "readable_gt_plates": len(readable_rows),
            "unreadable_gt_plates": len(per_plate_rows) - len(readable_rows),
            "models_used": {
                "detector": str(config["yolo"]["best_model_path"]),
                "yolo_conf_threshold": float(config["yolo"]["conf_threshold"]),
                "recognizer": str(config["knn"]["model_output_path"]),
                "easyocr_used_for_inference": False,
            },
        },
        "detection_yolov8n": {
            "ultralytics_test": det_eval_json["ultralytics_eval"]["test"],
            "pipeline_test_iou50": {
                "TP": tp_total,
                "FP": fp_total,
                "FN": fn_total,
                "precision": round(e2e_p, 4),
                "recall": round(e2e_r, 4),
                "f1_score": round(e2e_f1, 4),
            },
        },
        "segmentation_opencv": {
            "gt_plates_total": len(per_plate_rows),
            "gt_plates_segmented_ge2_chars": gt_seg_success,
            "gt_plates_segmentation_failed": gt_seg_failed,
            "gt_plates_skipped_too_small": gt_seg_too_small,
            "gt_plate_segmentation_success_rate": round(gt_seg_success / max(1, len(per_plate_rows)), 4),
            "gt_plate_segmentation_failure_rate": round((gt_seg_failed + gt_seg_too_small) / max(1, len(per_plate_rows)), 4),
            "gt_segmentation_stages": gt_seg_stages,
            "readable_plates_count": len(readable_rows),
            "exact_char_count_match_rate": round(gt_readable_char_count_exact / max(1, len(readable_rows)), 4),
            "under_segmented_rate": round(gt_readable_char_count_under / max(1, len(readable_rows)), 4),
            "over_segmented_rate": round(gt_readable_char_count_over / max(1, len(readable_rows)), 4),
            "correctly_segmented_char_rate_by_count": round(
                gt_total_chars_matched_count / max(1, gt_total_chars_expected), 4
            ),
        },
        "character_recognition_knn": knn_eval_json["test_metrics"],
        "end_to_end_recognition": {
            "detected_readable_plates_count": len(e2e_matched_refs),
            "exact_plate_match_detected": exact_matched,
            "exact_plate_match_rate_detected": round(exact_matched / max(1, len(e2e_matched_refs)), 4),
            "within_1_char_rate_detected": round(within1_matched / max(1, len(e2e_matched_refs)), 4),
            "within_2_chars_rate_detected": round(within2_matched / max(1, len(e2e_matched_refs)), 4),
            "cer_detected_readable_plates": cer_e2e_matched,
            "exact_plate_match_all_readable": exact_all,
            "exact_plate_match_rate_all_readable": round(exact_all / max(1, len(e2e_all_refs)), 4),
            "cer_all_readable_plates": cer_e2e_all,
            "gt_crop_isolated_exact_match_rate": round(exact_gt_crop / max(1, len(gt_readable_refs)), 4),
            "gt_crop_isolated_cer": cer_gt_crop,
        },
        "cpu_timing_ms": {
            "mean_detection_ms": round(float(np.mean(lat_det)), 2),
            "mean_extraction_ms": round(float(np.mean(lat_ext)), 2),
            "mean_segmentation_ms": round(float(np.mean(lat_seg)), 2),
            "mean_recognition_ms": round(float(np.mean(lat_rec)), 2),
            "mean_total_ms": round(mean_total_ms, 2),
            "median_total_ms": round(float(np.median(lat_tot_arr)), 2),
            "p95_total_ms": round(float(np.percentile(lat_tot_arr, 95)), 2),
            "fps_cpu": round(1000.0 / mean_total_ms, 2) if mean_total_ms > 0 else 0.0,
        },
        "failure_and_condition_analysis": {
            "normal_plates_h_gt_25": _subset_stats(normal_rows),
            "small_plates_h_le_25": _subset_stats(small_rows),
            "low_light_or_dark_plates": _subset_stats(low_light_rows),
            "false_positives_count": len(false_positives),
            "false_positives": false_positives,
            "top_character_confusions_knn_test": knn_eval_json["test_confusion_analysis"]["top_confused_pairs"][:10],
        },
    }

    _plot_global_summary(summary, out_dir / "global_performance_summary.png")
    _plot_failure_cases(visual_cases, out_dir / "failure_cases_analysis.png")

    (out_dir / "global_evaluation_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write a list of dicts to a CSV file cleanly."""
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _plot_global_summary(summary: dict[str, Any], output_path: Path) -> None:
    """Create a 4-panel Phase 7 summary figure of metrics, CER, latency, and plate-size stratification."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle("Phase 7 — Évaluation Globale du Système PlateVision AI (Test Set Indépendant)", fontsize=14, fontweight="bold")

    # 1. Module-level Metrics
    ax1 = axes[0, 0]
    det = summary["detection_yolov8n"]["ultralytics_test"]
    det_e2e = summary["detection_yolov8n"]["pipeline_test_iou50"]
    knn = summary["character_recognition_knn"]
    labels1 = ["YOLO\nmAP@50", "YOLO\nF1 (e2e)", "Segm.\nSuccess", "K-NN\nAcc", "K-NN\nW-F1"]
    vals1 = [
        det["mAP50"],
        det_e2e["f1_score"],
        summary["segmentation_opencv"]["gt_plate_segmentation_success_rate"],
        knn["accuracy"],
        knn["f1_weighted"],
    ]
    bars1 = ax1.bar(labels1, vals1, color=["#2563eb", "#3b82f6", "#0d9488", "#16a34a", "#22c55e"])
    ax1.set_ylim(0, 1.08)
    ax1.set_title("Performances par Module")
    ax1.grid(axis="y", alpha=0.25)
    for b, v in zip(bars1, vals1):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", fontweight="bold", fontsize=9)

    # 2. End-to-End Recognition & CER
    ax2 = axes[0, 1]
    e2e = summary["end_to_end_recognition"]
    labels2 = [
        "CER\n(Détectées)",
        "CER\n(Toutes 67)",
        "Exact\n(Détectées)",
        "≤1 car.\n(Détectées)",
        "≤2 car.\n(Détectées)",
    ]
    vals2 = [
        e2e["cer_detected_readable_plates"]["cer"],
        e2e["cer_all_readable_plates"]["cer"],
        e2e["exact_plate_match_rate_detected"],
        e2e["within_1_char_rate_detected"],
        e2e["within_2_chars_rate_detected"],
    ]
    bars2 = ax2.bar(labels2, vals2, color=["#dc2626", "#ef4444", "#16a34a", "#f59e0b", "#eab308"])
    ax2.set_ylim(0, 1.08)
    ax2.set_title("Reconnaissance Globale & Character Error Rate (CER)")
    ax2.grid(axis="y", alpha=0.25)
    for b, v in zip(bars2, vals2):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", fontweight="bold", fontsize=9)

    # 3. CPU Latency Breakdown
    ax3 = axes[1, 0]
    tm = summary["cpu_timing_ms"]
    stages = ["Détection\nYOLOv8n", "Extraction\nFull-Res", "Segmentation\nOpenCV", "HOG + K-NN\nReconnaissance", "Total\nPipeline"]
    times = [tm["mean_detection_ms"], tm["mean_extraction_ms"], tm["mean_segmentation_ms"], tm["mean_recognition_ms"], tm["mean_total_ms"]]
    bars3 = ax3.bar(stages, times, color=["#2563eb", "#64748b", "#0d9488", "#7c3aed", "#0f172a"])
    ax3.set_title(f"Temps d'Exécution Moyen sur CPU ({tm['fps_cpu']:.1f} FPS)")
    ax3.set_ylabel("Temps (ms / image)")
    ax3.grid(axis="y", alpha=0.25)
    for b, v in zip(bars3, times):
        ax3.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f} ms", ha="center", fontweight="bold", fontsize=9)

    # 4. Condition Stratification (Normal vs Small vs Low-Light)
    ax4 = axes[1, 1]
    fa = summary["failure_and_condition_analysis"]
    conds = ["Plaques >25px\n(Normales)", "Petites ≤25px", "Faible lum. /\nFond sombre"]
    sub_list = [fa["normal_plates_h_gt_25"], fa["small_plates_h_le_25"], fa["low_light_or_dark_plates"]]
    x = np.arange(len(conds))
    w = 0.34
    rec_vals = [s.get("detection_recall", 0.0) for s in sub_list]
    cer_vals = [s.get("cer_all", 0.0) for s in sub_list]
    b_rec = ax4.bar(x - w / 2, rec_vals, w, label="Rappel Détection", color="#2563eb")
    b_cer = ax4.bar(x + w / 2, cer_vals, w, label="CER Global", color="#dc2626")
    ax4.set_xticks(x)
    ax4.set_xticklabels(conds)
    ax4.set_ylim(0, 1.08)
    ax4.set_title("Impact de la Taille et des Conditions d'Éclairage")
    ax4.grid(axis="y", alpha=0.25)
    ax4.legend()
    for bars in (b_rec, b_cer):
        for b in bars:
            v = b.get_height()
            ax4.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=8.5, fontweight="bold")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_failure_cases(
    visual_cases: dict[str, tuple[str, np.ndarray, Any, str]],
    output_path: Path,
) -> None:
    """Render visual examples of success and failure categories on the test set."""
    if not visual_cases:
        return
    items = list(visual_cases.values())
    cols = 2 if len(items) == 4 else min(3, len(items))
    rows = int(np.ceil(len(items) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(7.2 * cols, 4.8 * rows))
    axes_flat = np.atleast_1d(axes).flatten()
    fig.suptitle("Phase 7 — Analyse Visuelle des Cas de Réussite et d'Échec (Test Set)", fontsize=14, fontweight="bold")

    for idx, ax in enumerate(axes_flat):
        if idx >= len(items):
            ax.axis("off")
            continue
        title, img_bgr, _, subtitle = items[idx]
        ax.imshow(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        ax.set_title(f"{title}\n{subtitle}", fontsize=10, pad=10)
        ax.axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.93], h_pad=2.5, w_pad=1.5)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
