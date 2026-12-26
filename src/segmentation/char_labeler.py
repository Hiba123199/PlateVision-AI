"""EasyOCR-assisted character labeling, uncertainty audit, manual review workflow, and class export."""

from __future__ import annotations

import csv
import json
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import easyocr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.detection.detector import configure_cpu_runtime
from src.segmentation.char_segmenter import PlateSegmentationResult, segment_plate
from src.utils import load_config, resolve_path, set_seed

VALID_CLASSES = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")


def _clean_alnum(text: str) -> str:
    """Keep only uppercase ASCII alphanumeric characters A-Z and 0-9."""
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def _prepare_char_for_easyocr(char_32: np.ndarray) -> np.ndarray:
    """Upscale a 32x32 character with white margins for reliable EasyOCR CRNN recognition."""
    upscaled = cv2.resize(char_32, (64, 64), interpolation=cv2.INTER_CUBIC)
    padded = cv2.copyMakeBorder(
        upscaled,
        16,
        16,
        16,
        16,
        borderType=cv2.BORDER_CONSTANT,
        value=255,
    )
    return cv2.cvtColor(padded, cv2.COLOR_GRAY2BGR)


def _create_easyocr_reader(config: dict[str, Any]) -> easyocr.Reader:
    """Initialize offline-safe EasyOCR CPU reader inside workspace models directory."""
    model_dir = resolve_path(config["character_labeling"]["easyocr_model_dir"])
    model_dir.mkdir(parents=True, exist_ok=True)
    has_weights = (model_dir / "craft_mlt_25k.pth").exists() and (model_dir / "english_g2.pth").exists()
    return easyocr.Reader(
        ["en"],
        gpu=False,
        model_storage_directory=str(model_dir),
        user_network_directory=str(model_dir),
        download_enabled=not has_weights,
        verbose=False,
    )


def _read_plate_context(
    reader: easyocr.Reader,
    plate_bgr: np.ndarray,
    allowlist: str,
) -> str:
    """Run whole-plate EasyOCR to obtain contextual string for cross-checking segmented chars."""
    h, w = plate_bgr.shape[:2]
    scaled = cv2.resize(plate_bgr, (max(w * 2, 160), max(h * 2, 64)), interpolation=cv2.INTER_CUBIC)
    try:
        results = reader.readtext(scaled, allowlist=allowlist, detail=1, paragraph=False)
    except Exception:
        return ""
    if not results:
        return ""
    # Sort detected text fragments top-to-bottom, left-to-right
    results_sorted = sorted(results, key=lambda item: (min(pt[1] for pt in item[0]), min(pt[0] for pt in item[0])))
    return "".join(_clean_alnum(item[1]) for item in results_sorted)


def _evaluate_label_certainty(
    pred_char: str,
    conf: float,
    char_idx: int,
    total_chars: int,
    plate_context: str,
    lbl_cfg: dict[str, Any],
) -> tuple[str, str]:
    """Classify a segmented character label as accepted, needs_review, or rejected."""
    accept_thr = float(lbl_cfg.get("accept_conf_threshold", 0.55))
    ambig_thr = float(lbl_cfg.get("ambiguous_conf_threshold", 0.75))
    ambig_chars = set(lbl_cfg.get("ambiguous_chars", []))

    if not pred_char:
        return "rejected", "empty_easyocr_prediction"
    if len(pred_char) != 1 or pred_char not in VALID_CLASSES:
        return "rejected", f"non_single_alnum:{pred_char}"

    reasons: list[str] = []
    if conf < accept_thr:
        reasons.append(f"low_conf<{accept_thr:.2f}")
    if pred_char in ambig_chars and conf < ambig_thr:
        reasons.append(f"ambiguous_char_{pred_char}_conf<{ambig_thr:.2f}")
    if len(plate_context) == total_chars and char_idx < len(plate_context):
        ctx_char = plate_context[char_idx]
        if ctx_char != pred_char:
            reasons.append(f"context_mismatch(plate={ctx_char},char={pred_char})")

    if reasons:
        return "needs_review", ";".join(reasons)
    return "accepted", "ok"


def run_segmentation_and_labeling(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Segment extracted plates, label characters with EasyOCR, audit uncertainties, and export dataset."""
    if config is None:
        config = load_config()

    set_seed(int(config["project"]["seed"]))
    configure_cpu_runtime(int(config["yolo"].get("cpu_threads", 4)))

    seg_cfg = config["segmentation"]
    lbl_cfg = config["character_labeling"]

    source_mode = str(seg_cfg.get("source_plates", "ground_truth"))
    plates_meta_rel = (
        config["plate_extraction"]["ground_truth_dir"]
        if source_mode == "ground_truth"
        else config["plate_extraction"]["predicted_dir"]
    )
    plates_meta_path = resolve_path(plates_meta_rel) / "metadata.json"
    if not plates_meta_path.exists():
        raise FileNotFoundError(f"Plate metadata not found: {plates_meta_path}")

    plates_meta = json.loads(plates_meta_path.read_text(encoding="utf-8"))

    chars_root = resolve_path(config["paths"]["characters_dir"])
    review_root = resolve_path(lbl_cfg["review_queue_dir"])
    figures_dir = resolve_path(config["paths"]["figures_dir"])
    reports_dir = resolve_path(config["paths"]["reports_dir"])
    figures_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    # Clean previous Phase 3 outputs while preserving .gitkeep
    for sub in ("train", "val", "test", "review_queue"):
        target = chars_root / sub
        if target.exists():
            shutil.rmtree(target)
    csv_path = resolve_path(lbl_cfg["manual_validation_csv"])
    if csv_path.exists():
        csv_path.unlink()

    chars_root.mkdir(parents=True, exist_ok=True)
    review_root.mkdir(parents=True, exist_ok=True)

    reader = _create_easyocr_reader(config)
    allowlist = str(lbl_cfg.get("allowlist", "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"))
    min_pw = int(seg_cfg.get("min_plate_width", 28))
    min_ph = int(seg_cfg.get("min_plate_height", 12))
    min_chars = int(lbl_cfg.get("min_chars_per_plate", 2))
    max_chars = int(lbl_cfg.get("max_chars_per_plate", 12))

    validation_rows: list[dict[str, Any]] = []
    skipped_tiny_plates: list[dict[str, Any]] = []
    plate_stats_by_split: dict[str, dict[str, int]] = {}
    status_counts: Counter[str] = Counter()
    reason_counts: Counter[str] = Counter()
    class_split_counts: dict[str, Counter[str]] = {s: Counter() for s in ("train", "val", "test")}
    polarity_counts: Counter[str] = Counter()
    method_counts: Counter[str] = Counter()

    vis_seg_samples: list[dict[str, Any]] = []
    vis_review_samples: list[dict[str, Any]] = []
    seen_vis_stems: set[str] = set()

    sample_counter = 0

    for split_name in ("train", "val", "test"):
        split_plates = plates_meta["splits"][split_name]["plates"]
        print(f"  -> Processing split '{split_name}' ({len(split_plates)} plates)...", flush=True)
        split_dir = chars_root / split_name
        split_dir.mkdir(parents=True, exist_ok=True)
        (review_root / split_name).mkdir(parents=True, exist_ok=True)

        readable_plates = 0
        plates_with_chars = 0
        plates_flagged_count = 0
        total_segmented_in_split = 0

        for p_idx, plate_rec in enumerate(split_plates):
            if (p_idx + 1) % 50 == 0 or (p_idx + 1) == len(split_plates):
                print(f"     [{split_name}] {p_idx + 1}/{len(split_plates)} plates processed", flush=True)
            pw, ph = plate_rec["crop_size"]
            crop_rel = plate_rec["crop_file"]
            crop_abs = resolve_path(crop_rel)

            if pw < min_pw or ph < min_ph:
                skipped_tiny_plates.append(
                    {
                        "split": split_name,
                        "stem": plate_rec["stem"],
                        "crop_file": crop_rel,
                        "crop_size": [pw, ph],
                    }
                )
                continue

            plate_bgr = cv2.imread(str(crop_abs), cv2.IMREAD_COLOR)
            if plate_bgr is None or plate_bgr.size == 0:
                continue

            readable_plates += 1
            seg_res: PlateSegmentationResult = segment_plate(plate_bgr, config=config)
            polarity_counts[seg_res.polarity] += 1
            method_counts[seg_res.method] += 1

            n_chars = len(seg_res.char_images_32)
            if n_chars > 0:
                plates_with_chars += 1
            if n_chars < min_chars or n_chars > max_chars:
                plates_flagged_count += 1

            plate_context = _read_plate_context(reader, seg_res.normalized_bgr, allowlist=allowlist)
            plate_stem_tag = Path(crop_rel).stem

            char_preds_for_vis: list[tuple[str, float, str]] = []
            for c_idx, char_32 in enumerate(seg_res.char_images_32):
                sample_counter += 1
                total_segmented_in_split += 1
                sample_id = f"char_{sample_counter:05d}"

                ocr_input = _prepare_char_for_easyocr(char_32)
                try:
                    rec_out = reader.recognize(ocr_input, allowlist=allowlist, detail=1)
                except Exception:
                    rec_out = []

                raw_text = rec_out[0][1] if rec_out else ""
                conf = float(rec_out[0][2]) if rec_out else 0.0
                pred_char = _clean_alnum(raw_text)

                status, reason = _evaluate_label_certainty(
                    pred_char=pred_char,
                    conf=conf,
                    char_idx=c_idx,
                    total_chars=n_chars,
                    plate_context=plate_context,
                    lbl_cfg=lbl_cfg,
                )
                status_counts[status] += 1
                for part in reason.split(";"):
                    reason_counts[part] += 1

                if status == "accepted":
                    out_dir = split_dir / pred_char
                    out_dir.mkdir(parents=True, exist_ok=True)
                    out_path = out_dir / f"{plate_stem_tag}_c{c_idx:02d}_{int(round(conf * 100)):02d}.png"
                    class_split_counts[split_name][pred_char] += 1
                else:
                    safe_pred = pred_char if pred_char else "UNK"
                    out_path = review_root / split_name / f"{sample_id}_{plate_stem_tag}_c{c_idx:02d}_{safe_pred}.png"
                    if len(vis_review_samples) < 16 and status == "needs_review":
                        vis_review_samples.append(
                            {
                                "sample_id": sample_id,
                                "split": split_name,
                                "char_img": char_32,
                                "pred": pred_char or "?",
                                "conf": conf,
                                "reason": reason,
                            }
                        )

                cv2.imwrite(str(out_path), char_32)
                rel_out_path = str(out_path.relative_to(resolve_path("."))).replace("\\", "/")

                validation_rows.append(
                    {
                        "sample_id": sample_id,
                        "split": split_name,
                        "plate_stem": plate_rec["stem"],
                        "plate_file": crop_rel,
                        "char_index": c_idx,
                        "easyocr_pred": pred_char,
                        "easyocr_conf": round(conf, 4),
                        "plate_ocr_context": plate_context,
                        "status": status,
                        "review_reason": reason,
                        "image_path": rel_out_path,
                        "corrected_label": "",
                    }
                )
                char_preds_for_vis.append((pred_char or "?", conf, status))

            if (
                split_name == "test"
                and len(vis_seg_samples) < 6
                and 4 <= n_chars <= 10
                and plate_rec["stem"] not in seen_vis_stems
            ):
                seen_vis_stems.add(plate_rec["stem"])
                vis_seg_samples.append(
                    {
                        "plate_stem": plate_stem_tag,
                        "plate_bgr": plate_bgr,
                        "seg_res": seg_res,
                        "char_preds": char_preds_for_vis,
                    }
                )

        plate_stats_by_split[split_name] = {
            "total_plates": len(split_plates),
            "readable_plates": readable_plates,
            "skipped_tiny_plates": len(split_plates) - readable_plates,
            "plates_with_contours": plates_with_chars,
            "plates_outside_char_range": plates_flagged_count,
            "segmented_characters": total_segmented_in_split,
            "accepted_characters": int(sum(class_split_counts[split_name].values())),
        }

    # Write manual validation CSV manifest
    fieldnames = [
        "sample_id",
        "split",
        "plate_stem",
        "plate_file",
        "char_index",
        "easyocr_pred",
        "easyocr_conf",
        "plate_ocr_context",
        "status",
        "review_reason",
        "image_path",
        "corrected_label",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(validation_rows)

    # Generate Phase 3 visualizations
    _plot_segmentation_steps(vis_seg_samples, figures_dir / "segmentation_steps_samples.png")
    _plot_class_distribution(class_split_counts, status_counts, figures_dir / "character_class_distribution.png")
    _plot_uncertain_characters(vis_review_samples, figures_dir / "uncertain_characters_review.png")

    all_classes_present = sorted(set().union(*(c.keys() for c in class_split_counts.values())))
    missing_classes = [cls for cls in VALID_CLASSES if cls not in all_classes_present]

    summary = {
        "source_plates": source_mode,
        "plate_filters": {"min_plate_width": min_pw, "min_plate_height": min_ph},
        "char_target_size": list(seg_cfg["char_target_size"]),
        "total_plates_input": sum(v["total_plates"] for v in plate_stats_by_split.values()),
        "total_readable_plates": sum(v["readable_plates"] for v in plate_stats_by_split.values()),
        "total_skipped_tiny_plates": len(skipped_tiny_plates),
        "total_segmented_characters": len(validation_rows),
        "status_counts": dict(status_counts),
        "review_reasons_breakdown": dict(reason_counts),
        "polarity_counts": dict(polarity_counts),
        "binarization_method_counts": dict(method_counts),
        "splits": plate_stats_by_split,
        "classes_present_count": len(all_classes_present),
        "missing_classes": missing_classes,
        "class_distribution": {
            cls: {s: int(class_split_counts[s][cls]) for s in ("train", "val", "test")}
            for cls in VALID_CLASSES
            if sum(class_split_counts[s][cls] for s in ("train", "val", "test")) > 0
        },
        "manual_validation_csv": str(lbl_cfg["manual_validation_csv"]),
        "review_queue_dir": str(lbl_cfg["review_queue_dir"]),
    }

    with (reports_dir / "phase3_segmentation_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return summary


def apply_manual_validation(config: dict[str, Any] | None = None) -> dict[str, int]:
    """Promote manually corrected labels from manual_validation.csv into data/characters/{split}/{CLASS}/."""
    if config is None:
        config = load_config()

    lbl_cfg = config["character_labeling"]
    csv_path = resolve_path(lbl_cfg["manual_validation_csv"])
    chars_root = resolve_path(config["paths"]["characters_dir"])
    if not csv_path.exists():
        raise FileNotFoundError(f"Manual validation CSV not found: {csv_path}")

    with csv_path.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    promoted = 0
    rejected_manual = 0
    for row in rows:
        corr = row.get("corrected_label", "").strip().upper()
        if not corr:
            continue
        src_img = resolve_path(row["image_path"])
        if not src_img.exists():
            continue

        if corr in {"REJECT", "NOISE", "DELETE"}:
            row["status"] = "rejected_manual"
            rejected_manual += 1
            continue

        if len(corr) == 1 and corr in VALID_CLASSES:
            dst_dir = chars_root / row["split"] / corr
            dst_dir.mkdir(parents=True, exist_ok=True)
            dst_img = dst_dir / f"{row['sample_id']}_manual_{corr}.png"
            shutil.copy2(src_img, dst_img)
            if "review_queue" in src_img.parts:
                src_img.unlink()
            row["status"] = "validated_manual"
            row["image_path"] = str(dst_img.relative_to(resolve_path("."))).replace("\\", "/")
            promoted += 1

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
        writer.writeheader()
        writer.writerows(rows)

    return {"promoted": promoted, "rejected_manual": rejected_manual}


def _plot_segmentation_steps(samples: list[dict[str, Any]], output_path: Path) -> None:
    """Visualize preprocessing, binarization, sorted contours, and 32x32 characters."""
    if not samples:
        return

    rows = len(samples)
    cols = 5
    fig, axes = plt.subplots(rows, cols, figsize=(20, 2.8 * rows))
    if rows == 1:
        axes = np.expand_dims(axes, axis=0)
    fig.suptitle("Phase 3 — OpenCV Plate Segmentation & EasyOCR Labeling Pipeline", fontsize=14, fontweight="bold")

    titles = [
        "1. Plate Originale",
        "2. Gris + Débruitage",
        "3. Binarisation + Morphologie",
        "4. Contours Filtrés & Triés",
        "5. Caractères 32×32 + EasyOCR",
    ]

    for r, smp in enumerate(samples):
        seg: PlateSegmentationResult = smp["seg_res"]
        contour_vis = seg.normalized_bgr.copy()
        for idx, (x, y, w, h) in enumerate(seg.char_bboxes):
            cv2.rectangle(contour_vis, (x, y), (x + w, y + h), (0, 220, 0), 2)
            cv2.putText(contour_vis, str(idx + 1), (x, max(12, y - 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)

        # Build horizontal strip of 32x32 characters
        n_chars = len(seg.char_images_32)
        strip_w = max(1, n_chars * 36)
        strip = np.full((52, strip_w, 3), 245, dtype=np.uint8)
        for idx, (c32, (pred, conf, st)) in enumerate(zip(seg.char_images_32, smp["char_preds"])):
            x0 = idx * 36 + 2
            c_bgr = cv2.cvtColor(c32, cv2.COLOR_GRAY2BGR)
            strip[2:34, x0 : x0 + 32] = c_bgr
            color = (0, 140, 0) if st == "accepted" else ((0, 140, 255) if st == "needs_review" else (0, 0, 200))
            cv2.putText(strip, f"{pred}", (x0 + 8, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

        panels = [
            cv2.cvtColor(smp["plate_bgr"], cv2.COLOR_BGR2RGB),
            seg.denoised,
            seg.morphed,
            cv2.cvtColor(contour_vis, cv2.COLOR_BGR2RGB),
            cv2.cvtColor(strip, cv2.COLOR_BGR2RGB),
        ]
        cmaps = [None, "gray", "gray", None, None]

        for c in range(cols):
            ax = axes[r, c]
            ax.imshow(panels[c], cmap=cmaps[c])
            if r == 0:
                ax.set_title(titles[c], fontsize=10, fontweight="bold")
            if c == 0:
                ax.set_ylabel(f"{smp['plate_stem']}\n({seg.method}/{seg.polarity[:4]})", fontsize=8.5, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_class_distribution(
    class_split_counts: dict[str, Counter[str]],
    status_counts: Counter[str],
    output_path: Path,
) -> None:
    """Plot stacked bar chart of accepted A-Z / 0-9 character classes by split + audit status summary."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5.5), gridspec_kw={"width_ratios": [3.5, 1.2]})
    fig.suptitle("Phase 3 — Répartition des Classes de Caractères & Audit EasyOCR", fontsize=14, fontweight="bold")

    train_vals = np.array([class_split_counts["train"][c] for c in VALID_CLASSES])
    val_vals = np.array([class_split_counts["val"][c] for c in VALID_CLASSES])
    test_vals = np.array([class_split_counts["test"][c] for c in VALID_CLASSES])

    x = np.arange(len(VALID_CLASSES))
    ax1.bar(x, train_vals, label="Train", color="#2563eb")
    ax1.bar(x, val_vals, bottom=train_vals, label="Val", color="#f59e0b")
    ax1.bar(x, test_vals, bottom=train_vals + val_vals, label="Test", color="#10b981")
    ax1.set_xticks(x)
    ax1.set_xticklabels(VALID_CLASSES, fontsize=9)
    ax1.set_ylabel("Nombre d'échantillons acceptés")
    ax1.set_title("Distribution par classe (0-9, A-Z) et par split")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend()

    statuses = ["accepted", "needs_review", "rejected"]
    s_vals = [status_counts.get(s, 0) for s in statuses]
    s_colors = ["#16a34a", "#ea580c", "#dc2626"]
    bars = ax2.bar(statuses, s_vals, color=s_colors)
    ax2.set_title("Statut d'audit EasyOCR")
    ax2.set_ylabel("Caractères segmentés")
    ax2.grid(axis="y", alpha=0.25)
    for bar, val in zip(bars, s_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2.0, val + max(5, max(s_vals) * 0.02), str(val), ha="center", fontweight="bold")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_uncertain_characters(samples: list[dict[str, Any]], output_path: Path) -> None:
    """Plot a grid of uncertain characters flagged for manual verification."""
    if not samples:
        return

    cols = 4
    rows = int(np.ceil(len(samples) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(13, 3.0 * rows))
    axes_flat = np.atleast_1d(axes).flatten()
    fig.suptitle("Échantillons Incertains Signalés pour Validation Manuelle", fontsize=13, fontweight="bold")

    for idx, ax in enumerate(axes_flat):
        if idx >= len(samples):
            ax.axis("off")
            continue
        smp = samples[idx]
        ax.imshow(smp["char_img"], cmap="gray", vmin=0, vmax=255)
        short_reason = smp["reason"].split(";")[0][:28]
        ax.set_title(
            f"[{smp['split']}] {smp['sample_id']}\nPred: '{smp['pred']}' ({smp['conf']:.2f})\n{short_reason}",
            fontsize=8.5,
        )
        ax.set_xticks([])
        ax.set_yticks([])

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
