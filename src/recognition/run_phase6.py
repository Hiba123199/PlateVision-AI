"""CLI runner, visualizations, and multi-image validation for Phase 6 (complete pipeline)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.recognition.pipeline import PipelineResult, PlateRecognitionPipeline
from src.utils import load_config, resolve_path


def _serialize_result(stem: str, result: PipelineResult) -> dict[str, Any]:
    """Convert PipelineResult into JSON-serializable summary dict."""
    return {
        "image_id": stem,
        "status": result.status,
        "image_size": result.image_size,
        "num_plates_detected": len(result.plates),
        "timing_ms": result.timing_ms,
        "plates": [
            {
                "plate_index": p.plate_index,
                "bbox_xyxy": [round(v, 2) for v in p.bbox_xyxy],
                "detection_confidence": round(p.detection_confidence, 4),
                "crop_size": p.crop_size,
                "status": p.status,
                "plate_text": p.plate_text,
                "num_characters": len(p.characters),
                "characters": [
                    {"char": c.char, "confidence": c.confidence, "bbox_xywh": c.bbox_xywh}
                    for c in p.characters
                ],
                "extraction_ms": p.extraction_ms,
                "segmentation_ms": p.segmentation_ms,
                "recognition_ms": p.recognition_ms,
            }
            for p in result.plates
        ],
    }


def save_detail_breakdown_figure(
    cases: list[tuple[str, np.ndarray, PipelineResult]],
    output_path: Path,
) -> Path:
    """Render detailed 4-column breakdown: annotated image, extracted plate, contours, and 32x32 K-NN chars."""
    if not cases:
        return output_path

    rows = len(cases)
    cols = 4
    fig, axes = plt.subplots(rows, cols, figsize=(20, 3.6 * rows))
    if rows == 1:
        axes = np.expand_dims(axes, axis=0)
    fig.suptitle(
        "Phase 6 — Pipeline Complet : Détection YOLOv8n → Extraction → Contours OpenCV → HOG + K-NN",
        fontsize=14,
        fontweight="bold",
    )

    col_titles = [
        "1. Image + BBox + Chaîne Reconnue",
        "2. Plaque Extraite (Pleine Résolution)",
        "3. Contours Triés (Ordre de Lecture)",
        "4. Caractères 32×32 + Prédiction K-NN",
    ]

    for r, (stem, _, res) in enumerate(cases):
        ax0, ax1, ax2, ax3 = axes[r, 0], axes[r, 1], axes[r, 2], axes[r, 3]
        ax0.imshow(cv2.cvtColor(res.annotated_image_bgr, cv2.COLOR_BGR2RGB))
        texts = [p.plate_text or f"[{p.status}]" for p in res.plates] or ["Aucune plaque"]
        ax0.set_title(f"{stem} | {res.timing_ms['total_ms']:.1f} ms", fontsize=9.5, fontweight="bold")
        ax0.set_xlabel(f"Sortie: {', '.join(texts)}", fontsize=9, fontweight="bold")

        # Show primary recognized plate (or first detected plate)
        chosen_plate = next((p for p in res.plates if p.status == "recognized"), res.plates[0] if res.plates else None)
        if chosen_plate is not None and chosen_plate.crop_bgr is not None:
            ax1.imshow(cv2.cvtColor(chosen_plate.crop_bgr, cv2.COLOR_BGR2RGB))
            ax1.set_title(
                f"Plaque #{chosen_plate.plate_index + 1} ({chosen_plate.crop_size[0]}×{chosen_plate.crop_size[1]} px)",
                fontsize=9,
            )

            if chosen_plate.segmentation_result is not None:
                cvis = chosen_plate.segmentation_result.normalized_bgr.copy()
                for c_idx, (x, y, w, h) in enumerate(chosen_plate.segmentation_result.char_bboxes):
                    cv2.rectangle(cvis, (x, y), (x + w, y + h), (0, 220, 0), 2)
                    cv2.putText(cvis, str(c_idx + 1), (x, max(12, y - 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
                ax2.imshow(cv2.cvtColor(cvis, cv2.COLOR_BGR2RGB))
                ax2.set_title(f"{len(chosen_plate.characters)} caractères triés", fontsize=9)
            else:
                ax2.text(0.5, 0.5, chosen_plate.status, ha="center", va="center", fontsize=11, color="red")

            if chosen_plate.characters:
                n_ch = len(chosen_plate.characters)
                strip = np.full((56, max(1, n_ch * 36), 3), 245, dtype=np.uint8)
                for c_idx, ch in enumerate(chosen_plate.characters):
                    x0 = c_idx * 36 + 2
                    strip[2:34, x0 : x0 + 32] = cv2.cvtColor(ch.image_32, cv2.COLOR_GRAY2BGR)
                    cv2.putText(strip, ch.char, (x0 + 8, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 120, 0), 2, cv2.LINE_AA)
                ax3.imshow(cv2.cvtColor(strip, cv2.COLOR_BGR2RGB))
                ax3.set_title(f"Chaîne K-NN: {chosen_plate.plate_text}", fontsize=9.5, fontweight="bold")
            else:
                ax3.text(0.5, 0.5, "0 caractère segmenté", ha="center", va="center", fontsize=10, color="orange")
        else:
            for ax in (ax1, ax2, ax3):
                ax.text(0.5, 0.5, "Aucune plaque détectée", ha="center", va="center", fontsize=10, color="gray")

        for c in range(cols):
            if r == 0:
                axes[r, c].set_ylabel("")
                # Keep top column banner above per-subplot title via figure text or title prefix
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])

    for c_idx, title in enumerate(col_titles):
        axes[0, c_idx].set_title(f"{title}\n{axes[0, c_idx].get_title()}", fontsize=9.5, fontweight="bold")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def save_end_to_end_grid(
    cases: list[tuple[str, np.ndarray, PipelineResult]],
    output_path: Path,
) -> Path:
    """Save a 2x4 summary grid of end-to-end vehicle plate recognition outputs."""
    if not cases:
        return output_path

    count = min(8, len(cases))
    cols = 4
    rows = int(np.ceil(count / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(18, 4.4 * rows))
    axes_flat = np.atleast_1d(axes).flatten()
    fig.suptitle("Phase 6 — Reconnaissance Complète sur Images de Test (YOLOv8n + OpenCV + HOG + K-NN)", fontsize=14, fontweight="bold")

    for idx, ax in enumerate(axes_flat):
        if idx >= count:
            ax.axis("off")
            continue
        stem, _, res = cases[idx]
        ax.imshow(cv2.cvtColor(res.annotated_image_bgr, cv2.COLOR_BGR2RGB))
        texts = [p.plate_text or f"[{p.status}]" for p in res.plates] or ["NO PLATE"]
        ax.set_title(
            f"{stem} | {', '.join(texts)}\n{res.status} ({res.timing_ms['total_ms']:.1f} ms)",
            fontsize=9.5,
        )
        ax.axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def run_phase6_validation(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Validate the complete pipeline on diverse test-split images and edge cases."""
    if config is None:
        config = load_config()

    pipeline = PlateRecognitionPipeline(config=config)
    raw_images_dir = resolve_path(config["paths"]["raw_images_dir"])
    manifest_path = resolve_path(config["paths"]["processed_dir"]) / "split_manifest.json"
    figures_dir = resolve_path(config["paths"]["figures_dir"])
    reports_dir = resolve_path(config["paths"]["reports_dir"])
    figures_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    test_items = manifest["splits"]["test"]["items"]

    # Pick up to 12 unique-dhash test images, prioritizing inclusion of multi-plate and clear single-plate images
    preferred_stems = ["Cars248", "Cars244", "Cars275", "Cars143", "Cars103", "Cars266", "Cars130", "Cars196"]
    by_stem = {it["stem"]: it for it in test_items}
    selected_stems: list[str] = []
    seen_dhashes: set[str] = set()

    for s in preferred_stems:
        if s in by_stem:
            dh = by_stem[s].get("dhash")
            if not dh or dh not in seen_dhashes:
                selected_stems.append(s)
                if dh:
                    seen_dhashes.add(dh)

    for it in test_items:
        if len(selected_stems) >= 12:
            break
        dh = it.get("dhash")
        if dh and dh in seen_dhashes:
            continue
        selected_stems.append(it["stem"])
        if dh:
            seen_dhashes.add(dh)

    # Warmup once on CPU for realistic timing
    first_img = cv2.imread(str(raw_images_dir / f"{selected_stems[0]}.png"), cv2.IMREAD_COLOR)
    if first_img is not None:
        pipeline.predict(first_img)

    cases: list[tuple[str, np.ndarray, PipelineResult]] = []
    serialized_results: list[dict[str, Any]] = []

    for stem in selected_stems:
        img_bgr = cv2.imread(str(raw_images_dir / f"{stem}.png"), cv2.IMREAD_COLOR)
        if img_bgr is None:
            continue
        res = pipeline.predict(img_bgr)
        cases.append((stem, img_bgr, res))
        serialized_results.append(_serialize_result(stem, res))

    # Edge-case check: synthetic image with no vehicle / no plate
    no_plate_img = np.full((240, 320, 3), 180, dtype=np.uint8)
    cv2.putText(no_plate_img, "SKY", (110, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (120, 120, 120), 2)
    no_plate_res = pipeline.predict(no_plate_img)
    no_plate_serialized = _serialize_result("synthetic_no_plate", no_plate_res)

    grid_cases = cases[:7] + [("synthetic_no_plate", no_plate_img, no_plate_res)]
    grid_path = save_end_to_end_grid(grid_cases, figures_dir / "pipeline_end_to_end_samples.png")

    detail_stems = ["Cars248", "Cars244", "Cars143", "Cars275"]
    detail_cases = [c for s in detail_stems for c in cases if c[0] == s]
    if len(detail_cases) < 4:
        detail_cases = cases[:4]
    detail_path = save_detail_breakdown_figure(detail_cases, figures_dir / "pipeline_detail_breakdown.png")

    # Compute timing summary across real test images
    totals = [r["timing_ms"]["total_ms"] for r in serialized_results]
    det_ms = [r["timing_ms"]["detection_ms"] for r in serialized_results]
    seg_ms = [r["timing_ms"]["segmentation_ms"] for r in serialized_results]
    rec_ms = [r["timing_ms"]["recognition_ms"] for r in serialized_results]

    mean_total = float(np.mean(totals)) if totals else 0.0
    summary = {
        "num_test_images": len(serialized_results),
        "status_breakdown": {
            st: sum(1 for r in serialized_results if r["status"] == st)
            for st in sorted({r["status"] for r in serialized_results})
        },
        "total_plates_detected": sum(r["num_plates_detected"] for r in serialized_results),
        "total_plates_recognized": sum(
            1 for r in serialized_results for p in r["plates"] if p["status"] == "recognized"
        ),
        "edge_case_no_plate": {
            "status": no_plate_serialized["status"],
            "num_plates_detected": no_plate_serialized["num_plates_detected"],
            "total_ms": no_plate_serialized["timing_ms"]["total_ms"],
        },
        "timing_summary_ms": {
            "mean_detection_ms": round(float(np.mean(det_ms)), 2) if det_ms else 0.0,
            "mean_segmentation_ms": round(float(np.mean(seg_ms)), 2) if seg_ms else 0.0,
            "mean_recognition_ms": round(float(np.mean(rec_ms)), 2) if rec_ms else 0.0,
            "mean_total_ms": round(mean_total, 2),
            "median_total_ms": round(float(np.median(totals)), 2) if totals else 0.0,
            "p95_total_ms": round(float(np.percentile(totals, 95)), 2) if totals else 0.0,
            "fps_cpu": round(1000.0 / mean_total, 2) if mean_total > 0 else 0.0,
        },
        "figures": {
            "grid": str(grid_path.relative_to(resolve_path("."))).replace("\\", "/"),
            "detail": str(detail_path.relative_to(resolve_path("."))).replace("\\", "/"),
        },
        "results": serialized_results,
    }

    with (reports_dir / "phase6_pipeline_results.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    generate_phase6_markdown_report(summary)
    return summary


def generate_phase6_markdown_report(
    summary: dict[str, Any],
    output_rel_path: str = "results/reports/phase6_pipeline_report.md",
) -> Path:
    """Generate a Markdown report backed by real Phase 6 pipeline validation results."""
    out_path = resolve_path(output_rel_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ts = summary["timing_summary_ms"]

    lines = [
        "# PlateVision AI — Rapport Phase 6 : Pipeline Complet (YOLOv8n + OpenCV + HOG + K-NN)",
        "",
        "## 1. Temps d'Exécution sur CPU (`Intel Core i5`, `Windows`)",
        "",
        f"- **Images de test évaluées** : `{summary['num_test_images']}`",
        f"- **Plaques détectées** : `{summary['total_plates_detected']}` | **Plaques reconnues** : `{summary['total_plates_recognized']}`",
        f"- **Temps moyen par étape** :",
        f"  - Détection YOLOv8n (`320 × 320`) : `{ts['mean_detection_ms']:.2f} ms`",
        f"  - Segmentation OpenCV : `{ts['mean_segmentation_ms']:.2f} ms`",
        f"  - Extraction HOG + K-NN : `{ts['mean_recognition_ms']:.2f} ms`",
        f"  - **Total pipeline complet** : moyenne **`{ts['mean_total_ms']:.2f} ms`**, médiane `{ts['median_total_ms']:.2f} ms`, P95 `{ts['p95_total_ms']:.2f} ms` (**`{ts['fps_cpu']:.2f} FPS`**)",
        f"- **Cas limite sans plaque (`synthetic_no_plate`)** : statut = `{summary['edge_case_no_plate']['status']}`, "
        f"détections = `{summary['edge_case_no_plate']['num_plates_detected']}`, temps = `{summary['edge_case_no_plate']['total_ms']:.2f} ms`",
        "",
        "## 2. Résultats Détail par Image de Test",
        "",
        "| Image | Statut | Plaques | Chaînes Reconnues (Confiance Détection) | Temps total (ms) |",
        "|---|---|---:|---|---:|",
    ]

    for r in summary["results"]:
        plate_strs = [
            f"`{p['plate_text']}` (det={p['detection_confidence']:.2f}, {p['num_characters']} car.)"
            if p["status"] == "recognized"
            else f"`[{p['status']}]` (det={p['detection_confidence']:.2f})"
            for p in r["plates"]
        ]
        lines.append(
            f"| `{r['image_id']}` | `{r['status']}` | {r['num_plates_detected']} | "
            f"{', '.join(plate_strs) or '—'} | {r['timing_ms']['total_ms']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## 3. Visualisations Générées",
            "",
            f"- `{summary['figures']['grid']}` : Vue d'ensemble sur 7 images de test + cas sans plaque.",
            f"- `{summary['figures']['detail']}` : Décomposition détaillée (image annotée, plaque extraite, contours triés, caractères 32×32 + prédiction K-NN).",
            "",
        ]
    )

    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def main() -> None:
    """Run Phase 6 pipeline either on a single image (--image) or across the multi-image test suite."""
    parser = argparse.ArgumentParser(description="PlateVision AI — Phase 6 Full Pipeline")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Relative path to config YAML.")
    parser.add_argument("--image", type=str, default=None, help="Optional single image path to run inference on.")
    parser.add_argument("--output", type=str, default="results/figures/pipeline_single_result.png", help="Output figure path for --image.")
    args = parser.parse_args()

    config = load_config(args.config)

    if args.image:
        img_path = resolve_path(args.image)
        img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise FileNotFoundError(f"Could not read image: {img_path}")
        pipeline = PlateRecognitionPipeline(config=config)
        res = pipeline.predict(img_bgr)
        out_fig = save_detail_breakdown_figure([(img_path.stem, img_bgr, res)], resolve_path(args.output))
        print(json.dumps(_serialize_result(img_path.stem, res), indent=2, ensure_ascii=False))
        print(f"Detail visualization saved to: {out_fig}")
        return

    print("[Phase 6] Running end-to-end validation across diverse test images and edge cases...")
    summary = run_phase6_validation(config)
    print(
        f"          Images: {summary['num_test_images']} | "
        f"Plates detected: {summary['total_plates_detected']} | "
        f"Plates recognized: {summary['total_plates_recognized']} | "
        f"Mean latency: {summary['timing_summary_ms']['mean_total_ms']} ms"
    )


if __name__ == "__main__":
    main()
