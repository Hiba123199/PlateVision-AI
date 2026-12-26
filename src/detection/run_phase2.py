"""CLI entrypoint and report writer for Phase 2 (YOLOv8n training, evaluation, plate extraction)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.detection.detector import generate_detection_samples
from src.detection.plate_extractor import extract_plates
from src.detection.train_yolo import train_yolov8
from src.evaluation.detection_eval import evaluate_yolov8
from src.utils import load_config, resolve_path


def generate_phase2_markdown_report(
    train_summary: dict[str, Any],
    eval_summary: dict[str, Any],
    extract_summary: dict[str, Any],
    smoke_summary: dict[str, Any] | None = None,
    output_rel_path: str = "results/reports/phase2_detection_report.md",
) -> Path:
    """Generate a Markdown report backed by real Phase 2 training, evaluation, and extraction metrics."""
    out_path = resolve_path(output_rel_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    val_m = eval_summary["ultralytics_eval"]["val"]
    test_m = eval_summary["ultralytics_eval"]["test"]
    e2e = eval_summary["end_to_end_test_eval"]
    lat = e2e["inference_latency_ms"]
    cm = e2e["confusion_counts"]

    lines = [
        "# PlateVision AI — Rapport Phase 2 : Détection des Plaques (YOLOv8-nano)",
        "",
        "## 1. Configuration et Optimisation CPU (Windows, Intel Core i5)",
        "",
        f"- **Modèle de base (Transfer Learning)** : `{train_summary['model_variant']}`",
        f"- **Résolution d'entrée** : `{train_summary['imgsz']} × {train_summary['imgsz']}`",
        f"- **Batch size** : `{train_summary['batch']}`",
        f"- **Époques** : `{train_summary['epochs_completed']} / {train_summary['max_epochs']}` "
        f"(Early Stopping patience=`{train_summary['early_stopping_patience']}`, déclenché : **{'Oui' if train_summary['early_stopped'] else 'Non'}**)",
        f"- **Optimisations CPU** : `device={train_summary['device']}`, `workers={train_summary['workers']}`, `cache={train_summary['cache']}`, `amp=False`",
        f"- **Durée totale d'entraînement** : `{train_summary['training_time_sec']:.2f} s` (`{train_summary['sec_per_epoch']:.2f} s/époque`)",
        f"- **Meilleur modèle exporté** : `{train_summary['exported_best_pt']}`",
        "",
    ]

    if smoke_summary:
        lines.extend(
            [
                "### Test rapide préalable (3 époques)",
                "",
                f"- Durée : `{smoke_summary['training_time_sec']:.2f} s` (`{smoke_summary['sec_per_epoch']:.2f} s/époque`), "
                f"checkpoint : `{smoke_summary['run_best_pt']}`",
                "",
            ]
        )

    lines.extend(
        [
            "## 2. Performances de Détection (Validation & Test)",
            "",
            "| Ensemble | Precision | Recall | F1-score | mAP@50 | mAP@50:95 |",
            "|---|---:|---:|---:|---:|---:|",
            f"| `val` (Ultralytics) | {val_m['precision']:.4f} | {val_m['recall']:.4f} | {val_m['f1_score']:.4f} | {val_m['mAP50']:.4f} | {val_m['mAP50_95']:.4f} |",
            f"| `test` (Ultralytics) | {test_m['precision']:.4f} | {test_m['recall']:.4f} | {test_m['f1_score']:.4f} | {test_m['mAP50']:.4f} | {test_m['mAP50_95']:.4f} |",
            f"| `test` (Pipeline `PlateDetector`, conf≥{e2e['conf_threshold']:.2f}, IoU≥{e2e['iou_match_threshold']:.2f}) | "
            f"{e2e['precision']:.4f} | {e2e['recall']:.4f} | {e2e['f1_score']:.4f} | — | — |",
            "",
            f"- **Matrice de confusion (`test`, IoU≥0.50)** : TP = `{cm['TP']}`, FP = `{cm['FP']}`, FN = `{cm['FN']}` "
            f"(sur `{e2e['total_ground_truth_plates']}` plaques réelles dans `{e2e['num_images']}` images)",
            f"- **Temps d'inférence CPU (`PlateDetector`, {e2e['num_images']} images test)** : "
            f"moyenne = `{lat['mean']:.2f} ms`, médiane = `{lat['median']:.2f} ms`, P95 = `{lat['p95']:.2f} ms` (**{e2e['fps_cpu']:.2f} FPS**)",
            "",
            "## 3. Extraction des Plaques en Résolution Originale",
            "",
            "| Source | Répertoire | Train | Val | Test | Total |",
            "|---|---|---:|---:|---:|---:|",
            f"| Détections YOLOv8n | `{extract_summary['predicted']['output_dir']}` | "
            f"{extract_summary['predicted']['by_split']['train']} | "
            f"{extract_summary['predicted']['by_split']['val']} | "
            f"{extract_summary['predicted']['by_split']['test']} | "
            f"{extract_summary['predicted']['total_extracted_plates']} |",
            f"| Annotations réelles (XML) | `{extract_summary['ground_truth']['output_dir']}` | "
            f"{extract_summary['ground_truth']['by_split']['train']} | "
            f"{extract_summary['ground_truth']['by_split']['val']} | "
            f"{extract_summary['ground_truth']['by_split']['test']} | "
            f"{extract_summary['ground_truth']['total_extracted_plates']} |",
            "",
            "## 4. Visualisations Générées",
            "",
            "- `results/figures/yolov8_learning_curves.png` : Courbes de pertes et métriques (Precision, Recall, F1, mAP@50, mAP@50:95).",
            "- `results/figures/yolov8_confusion_matrix.png` : Matrice de confusion sur le jeu de test.",
            "- `results/figures/detection_samples.png` : Détections avec bounding boxes et scores de confiance sur des images de test.",
            "- `results/figures/extracted_plates_samples.png` : Comparaison des plaques extraites en pleine résolution (GT vs YOLOv8n).",
            "",
        ]
    )

    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def main() -> None:
    """Execute Phase 2 workflow: smoke test or full training, evaluation, visualization, and extraction."""
    parser = argparse.ArgumentParser(description="PlateVision AI — Phase 2 Pipeline (YOLOv8-nano)")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Relative path to config YAML.")
    parser.add_argument("--smoke-test", action="store_true", help="Run only the 3-epoch CPU smoke test.")
    parser.add_argument("--skip-train", action="store_true", help="Skip training and evaluate/extract with models/best.pt.")
    args = parser.parse_args()

    config = load_config(args.config)

    if args.smoke_test:
        print("[Smoke Test] Running 3-epoch YOLOv8n CPU benchmark...")
        smoke = train_yolov8(config=config, smoke_test=True)
        print(json.dumps(smoke, indent=2))
        return

    reports_dir = resolve_path(config["paths"]["reports_dir"])
    smoke_path = reports_dir / "yolo_smoke_test_summary.json"
    smoke_summary = json.loads(smoke_path.read_text(encoding="utf-8")) if smoke_path.exists() else None

    if not args.skip_train:
        print("[1/4] Training YOLOv8-nano (320x320, max 50 epochs, batch=8, Early Stopping)...")
        train_summary = train_yolov8(config=config, smoke_test=False)
    else:
        train_summary = json.loads((reports_dir / "yolo_training_summary.json").read_text(encoding="utf-8"))

    print("[2/4] Evaluating models/best.pt on val and test splits + CPU latency...")
    eval_summary = evaluate_yolov8(config=config)

    print("[3/4] Generating sample detection visualizations and extracting full-resolution plates...")
    generate_detection_samples(config=config, split="test", num_samples=9)
    extract_summary = extract_plates(config=config, extract_predicted=True, extract_ground_truth=True)

    print("[4/4] Writing Phase 2 Markdown report...")
    report_path = generate_phase2_markdown_report(
        train_summary=train_summary,
        eval_summary=eval_summary,
        extract_summary=extract_summary,
        smoke_summary=smoke_summary,
    )
    print(f"Phase 2 complete. Report written to: {report_path}")


if __name__ == "__main__":
    main()
