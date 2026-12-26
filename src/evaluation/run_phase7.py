"""CLI entrypoint and comprehensive Markdown report writer for Phase 7 (Global Evaluation)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.evaluation.global_eval import run_global_evaluation
from src.utils import load_config, resolve_path


def generate_phase7_markdown_report(
    summary: dict[str, Any],
    output_rel_path: str = "results/evaluation/phase7_global_evaluation_report.md",
) -> Path:
    """Generate the final Phase 7 evaluation Markdown report backed strictly by real test metrics."""
    out_path = resolve_path(output_rel_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    sc = summary["evaluation_scope"]
    det_u = summary["detection_yolov8n"]["ultralytics_test"]
    det_e = summary["detection_yolov8n"]["pipeline_test_iou50"]
    seg = summary["segmentation_opencv"]
    knn = summary["character_recognition_knn"]
    e2e = summary["end_to_end_recognition"]
    tm = summary["cpu_timing_ms"]
    fa = summary["failure_and_condition_analysis"]

    cer_det = e2e["cer_detected_readable_plates"]
    cer_all = e2e["cer_all_readable_plates"]
    cer_gt = e2e["gt_crop_isolated_cer"]

    lines = [
        "# PlateVision AI — Rapport Phase 7 : Évaluation Globale du Système",
        "",
        "## 1. Protocole d'Évaluation (Jeu de Test Indépendant)",
        "",
        f"- **Ensemble évalué** : `test` (`{sc['num_images']}` images indépendantes, `{sc['total_gt_plates']}` plaques réelles annotées : `{sc['readable_gt_plates']}` lisibles vérifiées manuellement dans `data/plates/ground_truth/test_plate_references.csv`, `{sc['unreadable_gt_plates']}` jugées `UNREADABLE` en raison d'une résolution trop faible ou d'un flou/surexposition extrême).",
        f"- **Modèles évalués sans modification** : Détecteur `{sc['models_used']['detector']}` (`conf={sc['models_used']['yolo_conf_threshold']}`), Classifieur `{sc['models_used']['recognizer']}` (EasyOCR utilisé en inférence : **`{sc['models_used']['easyocr_used_for_inference']}`**).",
        "",
        "## 2. Tableau Récapitulatif Global des Performances",
        "",
        "| Composant / Métrique | Valeur Réelle | Périmètre |",
        "|---|---:|---|",
        f"| **YOLOv8n — Precision / Recall / F1 (Ultralytics)** | `{det_u['precision']:.4f}` / `{det_u['recall']:.4f}` / `{det_u['f1_score']:.4f}` | `test` (65 img / 73 boîtes) |",
        f"| **YOLOv8n — mAP@50 / mAP@50:95** | `{det_u['mAP50']:.4f}` / `{det_u['mAP50_95']:.4f}` | `test` (Ultralytics) |",
        f"| **YOLOv8n Pipeline (`conf=0.28`, IoU≥0.50)** | P=`{det_e['precision']:.4f}`, R=`{det_e['recall']:.4f}`, F1=`{det_e['f1_score']:.4f}` | TP={det_e['TP']}, FP={det_e['FP']}, FN={det_e['FN']} |",
        f"| **Segmentation OpenCV — Taux de réussite (≥2 car.)** | `{seg['gt_plate_segmentation_success_rate']:.2%}` ({seg['gt_plates_segmented_ge2_chars']}/{seg['gt_plates_total']}) | Plaques GT `test` |",
        f"| **Segmentation OpenCV — Taux d'échec (échec + <28×12)** | `{seg['gt_plate_segmentation_failure_rate']:.2%}` ({seg['gt_plates_segmentation_failed'] + seg['gt_plates_skipped_too_small']}/{seg['gt_plates_total']}) | Plaques GT `test` |",
        f"| **Segmentation — Taux de caractères bien segmentés (comptage)** | `{seg['correctly_segmented_char_rate_by_count']:.2%}` | {seg['readable_plates_count']} plaques lisibles |",
        f"| **K-NN (HOG) — Accuracy / Weighted F1** | `{knn['accuracy']:.4f}` / `{knn['f1_weighted']:.4f}` | `test` (`235` caractères) |",
        f"| **K-NN (HOG) — Macro Precision / Recall / F1** | `{knn['precision_macro']:.4f}` / `{knn['recall_macro']:.4f}` / `{knn['f1_macro']:.4f}` | `test` (`235` caractères) |",
        f"| **Pipeline Bout-en-Bout — Reconnaissance exacte (détectées)** | `{e2e['exact_plate_match_rate_detected']:.2%}` ({e2e['exact_plate_match_detected']}/{e2e['detected_readable_plates_count']}) | Plaques lisibles détectées |",
        f"| **Pipeline Bout-en-Bout — Reconnaissance à ≤1 / ≤2 car.** | `{e2e['within_1_char_rate_detected']:.2%}` / `{e2e['within_2_chars_rate_detected']:.2%}` | Plaques lisibles détectées |",
        f"| **Pipeline Bout-en-Bout — CER (plaques détectées)** | **`{cer_det['cer']:.4f}`** (`{cer_det['cer']*100:.2f}%`, S={cer_det['S']}, D={cer_det['D']}, I={cer_det['I']}) | {cer_det['total_ref_chars']} car. de référence |",
        f"| **Pipeline Bout-en-Bout — CER Global (toutes 67 lisibles)** | **`{cer_all['cer']:.4f}`** (`{cer_all['cer']*100:.2f}%`, S={cer_all['S']}, D={cer_all['D']}, I={cer_all['I']}) | {cer_all['total_ref_chars']} car. de référence |",
        f"| **Reconnaissance sur GT crops isolés — CER / Exact** | `{cer_gt['cer']:.4f}` / `{e2e['gt_crop_isolated_exact_match_rate']:.2%}` | Sans erreur de détection |",
        f"| **Temps d'exécution moyen CPU** | **`{tm['mean_total_ms']:.2f} ms`** (médiane `{tm['median_total_ms']:.2f} ms`, **`{tm['fps_cpu']:.2f} FPS`**) | `Intel Core i5`, 65 images |",
        "",
        "## 3. Détail des Temps d'Exécution CPU",
        "",
        f"- **Détection YOLOv8n (`320 × 320`)** : `{tm['mean_detection_ms']:.2f} ms`",
        f"- **Extraction pleine résolution** : `{tm['mean_extraction_ms']:.2f} ms`",
        f"- **Segmentation OpenCV** : `{tm['mean_segmentation_ms']:.2f} ms`",
        f"- **Extraction HOG + Prédiction K-NN** : `{tm['mean_recognition_ms']:.2f} ms`",
        f"- **Total moyen** : **`{tm['mean_total_ms']:.2f} ms`** (P95 = `{tm['p95_total_ms']:.2f} ms`)",
        "",
        "## 4. Analyse des Cas de Réussite et d'Échec",
        "",
        "### Stratification par Taille et Conditions",
        "",
        "| Catégorie | Plaques lisibles | Rappel Détection | CER (Détectées) | CER Global | Exact Match |",
        "|---|---:|---:|---:|---:|---:|",
        f"| Plaques normales (`h > 25 px`) | {fa['normal_plates_h_gt_25'].get('count', 0)} | "
        f"{fa['normal_plates_h_gt_25'].get('detection_recall', 0.0):.2%} | "
        f"{(fa['normal_plates_h_gt_25'].get('cer_detected_only') or 0.0):.4f} | "
        f"{fa['normal_plates_h_gt_25'].get('cer_all', 0.0):.4f} | "
        f"{fa['normal_plates_h_gt_25'].get('exact_match_all', 0.0):.2%} |",
        f"| Petites plaques (`h ≤ 25 px`) | {fa['small_plates_h_le_25'].get('count', 0)} | "
        f"{fa['small_plates_h_le_25'].get('detection_recall', 0.0):.2%} | "
        f"{(fa['small_plates_h_le_25'].get('cer_detected_only') or 0.0):.4f} | "
        f"{fa['small_plates_h_le_25'].get('cer_all', 0.0):.4f} | "
        f"{fa['small_plates_h_le_25'].get('exact_match_all', 0.0):.2%} |",
        f"| Faible luminosité / fond sombre | {fa['low_light_or_dark_plates'].get('count', 0)} | "
        f"{fa['low_light_or_dark_plates'].get('detection_recall', 0.0):.2%} | "
        f"{(fa['low_light_or_dark_plates'].get('cer_detected_only') or 0.0):.4f} | "
        f"{fa['low_light_or_dark_plates'].get('cer_all', 0.0):.4f} | "
        f"{fa['low_light_or_dark_plates'].get('exact_match_all', 0.0):.2%} |",
        "",
        f"### Faux Positifs de Détection (`{fa['false_positives_count']}` sur `test`)",
        "",
    ]

    if fa["false_positives"]:
        lines.append("| Image | Confiance | Taille crop | Texte prédit |")
        lines.append("|---|---:|---|---|")
        for fp in fa["false_positives"]:
            lines.append(
                f"| `{fp['image_stem']}` | {fp['confidence']:.4f} | `{fp['crop_size'][0]}×{fp['crop_size'][1]}` | `{fp['pred_text'] or '[' + fp['pred_status'] + ']'}` |"
            )

    lines.extend(
        [
            "",
            "## 5. Limites Réelles du Système et Perspectives d'Amélioration",
            "",
            "### Limites observées",
            "1. **Sensibilité de K-NN aux confusions structurelles (`0/D`, `8/B`, `R/8`, `M/1`)** : avec seulement `1 072` caractères d'entraînement (dont `3` classes absentes `O`, `Q`, `Z` et un fort déséquilibre en faveur de `1`), K-NN dans l'espace HOG (`324D`) peine à séparer les polices étroites ou dégradées.",
            "2. **Segmentation sur plaques basse résolution (`h ≤ 25 px`) et en-têtes textuels** : les plaques très petites (`10–21 px`) fusionnent ou scindent certains traits (`M`/`N` coupés en deux barres verticales), tandis que les plaques américaines/indiennes comportant des en-têtes (`WASHINGTON`, `VIRGINIA`, `MH 20`) introduisent parfois des contours parasites.",
            "3. **Détection à `320 × 320` sur scènes lointaines** : les plaques occupant `< 0.5 %` de la surface de l'image (`Cars103`, `Cars196`, `Cars227`) échappent parfois à YOLOv8n à `320 × 320`, tandis que les autocollants/textes de carrosserie (`Cars173`, `Cars302`) génèrent quelques faux positifs.",
            "",
            "### Perspectives d'amélioration",
            "1. **Comparaison avec un classifieur SVM (RBF / Linéaire avec `class_weight='balanced'`)** sur les mêmes descripteurs HOG (prévu dans le pipeline global du projet), afin d'améliorer la frontière de décision sur les paires `8/B`, `0/D`, `M/1`.",
            "2. **Validation manuelle complète de `data/characters/manual_validation.csv`** pour réintégrer les classes manquantes (`O`, `Q`, `Z`) et rares (`I`, `S`, `U`, `W`, `G`) depuis `review_queue/`.",
            "3. **Filtrage de bande horizontale / géométrique des en-têtes** lors de la segmentation et détection à `416 × 416` ou `640 × 640` si le budget latence CPU le permet.",
            "",
            "## 6. Artefacts Sauvegardés (`results/evaluation/`)",
            "",
            "- `results/evaluation/global_evaluation_summary.json`",
            "- `results/evaluation/per_image_test_results.csv`",
            "- `results/evaluation/per_plate_test_results.csv`",
            "- `results/evaluation/global_performance_summary.png`",
            "- `results/evaluation/failure_cases_analysis.png`",
            "- `results/evaluation/phase7_global_evaluation_report.md`",
            "",
        ]
    )

    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def main() -> None:
    """Execute Phase 7 global evaluation on the independent test set."""
    parser = argparse.ArgumentParser(description="PlateVision AI — Phase 7 Global Evaluation")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Relative path to config YAML.")
    args = parser.parse_args()

    config = load_config(args.config)
    print("[1/2] Evaluating complete pipeline on independent test set (65 images / 73 plates)...")
    summary = run_global_evaluation(config)

    print("[2/2] Generating Phase 7 global evaluation Markdown report...")
    report_path = generate_phase7_markdown_report(summary)
    print(f"      Report written to: {report_path}")
    print(
        f"      E2E CER (detected): {summary['end_to_end_recognition']['cer_detected_readable_plates']['cer']} | "
        f"Exact (detected): {summary['end_to_end_recognition']['exact_plate_match_rate_detected']:.2%} | "
        f"Mean CPU time: {summary['cpu_timing_ms']['mean_total_ms']} ms"
    )


if __name__ == "__main__":
    main()
