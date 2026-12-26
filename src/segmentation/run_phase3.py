"""CLI entrypoint, validation, and Markdown report generator for Phase 3 (character segmentation & labeling)."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import cv2

from src.segmentation.char_labeler import (
    VALID_CLASSES,
    apply_manual_validation,
    run_segmentation_and_labeling,
)
from src.utils import load_config, resolve_path


def validate_character_dataset(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Validate 32x32 dimensions, valid A-Z/0-9 class folders, and zero split leakage in data/characters/."""
    if config is None:
        config = load_config()

    chars_root = resolve_path(config["paths"]["characters_dir"])
    reports_dir = resolve_path(config["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    target_w, target_h = (
        int(config["segmentation"]["char_target_size"][0]),
        int(config["segmentation"]["char_target_size"][1]),
    )

    errors: list[str] = []
    split_counts: dict[str, int] = {}
    split_classes: dict[str, set[str]] = {}

    for split_name in ("train", "val", "test"):
        split_dir = chars_root / split_name
        count = 0
        classes_here: set[str] = set()
        if split_dir.exists():
            for cls_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
                if cls_dir.name not in VALID_CLASSES:
                    errors.append(f"{split_name}: invalid class directory '{cls_dir.name}'")
                    continue
                imgs = sorted(cls_dir.glob("*.png"))
                if imgs:
                    classes_here.add(cls_dir.name)
                for img_path in imgs:
                    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
                    if img is None or img.shape != (target_h, target_w):
                        errors.append(
                            f"{split_name}/{cls_dir.name}/{img_path.name}: unexpected shape {None if img is None else img.shape}"
                        )
                    else:
                        count += 1
        split_counts[split_name] = count
        split_classes[split_name] = classes_here

    # Verify zero plate_stem overlap across splits from manual_validation.csv
    csv_path = resolve_path(config["character_labeling"]["manual_validation_csv"])
    stems_by_split: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    if csv_path.exists():
        with csv_path.open("r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                stems_by_split[row["split"]].add(row["plate_stem"])

    leakage = {
        "train_vs_val": len(stems_by_split["train"] & stems_by_split["val"]),
        "train_vs_test": len(stems_by_split["train"] & stems_by_split["test"]),
        "val_vs_test": len(stems_by_split["val"] & stems_by_split["test"]),
    }
    for pair, ov in leakage.items():
        if ov > 0:
            errors.append(f"Plate stem leakage in {pair}: {ov} shared stems")

    report = {
        "status": "PASSED" if not errors else "FAILED",
        "target_char_size": [target_w, target_h],
        "accepted_counts_by_split": split_counts,
        "total_accepted_characters": sum(split_counts.values()),
        "unique_classes_by_split": {k: len(v) for k, v in split_classes.items()},
        "plate_stem_leakage": leakage,
        "errors": errors,
    }
    with (reports_dir / "phase3_validation_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    return report


def generate_phase3_markdown_report(
    seg_summary: dict[str, Any],
    val_report: dict[str, Any],
    output_rel_path: str = "results/reports/phase3_segmentation_report.md",
) -> Path:
    """Generate a Markdown report backed by real Phase 3 segmentation, labeling, and validation outputs."""
    out_path = resolve_path(output_rel_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    st = seg_summary["status_counts"]
    sp = seg_summary["splits"]

    lines = [
        "# PlateVision AI — Rapport Phase 3 : Segmentation & Étiquetage des Caractères",
        "",
        "## 1. Prétraitement & Segmentation OpenCV",
        "",
        f"- **Source des plaques** : `data/plates/{seg_summary['source_plates']}/` (résolution originale préservée)",
        f"- **Filtre plaques trop petites** : largeur < `{seg_summary['plate_filters']['min_plate_width']} px` "
        f"ou hauteur < `{seg_summary['plate_filters']['min_plate_height']} px`",
        f"- **Plaques en entrée** : `{seg_summary['total_plates_input']}` "
        f"(lisibles : `{seg_summary['total_readable_plates']}`, ignorées car trop petites : `{seg_summary['total_skipped_tiny_plates']}`)",
        f"- **Taille normalisée des caractères** : `{seg_summary['char_target_size'][0]} × {seg_summary['char_target_size'][1]}` (proportions conservées)",
        f"- **Polarités détectées** : " + ", ".join(f"`{k}` ({v})" for k, v in seg_summary["polarity_counts"].items()),
        f"- **Méthodes de binarisation retenues** : " + ", ".join(f"`{k}` ({v})" for k, v in seg_summary["binarization_method_counts"].items()),
        "",
        "## 2. Étiquetage Assisté par EasyOCR & Audit des Incertitudes",
        "",
        f"- **Total de caractères segmentés** : `{seg_summary['total_segmented_characters']}`",
        f"- **Acceptés automatiquement** (`data/characters/{{train,val,test}}/`) : `{st.get('accepted', 0)}`",
        f"- **Incertains à valider manuellement** (`needs_review`) : `{st.get('needs_review', 0)}`",
        f"- **Rejetés (bruit / non alphanumérique)** (`rejected`) : `{st.get('rejected', 0)}`",
        f"- **Manifeste de validation manuelle** : `{seg_summary['manual_validation_csv']}`",
        f"- **File d'images à vérifier** : `{seg_summary['review_queue_dir']}`",
        "",
        "### Répartition par Ensemble (`train` / `val` / `test`)",
        "",
        "| Ensemble | Plaques totales | Plaques lisibles | Ignorées (trop petites) | Caractères segmentés | Caractères acceptés |",
        "|---|---:|---:|---:|---:|---:|",
    ]

    for sname in ("train", "val", "test"):
        r = sp[sname]
        lines.append(
            f"| `{sname}` | {r['total_plates']} | {r['readable_plates']} | "
            f"{r['skipped_tiny_plates']} | {r['segmented_characters']} | {r['accepted_characters']} |"
        )

    lines.extend(
        [
            "",
            "## 3. Classes & Validation de Cohérence",
            "",
            f"- **Statut de validation** : **{val_report['status']}**",
            f"- **Classes présentes (`0-9`, `A-Z`)** : `{seg_summary['classes_present_count']} / 36`",
            f"- **Classes absentes** : {', '.join(f'`{c}`' for c in seg_summary['missing_classes']) or 'Aucune'}",
            f"- **Vérification anti-fuite (plate_stem entre splits)** : `train_vs_val={val_report['plate_stem_leakage']['train_vs_val']}`, "
            f"`train_vs_test={val_report['plate_stem_leakage']['train_vs_test']}`, `val_vs_test={val_report['plate_stem_leakage']['val_vs_test']}`",
            "",
            "## 4. Visualisations Générées",
            "",
            "- `results/figures/segmentation_steps_samples.png` : Étapes OpenCV (originale, gris+débruitage, binarisation+morphologie, contours triés, caractères 32×32 + EasyOCR).",
            "- `results/figures/character_class_distribution.png` : Distribution des classes `0-9` / `A-Z` par split et statut d'audit EasyOCR.",
            "- `results/figures/uncertain_characters_review.png` : Échantillons incertains extraits pour validation manuelle.",
            "",
        ]
    )

    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def main() -> None:
    """Execute Phase 3 segmentation, EasyOCR labeling, validation, and report generation."""
    parser = argparse.ArgumentParser(description="PlateVision AI — Phase 3 Pipeline (Segmentation & Labeling)")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Relative path to config YAML.")
    parser.add_argument("--apply-validation", action="store_true", help="Apply manual_validation.csv corrections.")
    parser.add_argument("--validate-only", action="store_true", help="Run dataset validation only.")
    args = parser.parse_args()

    config = load_config(args.config)

    if args.apply_validation:
        res = apply_manual_validation(config)
        val_report = validate_character_dataset(config)
        print("Manual validation applied:", res)
        print("Validation status:", val_report["status"])
        return

    if args.validate_only:
        val_report = validate_character_dataset(config)
        print(json.dumps(val_report, indent=2))
        return

    print("[1/3] Segmenting plates with OpenCV and labeling characters with EasyOCR...")
    seg_summary = run_segmentation_and_labeling(config)
    print(f"      Segmented {seg_summary['total_segmented_characters']} chars | Status: {seg_summary['status_counts']}")

    print("[2/3] Validating 32x32 character dataset and split isolation...")
    val_report = validate_character_dataset(config)
    print(f"      Validation status: {val_report['status']}")

    print("[3/3] Generating Phase 3 Markdown report...")
    report_path = generate_phase3_markdown_report(seg_summary, val_report)
    print(f"      Report written to: {report_path}")


if __name__ == "__main__":
    main()
