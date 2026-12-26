"""Markdown report generator backed strictly by real Phase 1 exploration and validation JSON outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.utils import resolve_path


def generate_phase1_markdown_report(
    explore_stats: dict[str, Any],
    validation_summary: dict[str, Any],
    output_rel_path: str = "results/reports/phase1_exploration_report.md",
) -> Path:
    """Generate a comprehensive Phase 1 exploration & validation markdown report."""
    out_path = resolve_path(output_rel_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    counts = explore_stats["counts"]
    img_stats = explore_stats["image_statistics"]
    box_stats = explore_stats["plate_bbox_statistics"]
    dup = explore_stats["duplicate_analysis"]
    splits = validation_summary["splits"]
    pcts = validation_summary["split_percentages"]
    leak = validation_summary["leakage_check"]

    lines = [
        "# PlateVision AI — Rapport d'Exploration et de Préparation des Données (Phase 1)",
        "",
        "## 1. Structure et Inventaire du Dataset Brut",
        "",
        f"- **Répertoire brut** : `{explore_stats['raw_directory']}`",
        f"- **Sous-dossiers détectés** : {', '.join(f'`{d}`' for d in explore_stats['subdirectories']) or 'Aucun'}",
        f"- **Formats de fichiers** : "
        + ", ".join(f"`{ext}` ({cnt})" for ext, cnt in explore_stats["file_extensions"].items()),
        f"- **Nombre total d'images** : {counts['total_images']}",
        f"- **Nombre total d'annotations** : {counts['total_annotations']}",
        f"- **Paires image-annotation correspondantes** : {counts['matched_pairs']}",
        f"- **Paires valides et lisibles** : {counts['valid_readable_pairs']}",
        f"- **Annotations manquantes** : {counts['missing_annotations_count']}",
        f"- **Images manquantes** : {counts['missing_images_count']}",
        f"- **Images corrompues** : {counts['corrupted_images_count']}",
        f"- **Annotations corrompues** : {counts['corrupted_annotations_count']}",
        f"- **Annotations vides (0 objet)** : {counts['empty_annotations_count']}",
        f"- **Bounding boxes hors limites** : {counts['out_of_bounds_boxes_count']}",
        f"- **Bounding boxes invalides (`xmax <= xmin` ou `ymax <= ymin`)** : {counts['invalid_boxes_count']}",
        f"- **Incohérences dimensions XML vs image réelle** : {counts['xml_image_size_mismatches_count']}",
        f"- **Nombre total de plaques annotées** : {counts['total_bounding_boxes']}",
        "",
        "### Classes et Annotations des Caractères",
        "",
        "- **Distribution des classes** : "
        + ", ".join(f"`{k}` ({v})" for k, v in explore_stats["classes"].items()),
        f"- **Canaux des images** : "
        + ", ".join(f"{k} canaux ({v} images)" for k, v in explore_stats["image_channels"].items()),
        f"- **Balises XML observées** : {', '.join(f'`<{t}>`' for t in explore_stats['xml_tags_observed'])}",
        f"- **Présence d'annotations de caractères** : **{'Oui' if explore_stats['has_character_annotations'] else 'Non'}** — {explore_stats['character_annotation_evidence']}",
        "",
        "### Analyse des Doublons (Prévention des Fuites de Données)",
        "",
        f"- **Groupes de doublons exacts (MD5)** : {dup['exact_md5_duplicate_groups_count']}",
        f"- **Groupes de quasi-doublons perceptuels (dHash)** : {dup['perceptual_dhash_duplicate_groups_count']}",
        "",
        "## 2. Statistiques Réelles des Dimensions (Images & Plaques)",
        "",
        "| Métrique | Min | P25 | Médiane | Moyenne | P75 | Max | Écart-type |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    metric_rows = [
        ("Largeur image (px)", img_stats["width_px"]),
        ("Hauteur image (px)", img_stats["height_px"]),
        ("Ratio aspect image (W/H)", img_stats["aspect_ratio"]),
        ("Plaques par image", box_stats["plates_per_image"]),
        ("Largeur plaque (px)", box_stats["width_px"]),
        ("Hauteur plaque (px)", box_stats["height_px"]),
        ("Surface plaque (px²)", box_stats["area_px2"]),
        ("Surface relative plaque (ratio)", box_stats["relative_area"]),
        ("Ratio aspect plaque (W/H)", box_stats["aspect_ratio"]),
    ]

    for label, s in metric_rows:
        if s.get("count", 0) == 0:
            continue
        lines.append(
            f"| {label} | {s['min']:.4f} | {s['p25']:.4f} | {s['median']:.4f} | "
            f"{s['mean']:.4f} | {s['p75']:.4f} | {s['max']:.4f} | {s['std']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 3. Préparation des Données & Format YOLO",
            "",
            f"- **Fichier de configuration YOLO** : `{validation_summary['data_yaml_path']}`",
            f"- **Dimensions cibles (letterboxing avec conservation des proportions)** : `320 × 320`",
            f"- **Total d'images préparées** : {validation_summary['total_images_prepared']}",
            "",
            "| Ensemble | Images | % | Labels | Boîtes | Erreur max roundtrip (px) | Images invalides | Labels invalides |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )

    for sname in ("train", "val", "test"):
        sp = splits[sname]
        lines.append(
            f"| `{sname}` | {sp['images_count']} | {pcts[sname]:.2f}% | {sp['labels_count']} | "
            f"{sp['total_boxes']} | {sp['max_roundtrip_pixel_error']:.6f} | "
            f"{sp['bad_image_dimensions']} | {sp['bad_labels']} |"
        )

    lines.extend(
        [
            "",
            "## 4. Validation de Cohérence et Absence de Fuite de Données",
            "",
            f"- **Statut global de validation** : **{validation_summary['status']}**",
            "- **Vérification inter-ensembles** :",
        ]
    )

    for pair_key, ov in leak.items():
        lines.append(
            f"  - `{pair_key}` : chevauchement stems = {ov['stem_overlap']}, "
            f"MD5 = {ov['md5_overlap']}, dHash = {ov['dhash_overlap']}"
        )

    lines.extend(
        [
            "",
            "## 5. Visualisations Générées",
            "",
            "- `results/figures/dataset_distributions.png` : Distributions des dimensions des images et des bounding boxes.",
            "- `results/figures/sample_ground_truth_boxes.png` : Exemples d'images brutes avec leurs bounding boxes réelles.",
            "- `results/figures/preprocessing_comparison.png` : Comparaison avant/après (image brute, letterbox 320×320 + bbox adaptée, ouverture, fermeture, ouverture+fermeture).",
            "- `results/figures/yolo_validation_samples.png` : Relecture depuis disque des images et labels YOLO normalisés.",
            "",
        ]
    )

    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path
