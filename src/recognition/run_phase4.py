"""CLI entrypoint, .npz validation, and Markdown report generator for Phase 4 (HOG extraction)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.recognition.hog_features import audit_and_extract_hog_dataset
from src.utils import load_config, resolve_path


def validate_hog_npz(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Reload saved .npz feature dataset from disk and verify shapes, dtypes, and label consistency."""
    if config is None:
        config = load_config()

    npz_path = resolve_path(config["hog"]["features_output_npz"])
    if not npz_path.exists():
        raise FileNotFoundError(f"HOG .npz file not found: {npz_path}")

    errors: list[str] = []
    with np.load(npz_path, allow_pickle=False) as data:
        classes = data["classes"].tolist()
        dims: set[int] = set()
        split_summary: dict[str, Any] = {}

        for split_name in ("train", "val", "test"):
            X = data[f"X_{split_name}"]
            y = data[f"y_{split_name}"]
            y_labels = data[f"y_{split_name}_labels"]
            paths = data[f"paths_{split_name}"]

            if X.ndim != 2:
                errors.append(f"X_{split_name} must be 2D, got {X.shape}")
            if not (X.shape[0] == y.shape[0] == y_labels.shape[0] == paths.shape[0]):
                errors.append(f"Sample count mismatch in {split_name}")
            if not np.all(np.isfinite(X)):
                errors.append(f"Non-finite values in X_{split_name}")
            if int(y.min()) < 0 or int(y.max()) >= len(classes):
                errors.append(f"Class indices out of range in y_{split_name}")
            else:
                reconstructed = [classes[i] for i in y.tolist()]
                if reconstructed != y_labels.tolist():
                    errors.append(f"Label index/string mismatch in {split_name}")

            dims.add(int(X.shape[1]))
            split_summary[split_name] = {
                "X_shape": list(X.shape),
                "y_shape": list(y.shape),
                "dtype": str(X.dtype),
            }

        if len(dims) != 1:
            errors.append(f"Feature dimension mismatch across splits: {dims}")

    report = {
        "status": "PASSED" if not errors else "FAILED",
        "npz_path": str(config["hog"]["features_output_npz"]),
        "feature_dimension": next(iter(dims)) if len(dims) == 1 else None,
        "num_classes": len(classes),
        "splits": split_summary,
        "errors": errors,
    }

    reports_dir = resolve_path(config["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    with (reports_dir / "phase4_validation_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    return report


def generate_phase4_markdown_report(
    hog_summary: dict[str, Any],
    val_report: dict[str, Any],
    output_rel_path: str = "results/reports/phase4_hog_report.md",
) -> Path:
    """Generate a Markdown report backed by real Phase 4 HOG extraction and validation outputs."""
    out_path = resolve_path(output_rel_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    hp = hog_summary["hog_parameters"]
    cb = hog_summary["class_balance"]
    sp = hog_summary["splits"]

    lines = [
        "# PlateVision AI — Rapport Phase 4 : Extraction des Caractéristiques HOG",
        "",
        "## 1. Configuration & Descripteur HOG",
        "",
        f"- **Dimensions normalisées en entrée** : `{hp['image_size'][0]} × {hp['image_size'][1]}` pixels (niveaux de gris)",
        f"- **Orientations** : `{hp['orientations']}` | **Cellules** : `{hp['pixels_per_cell']}` px | **Blocs** : `{hp['cells_per_block']}` cellules",
        f"- **Normalisation des blocs** : `{hp['block_norm']}` | **`transform_sqrt`** : `{hp['transform_sqrt']}`",
        f"- **Dimension du vecteur HOG** : **`{hog_summary['feature_dimension']}`** caractéristiques (`float32`)",
        f"- **Fichier exporté** : `{hog_summary['features_npz_path']}` (`{hog_summary['npz_file_size_kb']:.2f} Ko`)",
        "",
        "## 2. Dimensions des Matrices `X` et Vecteurs `y`",
        "",
        "| Ensemble | Shape `X` | Shape `y` | Dtype | Classes présentes | Norme L2 moyenne ± std |",
        "|---|---|---|---|---:|---:|",
    ]

    for sname in ("train", "val", "test"):
        r = sp[sname]
        lines.append(
            f"| `{sname}` | `{tuple(r['X_shape'])}` | `{tuple(r['y_shape'])}` | `{r['dtype']}` | "
            f"{r['unique_classes']} | {r['mean_l2_norm']:.4f} ± {r['std_l2_norm']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 3. Qualité des Caractères & Équilibre des Classes",
            "",
            f"- **Total d'échantillons valides extraits** : `{hog_summary['total_samples']}`",
            f"- **Anomalies détectées lors de l'audit** : `{hog_summary['quality_issues_count']}`",
            f"- **Classes présentes (`0-9`, `A-Z`)** : `{hog_summary['num_classes_present']} / 36`",
            f"- **Effectifs en `train`** : min = `{cb['train_min_count']}`, médiane = `{cb['train_median_count']}`, "
            f"max = `{cb['train_max_count']}` (ratio de déséquilibre = `{cb['train_imbalance_ratio']}×`)",
            f"- **Classes rares en `train` (< 5 échantillons)** : {', '.join(f'`{c}`' for c in cb['rare_train_classes_lt_5']) or 'Aucune'}",
            f"- **Classes absentes de `val`** : {', '.join(f'`{c}`' for c in cb['classes_missing_in_val']) or 'Aucune'}",
            f"- **Classes absentes de `test`** : {', '.join(f'`{c}`' for c in cb['classes_missing_in_test']) or 'Aucune'}",
            "",
            "## 4. Validation du Fichier `.npz`",
            "",
            f"- **Statut de validation** : **{val_report['status']}**",
            f"- **Erreurs** : `{len(val_report['errors'])}`",
            "",
            "## 5. Visualisations Générées",
            "",
            "- `results/figures/hog_descriptors_samples.png` : Images 32×32 et représentations visuelles des gradients HOG.",
            "- `results/figures/hog_dataset_analysis.png` : Équilibre des classes par split et distribution des normes L2.",
            "",
        ]
    )

    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def main() -> None:
    """Run Phase 4 HOG extraction, validation, and report generation."""
    parser = argparse.ArgumentParser(description="PlateVision AI — Phase 4 Pipeline (HOG Feature Extraction)")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Relative path to config YAML.")
    parser.add_argument("--validate-only", action="store_true", help="Validate existing .npz file only.")
    args = parser.parse_args()

    config = load_config(args.config)

    if args.validate_only:
        val_report = validate_hog_npz(config)
        print(json.dumps(val_report, indent=2))
        return

    print("[1/3] Auditing character images and extracting HOG features...")
    hog_summary = audit_and_extract_hog_dataset(config)
    print(
        f"      Extracted {hog_summary['total_samples']} samples | "
        f"dim={hog_summary['feature_dimension']} | issues={hog_summary['quality_issues_count']}"
    )

    print("[2/3] Validating saved .npz matrices (train/val/test)...")
    val_report = validate_hog_npz(config)
    print(f"      Validation status: {val_report['status']}")

    print("[3/3] Generating Phase 4 Markdown report...")
    report_path = generate_phase4_markdown_report(hog_summary, val_report)
    print(f"      Report written to: {report_path}")


if __name__ == "__main__":
    main()
