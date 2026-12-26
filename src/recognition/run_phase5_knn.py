"""CLI entrypoint and Markdown report generator for Phase 5 (K-NN character recognition)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.evaluation.knn_eval import evaluate_knn
from src.recognition.train_knn import train_and_tune_knn
from src.utils import load_config, resolve_path


def generate_phase5_markdown_report(
    eval_summary: dict[str, Any],
    output_rel_path: str = "results/reports/phase5_knn_report.md",
) -> Path:
    """Generate a Markdown report backed by real Phase 5 K-NN validation and test metrics."""
    out_path = resolve_path(output_rel_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    bp = eval_summary["best_params"]
    vm = eval_summary["validation_metrics"]
    tm = eval_summary["test_metrics"]
    lat = eval_summary["cpu_inference_latency"]
    tc = eval_summary["test_confusion_analysis"]
    vc = eval_summary["val_confusion_analysis"]

    lines = [
        "# PlateVision AI — Rapport Phase 5 : Reconnaissance des Caractères par K-NN",
        "",
        "## 1. Recherche d'Hyperparamètres (Validation Uniquement, Sans Fuite)",
        "",
        f"- **Combinaisons évaluées** : `{eval_summary['hyperparameter_search']['total_trials']}` "
        f"en `{eval_summary['hyperparameter_search']['search_time_sec']:.3f} s` sur CPU",
        f"- **Meilleurs hyperparamètres retenus** :",
        f"  - `n_neighbors (K)` : **`{bp['n_neighbors']}`**",
        f"  - `metric` : **`{bp['metric']}`**",
        f"  - `weights` : **`{bp['weights']}`**",
        f"  - `use_scaler` (`StandardScaler` ajusté uniquement sur `train`) : **`{bp['use_scaler']}`**",
        f"- **Modèle sauvegardé (Joblib)** : `{eval_summary['model_path']}` (`{eval_summary['model_file_size_kb']:.2f} Ko`)",
        "",
        "## 2. Performances sur Validation et Test",
        "",
        "| Ensemble | Échantillons | Accuracy | Precision (macro) | Precision (weighted) | Recall (macro) | Recall (weighted) | F1-score (macro) | F1-score (weighted) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| `val` | {vm['num_samples']} | {vm['accuracy']:.4f} | {vm['precision_macro']:.4f} | {vm['precision_weighted']:.4f} | "
        f"{vm['recall_macro']:.4f} | {vm['recall_weighted']:.4f} | {vm['f1_macro']:.4f} | {vm['f1_weighted']:.4f} |",
        f"| `test` | {tm['num_samples']} | {tm['accuracy']:.4f} | {tm['precision_macro']:.4f} | {tm['precision_weighted']:.4f} | "
        f"{tm['recall_macro']:.4f} | {tm['recall_weighted']:.4f} | {tm['f1_macro']:.4f} | {tm['f1_weighted']:.4f} |",
        "",
        "### Temps d'Inférence CPU (`test`)",
        "",
        f"- **Batch complet (`{tm['num_samples']}` caractères)** : `{lat['batch_total_ms']:.3f} ms` (`{lat['batch_ms_per_char']:.4f} ms/caractère`)",
        f"- **Inférence séquentielle (1 caractère)** : moyenne = `{lat['single_char_mean_ms']:.4f} ms`, "
        f"médiane = `{lat['single_char_median_ms']:.4f} ms`, P95 = `{lat['single_char_p95_ms']:.4f} ms` "
        f"(**{lat['single_chars_per_sec']:.1f} car./s**)",
        f"- **Estimation pour une plaque de 7 caractères** : `{lat['est_7char_plate_ms']:.2f} ms`",
        "",
        "## 3. Analyse des Confusions (O/0, B/8, I/1 et Top Paires Confondues)",
        "",
        f"- **Erreurs sur `test`** : `{tc['total_errors']} / {tc['total_samples']}`",
        "",
        "### Paires ressemblantes ciblées (`test` et `val`)",
        "",
        "| Paire | `test` (effectifs) | Confusions `test` | `val` (effectifs) | Confusions `val` |",
        "|---|---|---|---|---|",
    ]

    for pair_key in ("O/0", "B/8", "I/1"):
        a, b = pair_key.split("/")
        td = tc["lookalike_pairs_analysis"][pair_key]
        vd = vc["lookalike_pairs_analysis"][pair_key]
        lines.append(
            f"| `{pair_key}` | {a}={td[f'{a}_count_in_split']}, {b}={td[f'{b}_count_in_split']} | "
            f"{td['total_mutual_confusions']} ({a}→{b}: {td[f'{a}_predicted_as_{b}']}, {b}→{a}: {td[f'{b}_predicted_as_{a}']}) | "
            f"{a}={vd[f'{a}_count_in_split']}, {b}={vd[f'{b}_count_in_split']} | "
            f"{vd['total_mutual_confusions']} ({a}→{b}: {vd[f'{a}_predicted_as_{b}']}, {b}→{a}: {vd[f'{b}_predicted_as_{a}']}) |"
        )

    lines.extend(["", "### Paires les plus fréquemment confondues sur `test`", ""])
    if tc["top_confused_pairs"]:
        lines.append("| Réel | Prédit | Occurrences |")
        lines.append("|---|---|---:|")
        for item in tc["top_confused_pairs"]:
            lines.append(f"| `{item['true_char']}` | `{item['predicted_char']}` | {item['count']} |")
    else:
        lines.append("Aucune confusion observée sur `test`.")

    lines.extend(
        [
            "",
            "## 4. Visualisations Générées",
            "",
            f"- `{eval_summary['figures']['k_curve']}` : Courbe d'Accuracy et Macro-F1 selon K, la métrique et la pondération.",
            f"- `{eval_summary['figures']['confusion_matrix']}` : Matrice de confusion sur l'ensemble de test.",
            "",
        ]
    )

    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def main() -> None:
    """Execute Phase 5 K-NN hyperparameter search, test evaluation, joblib export, and reporting."""
    parser = argparse.ArgumentParser(description="PlateVision AI — Phase 5 Pipeline (K-NN Training & Eval)")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Relative path to config YAML.")
    args = parser.parse_args()

    config = load_config(args.config)

    print("[1/3] Tuning K-NN on validation set (leak-free Pipeline)...")
    train_summary = train_and_tune_knn(config)
    print(f"      Best trial: {train_summary['best_trial']}")

    print("[2/3] Evaluating saved joblib model on test set & generating figures...")
    eval_summary = evaluate_knn(train_summary, config)
    print(f"      Test metrics: {eval_summary['test_metrics']}")

    print("[3/3] Generating Phase 5 Markdown report...")
    report_path = generate_phase5_markdown_report(eval_summary)
    print(f"      Report written to: {report_path}")


if __name__ == "__main__":
    main()
