"""K-NN test evaluation, hyperparameter curve, confusion matrix, and character-confusion analysis."""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.recognition.train_knn import load_hog_npz
from src.utils import load_config, resolve_path


def analyze_character_confusions(
    y_true_labels: list[str],
    y_pred_labels: list[str],
    sample_paths: list[str] | None = None,
    target_pairs: tuple[tuple[str, str], ...] = (("O", "0"), ("B", "8"), ("I", "1")),
) -> dict[str, Any]:
    """Summarize actual misclassified character pairs and inspect key look-alike pairs."""
    pair_counts: Counter[tuple[str, str]] = Counter()
    pair_examples: dict[tuple[str, str], list[str]] = {}

    for idx, (yt, yp) in enumerate(zip(y_true_labels, y_pred_labels)):
        if yt != yp:
            pair = (yt, yp)
            pair_counts[pair] += 1
            if sample_paths and len(pair_examples.get(pair, [])) < 3:
                pair_examples.setdefault(pair, []).append(sample_paths[idx])

    top_confusions = [
        {
            "true_char": pair[0],
            "predicted_char": pair[1],
            "count": int(cnt),
            "example_paths": pair_examples.get(pair, []),
        }
        for pair, cnt in pair_counts.most_common(15)
    ]

    true_counts = Counter(y_true_labels)
    target_analysis: dict[str, Any] = {}
    for a, b in target_pairs:
        a_as_b = int(pair_counts.get((a, b), 0))
        b_as_a = int(pair_counts.get((b, a), 0))
        count_a = int(true_counts.get(a, 0))
        count_b = int(true_counts.get(b, 0))
        target_analysis[f"{a}/{b}"] = {
            f"{a}_count_in_split": count_a,
            f"{b}_count_in_split": count_b,
            f"{a}_predicted_as_{b}": a_as_b,
            f"{b}_predicted_as_{a}": b_as_a,
            "total_mutual_confusions": a_as_b + b_as_a,
            "both_classes_present_in_split": (count_a > 0 and count_b > 0),
        }

    return {
        "total_errors": int(sum(pair_counts.values())),
        "total_samples": len(y_true_labels),
        "top_confused_pairs": top_confusions,
        "lookalike_pairs_analysis": target_analysis,
    }


def _plot_k_curve(
    all_trials: list[dict[str, Any]],
    best_trial: dict[str, Any],
    output_path: Path,
) -> Path:
    """Plot validation accuracy/F1 across K values for metrics and weighting schemes."""
    best_weights = best_trial["weights"]
    best_scaler = best_trial["use_scaler"]
    best_metric = best_trial["metric"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.5))
    fig.suptitle("Phase 5 — Optimisation des Hyperparamètres K-NN (Ensemble de Validation)", fontsize=14, fontweight="bold")

    # Left panel: Val Accuracy vs K by metric (at best weights & scaler)
    metric_colors = {"euclidean": "#2563eb", "manhattan": "#ea580c", "cosine": "#16a34a"}
    for metric, color in metric_colors.items():
        subset = sorted(
            [t for t in all_trials if t["metric"] == metric and t["weights"] == best_weights and t["use_scaler"] == best_scaler],
            key=lambda t: t["n_neighbors"],
        )
        if subset:
            ks = [t["n_neighbors"] for t in subset]
            accs = [t["val_accuracy"] for t in subset]
            ax1.plot(ks, accs, marker="o", linewidth=2, color=color, label=f"{metric} (w={best_weights})")

    ax1.axvline(best_trial["n_neighbors"], color="black", linestyle="--", linewidth=1.2, label=f"Best K={best_trial['n_neighbors']}")
    ax1.set_title(f"Accuracy Validation selon K et la métrique (scaler={best_scaler})")
    ax1.set_xlabel("Nombre de voisins K")
    ax1.set_ylabel("Validation Accuracy")
    ax1.set_xticks(sorted({t["n_neighbors"] for t in all_trials}))
    ax1.grid(alpha=0.25)
    ax1.legend()

    # Right panel: uniform vs distance + scaler effect at best metric
    styles = [
        ("distance", False, "#7c3aed", "-", "distance | sans scaler"),
        ("uniform", False, "#dc2626", "--", "uniform | sans scaler"),
        ("distance", True, "#0891b2", "-", "distance | StandardScaler"),
        ("uniform", True, "#f59e0b", "--", "uniform | StandardScaler"),
    ]
    for w_mode, sc_mode, color, ls, lbl in styles:
        subset = sorted(
            [t for t in all_trials if t["metric"] == best_metric and t["weights"] == w_mode and t["use_scaler"] == sc_mode],
            key=lambda t: t["n_neighbors"],
        )
        if subset:
            ks = [t["n_neighbors"] for t in subset]
            f1s = [t["val_f1_macro"] for t in subset]
            ax2.plot(ks, f1s, marker="s", linewidth=1.8, linestyle=ls, color=color, label=lbl)

    ax2.set_title(f"Macro F1-score Validation (métrique={best_metric})")
    ax2.set_xlabel("Nombre de voisins K")
    ax2.set_ylabel("Validation Macro F1-score")
    ax2.set_xticks(sorted({t["n_neighbors"] for t in all_trials}))
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=8.5)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def _plot_confusion_matrix(
    y_true_labels: list[str],
    y_pred_labels: list[str],
    output_path: Path,
) -> Path:
    """Plot annotated test-set confusion matrix across all labels observed in y_test or y_pred."""
    labels = sorted(set(y_true_labels) | set(y_pred_labels))
    cm = confusion_matrix(y_true_labels, y_pred_labels, labels=labels)

    fig_size = max(9.0, 0.42 * len(labels))
    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.88))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)

    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlabel("Classe prédite (K-NN)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Classe réelle", fontsize=11, fontweight="bold")
    ax.set_title("Phase 5 — Matrice de Confusion K-NN sur l'Ensemble de Test", fontsize=13, fontweight="bold", pad=10)

    max_v = max(1, int(cm.max()))
    for i in range(len(labels)):
        for j in range(len(labels)):
            val = int(cm[i, j])
            if val > 0:
                txt_color = "white" if val > max_v * 0.55 else "black"
                ax.text(j, i, str(val), ha="center", va="center", color=txt_color, fontsize=7.5, fontweight="bold")

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def evaluate_knn(
    train_summary: dict[str, Any],
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load saved joblib K-NN bundle, evaluate on test & val, benchmark CPU latency, and plot results."""
    if config is None:
        config = load_config()

    knn_cfg = config["knn"]
    model_path = resolve_path(knn_cfg["model_output_path"])
    bundle = joblib.load(model_path)
    pipeline = bundle["pipeline"]
    classes: list[str] = bundle["classes"]

    dataset = load_hog_npz(config["hog"]["features_output_npz"])
    X_val, y_val = dataset["X_val"], dataset["y_val"]
    X_test, y_test = dataset["X_test"], dataset["y_test"]
    y_val_labels = dataset["y_val_labels"]
    y_test_labels = dataset["y_test_labels"]
    paths_val = dataset["paths_val"]
    paths_test = dataset["paths_test"]

    # Warmup + batch inference timing on CPU
    _ = pipeline.predict(X_test[: min(10, len(X_test))])

    t0 = time.perf_counter()
    y_test_pred = pipeline.predict(X_test)
    batch_total_ms = (time.perf_counter() - t0) * 1000.0

    # Single-character latency distribution (simulates real sequential char recognition)
    single_times_ms: list[float] = []
    for i in range(len(X_test)):
        sample = X_test[i : i + 1]
        ts = time.perf_counter()
        _ = pipeline.predict(sample)
        single_times_ms.append((time.perf_counter() - ts) * 1000.0)

    y_val_pred = pipeline.predict(X_val)
    y_val_pred_labels = [classes[i] for i in y_val_pred.tolist()]
    y_test_pred_labels = [classes[i] for i in y_test_pred.tolist()]

    test_metrics = {
        "num_samples": int(len(y_test)),
        "accuracy": round(float(accuracy_score(y_test, y_test_pred)), 4),
        "precision_macro": round(float(precision_score(y_test, y_test_pred, average="macro", zero_division=0)), 4),
        "precision_weighted": round(float(precision_score(y_test, y_test_pred, average="weighted", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(y_test, y_test_pred, average="macro", zero_division=0)), 4),
        "recall_weighted": round(float(recall_score(y_test, y_test_pred, average="weighted", zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_test, y_test_pred, average="macro", zero_division=0)), 4),
        "f1_weighted": round(float(f1_score(y_test, y_test_pred, average="weighted", zero_division=0)), 4),
    }

    val_metrics = {
        "num_samples": int(len(y_val)),
        "accuracy": round(float(accuracy_score(y_val, y_val_pred)), 4),
        "precision_macro": round(float(precision_score(y_val, y_val_pred, average="macro", zero_division=0)), 4),
        "precision_weighted": round(float(precision_score(y_val, y_val_pred, average="weighted", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(y_val, y_val_pred, average="macro", zero_division=0)), 4),
        "recall_weighted": round(float(recall_score(y_val, y_val_pred, average="weighted", zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_val, y_val_pred, average="macro", zero_division=0)), 4),
        "f1_weighted": round(float(f1_score(y_val, y_val_pred, average="weighted", zero_division=0)), 4),
    }

    single_arr = np.asarray(single_times_ms, dtype=np.float64)
    mean_single_ms = float(np.mean(single_arr))
    latency = {
        "batch_total_ms": round(batch_total_ms, 3),
        "batch_ms_per_char": round(batch_total_ms / max(1, len(X_test)), 4),
        "single_char_mean_ms": round(mean_single_ms, 4),
        "single_char_median_ms": round(float(np.median(single_arr)), 4),
        "single_char_p95_ms": round(float(np.percentile(single_arr, 95)), 4),
        "single_chars_per_sec": round(1000.0 / mean_single_ms, 1) if mean_single_ms > 0 else 0.0,
        "est_7char_plate_ms": round(7.0 * mean_single_ms, 2),
    }

    test_confusions = analyze_character_confusions(y_test_labels, y_test_pred_labels, paths_test)
    val_confusions = analyze_character_confusions(y_val_labels, y_val_pred_labels, paths_val)

    per_class_report = classification_report(
        y_test_labels,
        y_test_pred_labels,
        labels=sorted(set(y_test_labels) | set(y_test_pred_labels)),
        output_dict=True,
        zero_division=0,
    )

    figures_dir = resolve_path(config["paths"]["figures_dir"])
    reports_dir = resolve_path(config["paths"]["reports_dir"])
    figures_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    k_curve_path = _plot_k_curve(
        train_summary["all_trials"],
        train_summary["best_trial"],
        figures_dir / "knn_k_curve.png",
    )
    cm_path = _plot_confusion_matrix(
        y_test_labels,
        y_test_pred_labels,
        figures_dir / "knn_confusion_matrix.png",
    )

    summary = {
        "model_path": str(knn_cfg["model_output_path"]),
        "model_file_size_kb": train_summary["model_file_size_kb"],
        "best_params": bundle["best_params"],
        "hyperparameter_search": {
            "total_trials": train_summary["total_trials"],
            "search_time_sec": train_summary["search_time_sec"],
            "top_10_trials": train_summary["top_10_trials"],
        },
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
        "cpu_inference_latency": latency,
        "test_confusion_analysis": test_confusions,
        "val_confusion_analysis": val_confusions,
        "per_class_test_report": per_class_report,
        "figures": {
            "k_curve": str(k_curve_path.relative_to(resolve_path("."))).replace("\\", "/"),
            "confusion_matrix": str(cm_path.relative_to(resolve_path("."))).replace("\\", "/"),
        },
    }

    with (reports_dir / "phase5_knn_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return summary
