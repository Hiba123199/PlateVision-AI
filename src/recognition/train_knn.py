"""Leak-free K-NN character classifier training, validation tuning, and joblib serialization."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.utils import load_config, resolve_path, set_seed


def load_hog_npz(npz_rel_path: str | Path) -> dict[str, Any]:
    """Load pre-extracted HOG matrices and labels for train, val, and test splits."""
    npz_path = resolve_path(npz_rel_path)
    if not npz_path.exists():
        raise FileNotFoundError(f"HOG features .npz not found: {npz_path}")

    with np.load(npz_path, allow_pickle=False) as data:
        return {
            "classes": data["classes"].tolist(),
            "hog_params": json.loads(str(data["hog_params_json"].item())),
            "X_train": data["X_train"].astype(np.float32),
            "y_train": data["y_train"].astype(np.int64),
            "y_train_labels": data["y_train_labels"].tolist(),
            "paths_train": data["paths_train"].tolist(),
            "X_val": data["X_val"].astype(np.float32),
            "y_val": data["y_val"].astype(np.int64),
            "y_val_labels": data["y_val_labels"].tolist(),
            "paths_val": data["paths_val"].tolist(),
            "X_test": data["X_test"].astype(np.float32),
            "y_test": data["y_test"].astype(np.int64),
            "y_test_labels": data["y_test_labels"].tolist(),
            "paths_test": data["paths_test"].tolist(),
        }


def build_knn_pipeline(
    n_neighbors: int,
    metric: str = "euclidean",
    weights: str = "distance",
    use_scaler: bool = False,
    n_jobs: int = 1,
) -> Pipeline:
    """Create a scikit-learn Pipeline with optional train-only StandardScaler and KNeighborsClassifier."""
    scaler_step = StandardScaler() if use_scaler else "passthrough"
    clf = KNeighborsClassifier(
        n_neighbors=int(n_neighbors),
        metric=str(metric),
        weights=str(weights),
        n_jobs=int(n_jobs),
    )
    return Pipeline([("scaler", scaler_step), ("knn", clf)])


def train_and_tune_knn(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Tune K-NN hyperparameters strictly on the validation set and save the best model via joblib."""
    if config is None:
        config = load_config()

    set_seed(int(config["project"]["seed"]))
    knn_cfg = config["knn"]
    dataset = load_hog_npz(config["hog"]["features_output_npz"])

    X_train, y_train = dataset["X_train"], dataset["y_train"]
    X_val, y_val = dataset["X_val"], dataset["y_val"]
    classes = dataset["classes"]
    label_to_idx = {c: i for i, c in enumerate(classes)}

    k_grid = [int(k) for k in knn_cfg["n_neighbors_grid"]]
    metrics_grid = [str(m) for m in knn_cfg["metrics_grid"]]
    weights_grid = [str(w) for w in knn_cfg["weights_grid"]]
    scaler_grid = [bool(s) for s in knn_cfg["use_scaler_grid"]]
    n_jobs = int(knn_cfg.get("n_jobs", 1))

    trials: list[dict[str, Any]] = []
    best_score_key: tuple[float, float, int] | None = None
    best_pipeline: Pipeline | None = None
    best_trial: dict[str, Any] | None = None

    t_search_start = time.perf_counter()

    for use_scaler in scaler_grid:
        for metric in metrics_grid:
            for weights in weights_grid:
                for k in k_grid:
                    pipe = build_knn_pipeline(
                        n_neighbors=k,
                        metric=metric,
                        weights=weights,
                        use_scaler=use_scaler,
                        n_jobs=n_jobs,
                    )
                    t0 = time.perf_counter()
                    pipe.fit(X_train, y_train)
                    fit_ms = (time.perf_counter() - t0) * 1000.0

                    t1 = time.perf_counter()
                    val_pred = pipe.predict(X_val)
                    val_ms = (time.perf_counter() - t1) * 1000.0

                    val_acc = float(accuracy_score(y_val, val_pred))
                    val_f1_macro = float(f1_score(y_val, val_pred, average="macro", zero_division=0))
                    val_f1_weighted = float(f1_score(y_val, val_pred, average="weighted", zero_division=0))

                    trial = {
                        "n_neighbors": k,
                        "metric": metric,
                        "weights": weights,
                        "use_scaler": use_scaler,
                        "val_accuracy": round(val_acc, 4),
                        "val_f1_macro": round(val_f1_macro, 4),
                        "val_f1_weighted": round(val_f1_weighted, 4),
                        "fit_time_ms": round(fit_ms, 2),
                        "val_infer_time_ms": round(val_ms, 2),
                    }
                    trials.append(trial)

                    # Select by highest val_accuracy, breaking ties with val_f1_macro and smaller K
                    score_key = (round(val_acc, 8), round(val_f1_macro, 8), -k)
                    if best_score_key is None or score_key > best_score_key:
                        best_score_key = score_key
                        best_pipeline = pipe
                        best_trial = trial

    total_search_sec = time.perf_counter() - t_search_start
    assert best_pipeline is not None and best_trial is not None

    model_path = resolve_path(knn_cfg["model_output_path"])
    model_path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model_type": "KNeighborsClassifier",
        "pipeline": best_pipeline,
        "classes": classes,
        "label_to_idx": label_to_idx,
        "best_params": {
            "n_neighbors": best_trial["n_neighbors"],
            "metric": best_trial["metric"],
            "weights": best_trial["weights"],
            "use_scaler": best_trial["use_scaler"],
        },
        "hog_params": dataset["hog_params"],
    }
    joblib.dump(bundle, model_path, compress=3)

    # Sort top 10 configurations for reporting
    top_trials = sorted(
        trials,
        key=lambda t: (t["val_accuracy"], t["val_f1_macro"], -t["n_neighbors"]),
        reverse=True,
    )[:10]

    return {
        "model_output_path": str(knn_cfg["model_output_path"]),
        "model_file_size_kb": round(model_path.stat().st_size / 1024.0, 2),
        "total_trials": len(trials),
        "search_time_sec": round(total_search_sec, 3),
        "best_trial": best_trial,
        "top_10_trials": top_trials,
        "all_trials": trials,
    }
