"""Unit tests for Phase 5 K-NN pipeline, leak-free scaling, confusion audit, and joblib roundtrip."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np

from src.evaluation.knn_eval import analyze_character_confusions
from src.recognition.train_knn import build_knn_pipeline


def test_knn_pipeline_fit_predict_and_joblib_roundtrip(tmp_path: Path):
    rng = np.random.default_rng(42)
    X_train = np.vstack(
        [
            rng.normal(0.0, 0.2, size=(20, 32)),
            rng.normal(3.0, 0.2, size=(20, 32)),
        ]
    ).astype(np.float32)
    y_train = np.array([0] * 20 + [1] * 20, dtype=np.int64)

    pipe = build_knn_pipeline(n_neighbors=3, metric="euclidean", weights="distance", use_scaler=True, n_jobs=1)
    pipe.fit(X_train, y_train)

    X_test = np.array([np.zeros(32), np.full(32, 3.0)], dtype=np.float32)
    preds = pipe.predict(X_test)
    assert preds.tolist() == [0, 1]

    out_file = tmp_path / "knn_test.joblib"
    joblib.dump(pipe, out_file)
    loaded = joblib.load(out_file)
    assert loaded.predict(X_test).tolist() == [0, 1]


def test_analyze_character_confusions_tracks_lookalikes():
    y_true = ["B", "8", "0", "1", "A"]
    y_pred = ["8", "8", "0", "I", "A"]
    res = analyze_character_confusions(y_true, y_pred)

    assert res["total_errors"] == 2
    assert res["lookalike_pairs_analysis"]["B/8"]["B_predicted_as_8"] == 1
    assert res["lookalike_pairs_analysis"]["B/8"]["both_classes_present_in_split"] is True
    assert res["lookalike_pairs_analysis"]["O/0"]["both_classes_present_in_split"] is False
    assert res["lookalike_pairs_analysis"]["I/1"]["1_predicted_as_I"] == 1
