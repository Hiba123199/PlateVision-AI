"""CPU-optimized YOLOv8-nano transfer learning trainer for PlateVision AI."""

from __future__ import annotations

import csv
import json
import shutil
import time
from pathlib import Path
from typing import Any

from ultralytics import YOLO

from src.detection.detector import configure_cpu_runtime
from src.preprocessing.yolo_preparation import validate_yolo_dataset
from src.utils import load_config, resolve_path, set_seed


def _read_results_csv(csv_path: Path) -> list[dict[str, float]]:
    """Parse Ultralytics results.csv stripping whitespace from column headers."""
    if not csv_path.exists():
        return []
    rows: list[dict[str, float]] = []
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for raw_row in reader:
            cleaned: dict[str, float] = {}
            for k, v in raw_row.items():
                key = k.strip()
                try:
                    cleaned[key] = float(v.strip())
                except (ValueError, AttributeError):
                    pass
            if cleaned:
                rows.append(cleaned)
    return rows


def train_yolov8(
    config: dict[str, Any] | None = None,
    smoke_test: bool = False,
) -> dict[str, Any]:
    """Verify YOLO dataset and train YOLOv8-nano on CPU with Early Stopping."""
    if config is None:
        config = load_config()

    seed = int(config["project"]["seed"])
    set_seed(seed)

    yolo_cfg = config["yolo"]
    configure_cpu_runtime(int(yolo_cfg.get("cpu_threads", 4)))

    # Step 1: Verify dataset integrity and zero data leakage before training
    validation = validate_yolo_dataset(config)
    if validation["status"] != "PASSED":
        raise RuntimeError(f"YOLO dataset validation failed: {validation['errors']}")

    data_yaml = resolve_path(yolo_cfg["data_yaml"])
    pretrained_dir = resolve_path(yolo_cfg.get("pretrained_dir", "models/pretrained"))
    pretrained_dir.mkdir(parents=True, exist_ok=True)
    pretrained_weights = pretrained_dir / str(yolo_cfg["model_variant"])

    runs_dir = resolve_path(yolo_cfg.get("runs_dir", "results/yolo_runs"))
    runs_dir.mkdir(parents=True, exist_ok=True)
    reports_dir = resolve_path(config["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    epochs = int(yolo_cfg["smoke_test_epochs"] if smoke_test else yolo_cfg["epochs"])
    run_name = "smoke_test_3ep" if smoke_test else "yolov8n_plate_320"
    close_mosaic = 0 if smoke_test else min(int(yolo_cfg.get("close_mosaic", 10)), max(0, epochs - 1))

    model = YOLO(str(pretrained_weights))

    t_start = time.perf_counter()
    model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=int(yolo_cfg["imgsz"]),
        batch=int(yolo_cfg["batch"]),
        patience=int(yolo_cfg["patience"]),
        device=str(yolo_cfg.get("device", "cpu")),
        workers=int(yolo_cfg.get("workers", 0)),
        cache=yolo_cfg.get("cache", "ram"),
        amp=False,
        lr0=float(yolo_cfg.get("lr0", 0.01)),
        close_mosaic=close_mosaic,
        seed=seed,
        deterministic=True,
        project=str(runs_dir),
        name=run_name,
        exist_ok=True,
        plots=True,
        verbose=True,
    )
    elapsed_sec = time.perf_counter() - t_start

    run_dir = runs_dir / run_name
    run_best_pt = run_dir / "weights" / "best.pt"
    if not run_best_pt.exists():
        raise FileNotFoundError(f"Expected trained checkpoint not found at {run_best_pt}")

    exported_best_rel = None
    if not smoke_test:
        best_dst = resolve_path(yolo_cfg["best_model_path"])
        best_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(run_best_pt, best_dst)
        exported_best_rel = str(yolo_cfg["best_model_path"])

    history = _read_results_csv(run_dir / "results.csv")
    epochs_completed = len(history)
    early_stopped = (not smoke_test) and (epochs_completed < epochs)

    best_row: dict[str, float] = {}
    if history:
        best_row = max(
            history,
            key=lambda r: (r.get("metrics/mAP50(B)", 0.0) * 0.1 + r.get("metrics/mAP50-95(B)", 0.0) * 0.9),
        )

    summary = {
        "mode": "smoke_test" if smoke_test else "full_training",
        "model_variant": str(yolo_cfg["model_variant"]),
        "imgsz": int(yolo_cfg["imgsz"]),
        "batch": int(yolo_cfg["batch"]),
        "max_epochs": epochs,
        "epochs_completed": epochs_completed,
        "early_stopping_patience": int(yolo_cfg["patience"]),
        "early_stopped": early_stopped,
        "device": str(yolo_cfg.get("device", "cpu")),
        "workers": int(yolo_cfg.get("workers", 0)),
        "cache": yolo_cfg.get("cache", "ram"),
        "training_time_sec": round(elapsed_sec, 2),
        "sec_per_epoch": round(elapsed_sec / max(1, epochs_completed), 2),
        "run_dir": str(run_dir.relative_to(resolve_path("."))),
        "run_best_pt": str(run_best_pt.relative_to(resolve_path("."))),
        "exported_best_pt": exported_best_rel,
        "best_epoch_metrics": best_row,
    }

    report_name = "yolo_smoke_test_summary.json" if smoke_test else "yolo_training_summary.json"
    with (reports_dir / report_name).open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train YOLOv8-nano on CPU for PlateVision AI")
    parser.add_argument("--smoke-test", action="store_true", help="Run quick 3-epoch smoke test.")
    args = parser.parse_args()
    out = train_yolov8(smoke_test=args.smoke_test)
    print(json.dumps(out, indent=2))
