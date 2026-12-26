"""Evaluation package initialization with workspace-local Ultralytics config path."""

import os
from pathlib import Path

_yolo_cfg_dir = Path(__file__).resolve().parent.parent.parent / "results" / ".ultralytics"
_yolo_cfg_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(_yolo_cfg_dir))
