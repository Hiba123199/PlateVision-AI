"""Project configuration and reproducibility utilities."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def get_project_root() -> Path:
    """Return the project root directory dynamically using relative parent resolution."""
    return Path(__file__).resolve().parent.parent


def load_config(config_rel_path: str = "configs/config.yaml") -> dict[str, Any]:
    """Load the YAML configuration file relative to the project root."""
    root = get_project_root()
    config_path = root / config_rel_path
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(rel_path: str | Path) -> Path:
    """Resolve a path relative to the project root."""
    path = Path(rel_path)
    if path.is_absolute():
        return path
    return get_project_root() / path


def set_seed(seed: int = 42) -> None:
    """Set deterministic random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass
