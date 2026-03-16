"""
Configuration loader with path resolution.

All paths in YAML configs can be either:
  - Absolute: used as-is
  - Relative: resolved relative to BASE_DIR

BASE_DIR is determined by (in order):
  1. paths.base_dir in the YAML config
  2. BASE_DIR environment variable
  3. Current working directory (fallback)
"""

import os
from pathlib import Path
from typing import Any

import yaml


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load YAML config and resolve all paths."""
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # Determine base directory
    base_dir = Path(
        cfg.get("paths", {}).get("base_dir")
        or os.environ.get("BASE_DIR")
        or Path.cwd()
    )

    cfg["_base_dir"] = base_dir
    cfg["_config_path"] = config_path.resolve()

    return cfg


def resolve_path(cfg: dict, *keys: str) -> Path:
    """Resolve a path from nested config keys, relative to BASE_DIR if needed.

    Usage:
        model_path = resolve_path(cfg, "detection_model")
        video_dir = resolve_path(cfg, "paths", "sources", 0, "video_dir")
    """
    value = cfg
    for key in keys:
        if isinstance(value, list):
            value = value[int(key)]
        else:
            value = value[key]

    path = Path(value)
    if path.is_absolute():
        return path
    return cfg["_base_dir"] / path
