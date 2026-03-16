"""
Run tracking for reproducible experiment documentation.

Each pipeline run gets a unique timestamped directory. Config snapshots,
metrics, and user notes are stored in YAML files for traceability.

Usage in orchestrator scripts:
    cfg = load_config(args.config)
    run_id, run_dir = start_run(cfg, "rotation_detection", "all", vars(args))
    try:
        # ... run pipeline stages ...
        finish_run(run_dir, "completed", metrics={...})
    except Exception:
        finish_run(run_dir, "failed")
        raise
"""

import copy
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from src.common.config import resolve_path


def start_run(
    cfg: dict,
    experiment_name: str,
    stage: str,
    cli_args: dict[str, Any],
) -> tuple[str, Path]:
    """Create a new run directory and patch cfg to write outputs there.

    Args:
        cfg: Loaded experiment config (will be mutated — output_dir patched).
        experiment_name: e.g. "rotation_detection" or "detection_events".
        stage: Which stage is being run (e.g. "all", "train", "validate").
        cli_args: CLI arguments dict for reproducibility.

    Returns:
        Tuple of (run_id, run_dir) where run_dir is the absolute Path.
    """
    original_output_dir = resolve_path(cfg, "paths", "output_dir")
    runs_dir = original_output_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    # Generate unique run ID
    now = datetime.now()
    run_id = now.strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = runs_dir / run_id

    # Handle collision (unlikely but safe)
    counter = 2
    while run_dir.exists():
        run_dir = runs_dir / f"{run_id}_{counter}"
        run_id = run_dir.name
        counter += 1

    run_dir.mkdir(parents=True)

    # Snapshot config (without internal keys)
    config_snapshot = {
        k: v for k, v in cfg.items()
        if not k.startswith("_")
    }

    # Build run info
    run_info = {
        "run_id": run_id,
        "timestamp": now.isoformat(timespec="seconds"),
        "experiment": experiment_name,
        "stage": stage,
        "cli_args": cli_args,
        "config_snapshot": config_snapshot,
        "status": "running",
        "duration_seconds": None,
        "notes": "",
        "metrics": {},
    }

    # Save run_info.yaml
    _write_yaml(run_dir / "run_info.yaml", run_info)

    # Append to run_log.yaml
    log_entry = {
        "run_id": run_id,
        "timestamp": now.isoformat(timespec="seconds"),
        "experiment": experiment_name,
        "stage": stage,
        "parameters": {
            k: v for k, v in cli_args.items()
            if k != "config"
        },
        "duration_seconds": None,
        "status": "running",
        "notes": "",
        "metrics": {},
    }
    _append_to_run_log(runs_dir / "run_log.yaml", log_entry)

    # Store start time and original output_dir for finish_run
    cfg["_run_start_time"] = now
    cfg["_original_output_dir"] = str(cfg["paths"]["output_dir"])

    # Patch output_dir → all library modules now write into run_dir
    cfg["paths"]["output_dir"] = str(run_dir)

    print(f"  Run ID:  {run_id}")
    print(f"  Output:  {run_dir}")

    return run_id, run_dir


def finish_run(
    run_dir: Path,
    status: str,
    metrics: dict[str, Any] | None = None,
    cfg: dict | None = None,
) -> None:
    """Finalize a run with status and optional metrics.

    Args:
        run_dir: Path to the run directory.
        status: Final status ("completed" or "failed").
        metrics: Optional dict of key metrics to store.
        cfg: Config dict (used to read _run_start_time for duration).
    """
    now = datetime.now()
    duration = None
    if cfg and "_run_start_time" in cfg:
        duration = round((now - cfg["_run_start_time"]).total_seconds(), 1)

    # Update run_info.yaml
    info_path = run_dir / "run_info.yaml"
    if info_path.exists():
        info = _read_yaml(info_path)
        info["status"] = status
        info["duration_seconds"] = duration
        if metrics:
            info["metrics"] = metrics
        _write_yaml(info_path, info)

    # Update run_log.yaml
    log_path = run_dir.parent / "run_log.yaml"
    if log_path.exists():
        log = _read_yaml(log_path)
        run_id = run_dir.name
        for entry in log.get("runs", []):
            if entry.get("run_id") == run_id:
                entry["status"] = status
                entry["duration_seconds"] = duration
                if metrics:
                    entry["metrics"] = metrics
                break
        _write_yaml(log_path, log)


# ============================================================================
# YAML helpers
# ============================================================================

def _read_yaml(path: Path) -> dict:
    """Read a YAML file."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _write_yaml(path: Path, data: dict) -> None:
    """Write a YAML file with readable formatting."""
    with open(path, "w", encoding="utf-8") as f:
        yaml.dump(
            data,
            f,
            default_flow_style=False,
            allow_unicode=True,
            sort_keys=False,
            width=120,
        )


def _append_to_run_log(log_path: Path, entry: dict) -> None:
    """Append a run entry to run_log.yaml, creating it if needed."""
    if log_path.exists():
        log = _read_yaml(log_path)
    else:
        log = {}

    if "runs" not in log:
        log["runs"] = []

    log["runs"].append(entry)
    _write_yaml(log_path, log)
