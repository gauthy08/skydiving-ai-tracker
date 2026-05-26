"""
train_yolo.py - YOLOv8 Training with W&B Logging
=================================================

Fine-tuning of YOLOv8 models (n/s/m/l/x) on the skydiving dataset
with early stopping, convergence monitoring, and optional W&B integration.

Author: Thomas Gaube
"""

import os
from pathlib import Path

import pandas as pd
import torch
from ultralytics import YOLO

from src.common.config import resolve_path

try:
    import wandb

    _WANDB_AVAILABLE = True
except ImportError:
    _WANDB_AVAILABLE = False


def detect_architecture(model_path: str) -> str:
    """Extract the YOLOv8 variant string from a model filename or path.

    Args:
        model_path: Path to the model file (e.g. ``"yolov8n.pt"`` or
            ``"runs/fold1/best.pt"``).

    Returns:
        A human-readable architecture label such as ``"YOLOv8n"`` or
        ``"YOLOv8-custom"`` when the variant cannot be determined.

    Examples:
        >>> detect_architecture("yolov8n.pt")
        'YOLOv8n'
        >>> detect_architecture("yolov8x.pt")
        'YOLOv8x'
        >>> detect_architecture("runs/fold1/best.pt")
        'YOLOv8-custom'
    """
    name = Path(model_path).stem.lower()

    for variant in ["yolov8n", "yolov8s", "yolov8m", "yolov8l", "yolov8x"]:
        if variant in name:
            return variant.replace("yolov8", "YOLOv8")

    # Pose models
    for variant in ["yolov8n-pose", "yolov8s-pose", "yolov8m-pose", "yolov8l-pose", "yolov8x-pose"]:
        if variant in name:
            return variant.replace("yolov8", "YOLOv8-Pose-").replace("-pose", "")

    return "YOLOv8-custom"


def log_results_to_wandb(results_csv: Path) -> None:
    """Read ``results.csv`` produced by Ultralytics and log all metrics to W&B.

    Each row is treated as one epoch. All numeric columns except ``"epoch"``
    are forwarded to ``wandb.log`` using the epoch value as the step.

    Args:
        results_csv: Path to the ``results.csv`` file inside the training
            output directory. If the file does not exist the function returns
            early with a warning printed to stdout.
    """
    if not results_csv.exists():
        print(f"  Warning: {results_csv} not found, skipping W&B logging.")
        return

    df = pd.read_csv(results_csv)
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    for idx, row in df.iterrows():
        epoch = int(row.get("epoch", idx))

        metrics: dict[str, float] = {}
        for col in df.columns:
            if col != "epoch" and pd.notna(row[col]):
                clean_name = col.strip().replace(" ", "_")
                metrics[clean_name] = float(row[col])

        wandb.log(metrics, step=epoch)

    print(f"  {len(df)} epochs logged.")


def run_yolo_training(cfg: dict, model_name: str) -> Path:
    """Train a YOLOv8 model using parameters from a loaded experiment config.

    Training hyperparameters are taken from ``cfg["training"]``. The model
    entry whose ``"name"`` field matches *model_name* is looked up inside
    ``cfg["models"]`` to obtain the pretrained weights path and the output
    run name.

    W&B logging is performed automatically when the ``wandb`` package is
    installed. Set ``cfg["training"]["no_wandb"]`` to ``True`` (or simply
    omit it) to disable logging regardless of package availability.

    Args:
        cfg: Loaded experiment configuration dictionary as returned by
            :func:`src.common.config.load_config`.
        model_name: Name of the model entry inside ``cfg["models"]`` to train
            (e.g. ``"final_n"`` or ``"final_x"``).

    Returns:
        Absolute path to the ``best.pt`` weights file produced by the
        training run.

    Raises:
        ValueError: If *model_name* does not match any entry in
            ``cfg["models"]``.
        FileNotFoundError: If the ``best.pt`` file is not present after
            training completes.
    """
    # ------------------------------------------------------------------
    # Resolve model config
    # ------------------------------------------------------------------
    model_entries: list[dict] = cfg["models"]
    model_cfg = next((m for m in model_entries if m["name"] == model_name), None)
    if model_cfg is None:
        raise ValueError(
            f"Model '{model_name}' not found in cfg['models']. "
            f"Available: {[m['name'] for m in model_entries]}"
        )

    base_weights: str = model_cfg["base"]
    run_name: str = model_cfg["name"]

    # ------------------------------------------------------------------
    # Resolve paths
    # ------------------------------------------------------------------
    data_yaml: Path = resolve_path(cfg, "paths", "dataset_dir")
    data_yaml = data_yaml / "data.yaml"

    output_dir: Path = resolve_path(cfg, "paths", "output_dir")
    project_dir: Path = output_dir / "runs"

    # ------------------------------------------------------------------
    # Training hyperparameters
    # ------------------------------------------------------------------
    training: dict = cfg["training"]
    epochs: int = int(training.get("epochs", 200))
    patience: int = int(training.get("patience", 30))
    imgsz: int = int(training.get("imgsz", 640))
    batch: int = int(training.get("batch", -1))
    use_wandb: bool = _WANDB_AVAILABLE and not training.get("no_wandb", False)

    wandb_project: str = training.get("wandb_project", "masterarbeit-skydiving")
    wandb_run_name: str = training.get("wandb_name", run_name)

    # ------------------------------------------------------------------
    # Hardware detection
    # ------------------------------------------------------------------
    architecture = detect_architecture(base_weights)
    device: int | str = 0 if torch.cuda.is_available() else "cpu"
    device_name: str = (
        torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    )
    vram_mb: int = (
        torch.cuda.get_device_properties(0).total_memory // (1024 ** 2)
        if torch.cuda.is_available()
        else 0
    )

    print(f"\n{'=' * 60}")
    print("YOLOv8 Training")
    print(f"{'=' * 60}")
    print(f"  Model:        {base_weights} ({architecture})")
    print(f"  Dataset:      {data_yaml}")
    print(f"  Epochs:       {epochs} (patience={patience})")
    print(f"  Batch:        {batch} {'(auto)' if batch == -1 else ''}")
    print(f"  Image Size:   {imgsz}")
    print(f"  Device:       {device_name} ({vram_mb} MB VRAM)")
    print(f"  Output:       {project_dir}/{run_name}")
    print(f"{'=' * 60}\n")

    # ------------------------------------------------------------------
    # W&B initialisation
    # ------------------------------------------------------------------
    if use_wandb:
        wandb.init(
            project=wandb_project,
            name=wandb_run_name,
            config={
                "model": base_weights,
                "architecture": architecture,
                "epochs": epochs,
                "patience": patience,
                "imgsz": imgsz,
                "batch": batch,
                "device": device_name,
                "vram_mb": vram_mb,
                "data": str(data_yaml),
            },
        )

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    model = YOLO(base_weights)

    # Build augmentation kwargs from config (if present)
    aug_cfg: dict = cfg.get("augmentation", {})
    aug_kwargs: dict = {}
    if aug_cfg.get("enabled", True):
        # Pass all augmentation params except 'enabled' directly to YOLO
        aug_kwargs = {k: v for k, v in aug_cfg.items() if k != "enabled"}
        if aug_kwargs:
            print(f"  Augmentation: {aug_kwargs}")
    else:
        # Disable all augmentation
        aug_kwargs = {
            "augment": False,
            "mosaic": 0.0,
            "mixup": 0.0,
            "fliplr": 0.0,
            "flipud": 0.0,
            "hsv_h": 0.0,
            "hsv_s": 0.0,
            "hsv_v": 0.0,
        }
        print("  Augmentation: disabled")

    results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        patience=patience,
        imgsz=imgsz,
        batch=batch,
        workers=max(2, os.cpu_count() // 2),
        cache=False,
        device=device,
        project=str(project_dir),
        name=run_name,
        plots=True,
        save_period=10,
        exist_ok=False,
        **aug_kwargs,
    )

    # ------------------------------------------------------------------
    # Post-training: W&B logging
    # ------------------------------------------------------------------
    if use_wandb:
        results_csv = Path(results.save_dir) / "results.csv"
        print(f"\nLogging results from {results_csv} to W&B...")
        log_results_to_wandb(results_csv)

        # Upload plot images
        plots_dir = Path(results.save_dir)
        for plot_file in plots_dir.glob("*.png"):
            wandb.log({f"plots/{plot_file.stem}": wandb.Image(str(plot_file))})

        # Upload best model as W&B artifact
        best_pt = plots_dir / "weights" / "best.pt"
        if best_pt.exists():
            artifact = wandb.Artifact(
                name=f"{run_name}-model",
                type="model",
                description=f"{architecture} trained on {data_yaml}",
            )
            artifact.add_file(str(best_pt))
            wandb.log_artifact(artifact)
            print(f"  Model artifact uploaded: {best_pt}")

        wandb.finish()

    # ------------------------------------------------------------------
    # Return path to best weights
    # ------------------------------------------------------------------
    best_weights = Path(results.save_dir) / "weights" / "best.pt"

    print(f"\n{'=' * 60}")
    print("Training complete!")
    print(f"  Results: {results.save_dir}")
    print(f"  Best model: {best_weights}")
    print(f"{'=' * 60}")

    if not best_weights.exists():
        raise FileNotFoundError(
            f"Expected best.pt at {best_weights} but the file was not found."
        )

    return best_weights
