"""
Experiment 1 — Run Full Detection & Event Detection Pipeline.

Orchestrates the complete pipeline:
  1. train        (YOLOv8 fine-tuning, optional — models already trained)
  2. validate     (YOLO + ByteTrack + EventDetector, per-fold)
  3. threshold    (per-class confidence threshold optimization)

Each run is tracked under results/detection_events/runs/{run_id}/.

Usage:
    # Full pipeline (both models, both folds)
    python scripts/run_experiment1.py --config configs/experiment1.yaml

    # Specific stage
    python scripts/run_experiment1.py --config configs/experiment1.yaml --stage validate --model final_n
    python scripts/run_experiment1.py --config configs/experiment1.yaml --stage threshold

    # Single fold
    python scripts/run_experiment1.py --config configs/experiment1.yaml --stage validate --fold fold1_ravenna
"""

import argparse
import sys
import traceback
from pathlib import Path

# Allow `python scripts/run_experiment1.py` from project root by adding
# the project root (parent of scripts/) to sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.common.config import load_config
from src.common.run_tracker import start_run, finish_run
from src.detection.train_yolo import run_yolo_training
from src.detection.tracking_validation import run_tracking_validation
from src.detection.threshold_optimizer import run_threshold_optimization


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Experiment 1 detection & event pipeline")
    parser.add_argument("--config", required=True, help="Path to experiment1.yaml")
    parser.add_argument(
        "--stage",
        default="all",
        choices=["all", "train", "validate", "threshold"],
        help="Which stage to run (default: all)",
    )
    parser.add_argument("--model", default=None, help="Specific model (final_n or final_x)")
    parser.add_argument("--fold", default=None, help="Specific fold (fold1_ravenna or fold2_katar)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    model_names = [args.model] if args.model else [m["name"] for m in cfg["models"]]
    fold_names = [args.fold] if args.fold else [f["name"] for f in cfg["evaluation"]["folds"]]

    # --- Run Tracking ---
    run_id, run_dir = start_run(
        cfg,
        experiment_name="detection_events",
        stage=args.stage,
        cli_args={"config": args.config, "stage": args.stage, "model": args.model, "fold": args.fold},
    )

    # Ensure threshold optimizer outputs also land in the run directory
    if "threshold_optimizer" not in cfg:
        cfg["threshold_optimizer"] = {}
    cfg["threshold_optimizer"]["output_dir"] = str(run_dir / "threshold_optimization")
    cfg["threshold_optimizer"]["_base_dir"] = cfg["_base_dir"]

    try:
        # Stage 1: YOLO Training (optional — models are typically pre-trained)
        if args.stage in ("all", "train"):
            for model in model_names:
                print(f"\n{'=' * 70}")
                print(f" Stage 1: YOLO Training ({model})")
                print(f"{'=' * 70}")
                run_yolo_training(cfg, model)

        # Stage 2: Tracking Validation
        if args.stage in ("all", "validate"):
            for model in model_names:
                for fold in fold_names:
                    print(f"\n{'=' * 70}")
                    print(f" Stage 2: Tracking Validation ({model}, {fold})")
                    print(f"{'=' * 70}")
                    run_tracking_validation(cfg, model, fold)

        # Stage 3: Threshold Optimization
        if args.stage in ("all", "threshold"):
            print(f"\n{'=' * 70}")
            print(" Stage 3: Threshold Optimization")
            print(f"{'=' * 70}")
            run_threshold_optimization(cfg)

        finish_run(run_dir, "completed", cfg=cfg)

    except Exception:
        finish_run(run_dir, "failed", cfg=cfg)
        traceback.print_exc()
        raise

    print(f"\n{'=' * 70}")
    print(f" RUN COMPLETE: {run_id}")
    print(f" Results:      {run_dir}")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
