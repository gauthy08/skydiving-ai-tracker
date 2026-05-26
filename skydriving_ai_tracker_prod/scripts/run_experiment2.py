"""
Experiment 2 — Run Full Rotation Detection Pipeline.

Orchestrates the complete pipeline:
  1. extract_features  (GPU-intensive, ~4h per pose model)
  2. prepare_dataset   (fast, CPU only)
  3. train_evaluate    (trains + evaluates all combinations)
  4. visualize         (generates HTML report)

Each run is tracked under results/rotation_detection/runs/{run_id}/.
Feature extraction outputs are shared (not per-run).

Usage:
    # Full pipeline (both pose models, all methods)
    python scripts/run_experiment2.py --config configs/experiment2.yaml

    # Specific stage
    python scripts/run_experiment2.py --config configs/experiment2.yaml --stage extract --pose pose_x
    python scripts/run_experiment2.py --config configs/experiment2.yaml --stage train --method GRU

    # Visualization only
    python scripts/run_experiment2.py --config configs/experiment2.yaml --stage visualize
"""

import argparse
import sys
import traceback
from pathlib import Path

# Allow `python scripts/run_experiment2.py` from project root by adding
# the project root (parent of scripts/) to sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.common.config import load_config
from src.common.run_tracker import start_run, finish_run
from src.rotation.extract_features import run_extraction
from src.rotation.prepare_dataset import run_preparation
from src.rotation.train_evaluate import run_train_evaluate
from src.rotation.visualize_predictions import run_visualization


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Experiment 2 rotation detection pipeline")
    parser.add_argument("--config", required=True, help="Path to experiment2.yaml")
    parser.add_argument(
        "--stage",
        default="all",
        choices=["all", "extract", "prepare", "train", "visualize"],
        help="Which stage to run (default: all)",
    )
    parser.add_argument("--pose", default=None, help="Specific pose model (pose_n or pose_x)")
    parser.add_argument("--method", default=None, help="Specific method (Algorithmic, CNN1D, GRU)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    pose_models = [args.pose] if args.pose else [p["name"] for p in cfg["pose_models"]]

    # --- Run Tracking ---
    run_id, run_dir = start_run(
        cfg,
        experiment_name="rotation_detection",
        stage=args.stage,
        cli_args={"config": args.config, "stage": args.stage, "pose": args.pose, "method": args.method},
    )

    try:
        # Stage 1: Feature Extraction (uses features_dir, NOT output_dir → shared)
        if args.stage in ("all", "extract"):
            for pose in pose_models:
                print(f"\n{'=' * 70}")
                print(f" Stage 1: Feature Extraction ({pose})")
                print(f"{'=' * 70}")
                run_extraction(cfg, pose)

        # Stage 2: Dataset Preparation
        if args.stage in ("all", "prepare"):
            for pose in pose_models:
                print(f"\n{'=' * 70}")
                print(f" Stage 2: Dataset Preparation ({pose})")
                print(f"{'=' * 70}")
                run_preparation(cfg, pose)

        # Stage 3+4: Train & Evaluate
        if args.stage in ("all", "train"):
            print(f"\n{'=' * 70}")
            print(" Stage 3+4: Train & Evaluate")
            print(f"{'=' * 70}")
            run_train_evaluate(cfg, pose_name=args.pose, method_name=args.method)

        # Stage 5: Visualization
        if args.stage in ("all", "visualize"):
            print(f"\n{'=' * 70}")
            print(" Stage 5: Visual Report")
            print(f"{'=' * 70}")
            run_visualization(cfg)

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
