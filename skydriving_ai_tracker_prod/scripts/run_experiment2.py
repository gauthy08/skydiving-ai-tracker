"""
Experiment 2 — Run Full Rotation Detection Pipeline.

Orchestrates the complete pipeline:
  1. extract_features  (GPU-intensive, ~4h per pose model)
  2. prepare_dataset   (fast, CPU only)
  3. train_evaluate    (trains + evaluates all combinations)
  4. visualize         (generates HTML report)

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
import time

from src.common.config import load_config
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

    t_start = time.time()

    # Stage 1: Feature Extraction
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

    elapsed = time.time() - t_start
    print(f"\n{'=' * 70}")
    print(f" PIPELINE COMPLETE ({elapsed / 60:.1f} min)")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
