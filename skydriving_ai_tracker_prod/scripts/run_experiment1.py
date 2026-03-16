"""
Experiment 1 — Run Full Detection & Event Detection Pipeline.

Orchestrates the complete pipeline:
  1. train        (YOLOv8 fine-tuning, optional — models already trained)
  2. validate     (YOLO + ByteTrack + EventDetector, per-fold)
  3. threshold    (per-class confidence threshold optimization)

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
import time

from src.common.config import load_config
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

    t_start = time.time()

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

    elapsed = time.time() - t_start
    print(f"\n{'=' * 70}")
    print(f" PIPELINE COMPLETE ({elapsed / 60:.1f} min)")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
