"""
Block 4 — Generate Thesis Figures.

Reads pipeline results and exports publication-ready plots for the thesis.
Each function generates one or more figures and saves them to the output dir.

Usage:
    # Generate all figures
    python scripts/generate_figures.py --config configs/experiment2.yaml

    # Specific figure group
    python scripts/generate_figures.py --config configs/experiment2.yaml --group rotation
    python scripts/generate_figures.py --config configs/experiment2.yaml --group detection
"""

import argparse
import sys
from pathlib import Path

# Allow `python scripts/generate_figures.py` from project root by adding
# the project root (parent of scripts/) to sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.common.config import load_config, resolve_path


# ============================================================================
# STYLE
# ============================================================================

THESIS_RC = {
    "figure.figsize": (6.5, 4.0),
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox_inches": "tight",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "font.family": "serif",
}


def apply_style() -> None:
    """Apply thesis-compatible matplotlib style."""
    plt.rcParams.update(THESIS_RC)


# ============================================================================
# EXPERIMENT 2: ROTATION FIGURES
# ============================================================================

def plot_rotation_comparison(cfg: dict, out_dir: Path) -> None:
    """Bar chart comparing rotation detection methods across pose models.

    Reads CSV results from experiment 2 output and creates a grouped bar chart
    showing F1 scores for each (pose_model, method) combination.
    """
    results_dir = resolve_path(cfg, "paths", "output_dir")
    csv_path = results_dir / "summary_results.csv"

    if not csv_path.exists():
        print(f"  SKIP rotation_comparison: {csv_path} not found")
        return

    df = pd.read_csv(csv_path)
    print(f"  Loaded {len(df)} rows from {csv_path.name}")

    # Expect columns: pose_model, method, f1, precision, recall (or similar)
    # Adapt column names to actual output when pipeline has been run
    fig, ax = plt.subplots()
    methods = df["method"].unique()
    poses = df["pose_model"].unique()
    x = np.arange(len(methods))
    width = 0.35

    for i, pose in enumerate(poses):
        subset = df[df["pose_model"] == pose]
        # Match order to methods array
        f1_vals = [subset[subset["method"] == m]["f1"].values[0] if m in subset["method"].values else 0.0 for m in methods]
        ax.bar(x + i * width, f1_vals, width, label=pose)

    ax.set_ylabel("F1 Score")
    ax.set_title("Rotation Detection: Method Comparison")
    ax.set_xticks(x + width / 2)
    ax.set_xticklabels(methods)
    ax.legend()
    ax.set_ylim(0, 1)

    path = out_dir / "rotation_comparison.pdf"
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved {path}")


def plot_postprocessing_ablation(cfg: dict, out_dir: Path) -> None:
    """Ablation study showing effect of each post-processing stage.

    Placeholder — reads ablation CSV if available.
    """
    results_dir = resolve_path(cfg, "paths", "output_dir")
    csv_path = results_dir / "postprocess_ablation.csv"

    if not csv_path.exists():
        print(f"  SKIP postprocessing_ablation: {csv_path} not found")
        return

    df = pd.read_csv(csv_path)
    fig, ax = plt.subplots()
    ax.plot(df["stage"], df["f1"], marker="o")
    ax.set_ylabel("F1 Score")
    ax.set_xlabel("Post-processing Stage")
    ax.set_title("Post-processing Ablation")
    ax.set_ylim(0, 1)

    path = out_dir / "postprocessing_ablation.pdf"
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved {path}")


# ============================================================================
# EXPERIMENT 1: DETECTION FIGURES
# ============================================================================

def plot_detection_tolerance(cfg: dict, out_dir: Path) -> None:
    """F1 vs frame tolerance curve for event detection.

    Reads validation results from experiment 1 output.
    """
    results_dir = Path(cfg["paths"].get("output_dir", "results/detection_events"))
    csv_path = results_dir / "tolerance_results.csv"

    if not csv_path.exists():
        print(f"  SKIP detection_tolerance: {csv_path} not found")
        return

    df = pd.read_csv(csv_path)
    fig, ax = plt.subplots()

    for model in df["model"].unique():
        subset = df[df["model"] == model]
        ax.plot(subset["tolerance"], subset["f1"], marker="o", label=model)

    ax.set_xlabel("Frame Tolerance")
    ax.set_ylabel("F1 Score")
    ax.set_title("Event Detection: Tolerance Sensitivity")
    ax.legend()
    ax.set_ylim(0, 1)

    path = out_dir / "detection_tolerance.pdf"
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved {path}")


def plot_threshold_curves(cfg: dict, out_dir: Path) -> None:
    """Per-class threshold optimization curves.

    Reads threshold sweep results from experiment 1 output.
    """
    results_dir = Path(cfg["paths"].get("output_dir", "results/detection_events"))
    csv_path = results_dir / "threshold_sweep.csv"

    if not csv_path.exists():
        print(f"  SKIP threshold_curves: {csv_path} not found")
        return

    df = pd.read_csv(csv_path)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    for ax, cls in zip(axes, ["skydiver", "canopy"]):
        subset = df[df["class"] == cls]
        ax.plot(subset["threshold"], subset["f1"], label="F1")
        ax.plot(subset["threshold"], subset["precision"], label="Precision", linestyle="--")
        ax.plot(subset["threshold"], subset["recall"], label="Recall", linestyle=":")
        ax.set_xlabel("Confidence Threshold")
        ax.set_ylabel("Score")
        ax.set_title(f"{cls.title()} Threshold Sweep")
        ax.legend()
        ax.set_ylim(0, 1)

    path = out_dir / "threshold_curves.pdf"
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved {path}")


# ============================================================================
# MAIN
# ============================================================================

FIGURE_GROUPS = {
    "rotation": [plot_rotation_comparison, plot_postprocessing_ablation],
    "detection": [plot_detection_tolerance, plot_threshold_curves],
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate thesis figures from pipeline results")
    parser.add_argument("--config", required=True, help="Path to experiment config YAML")
    parser.add_argument(
        "--group",
        default="all",
        choices=["all", "rotation", "detection"],
        help="Which figure group to generate (default: all)",
    )
    parser.add_argument("--outdir", default=None, help="Override output directory for figures")
    args = parser.parse_args()

    cfg = load_config(args.config)
    apply_style()

    out_dir = Path(args.outdir) if args.outdir else Path("results/figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"{'=' * 70}")
    print(" THESIS FIGURE GENERATION")
    print(f"{'=' * 70}")
    print(f"  Output: {out_dir}")

    if args.group == "all":
        groups = list(FIGURE_GROUPS.keys())
    else:
        groups = [args.group]

    for group in groups:
        print(f"\n  --- {group.upper()} ---")
        for fn in FIGURE_GROUPS[group]:
            fn(cfg, out_dir)

    print(f"\n{'=' * 70}")
    print(" DONE")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
