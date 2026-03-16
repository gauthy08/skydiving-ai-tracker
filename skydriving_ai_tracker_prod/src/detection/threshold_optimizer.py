"""
threshold_optimizer.py
======================

Finds optimal confidence thresholds for skydiver and canopy detection.

Prerequisite: MOT data was generated with a low threshold (e.g. 0.1).
This module filters the MOT data after the fact and tests different thresholds
without re-processing the video.

Workflow:
    1. Run validation with a low threshold::

           python run_tracking_validation.py --conf 0.1 --name "loco_fold1_n_sweep" ...

    2. Optimise thresholds (filter MOT data after the fact) by calling
       ``run_threshold_optimization(cfg)``.

    3. Re-run validation with the optimal threshold::

           python run_tracking_validation.py --conf <optimal> --name "loco_fold1_n" ...

Author: Thomas Gaube
Date: December 2024
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.common.config import resolve_path
from src.common.constants import DETECTION_CLASS_NAMES, DetectionClass
from src.detection.validation_metrics import (
    ErrorStatisticsCalculator,
    EventMetricsCalculator,
    EventResult,
)


# =============================================================================
# DATA CLASSES
# =============================================================================


@dataclass
class ThresholdRange:
    """Defines the search range for a confidence threshold sweep.

    Attributes:
        min_val: Lower bound of the threshold range (inclusive).
        max_val: Upper bound of the threshold range (inclusive).
        step: Step size between consecutive threshold values.
    """

    min_val: float
    max_val: float
    step: float

    def values(self) -> list[float]:
        """Returns all threshold values in the range.

        Returns:
            A list of rounded threshold values from ``min_val`` to ``max_val``
            (inclusive) spaced by ``step``.
        """
        vals: list[float] = []
        current = self.min_val
        while current <= self.max_val + 1e-9:  # float tolerance
            vals.append(round(current, 4))
            current += self.step
        return vals


@dataclass
class OptimizationResult:
    """Stores the outcome of the threshold optimisation for one event type.

    Attributes:
        event_type: Human-readable event name (e.g. ``"Skydiver"``).
        optimal_threshold_mae: Threshold that minimises the mean absolute error.
        optimal_mae: Mean absolute error at ``optimal_threshold_mae``.
        optimal_threshold_f1: Threshold that maximises the F1 score.
        optimal_f1: F1 score at ``optimal_threshold_f1``.
        sweep_data: DataFrame containing per-threshold metrics from the sweep.
    """

    event_type: str
    optimal_threshold_mae: float
    optimal_mae: float
    optimal_threshold_f1: float
    optimal_f1: float
    sweep_data: pd.DataFrame


# =============================================================================
# MOT EVENT EXTRACTOR
# =============================================================================


class MOTEventExtractor:
    """Extracts events from MOT tracking data with a configurable confidence threshold.

    Attributes:
        video_name: Stem of the MOT file used for this extractor.
        data: DataFrame with the loaded MOT detections, or ``None`` on load error.
    """

    MOT_COLUMNS = ["frame", "track_id", "x1", "y1", "w", "h", "conf", "class_id", "dummy1", "dummy2"]

    def __init__(self, mot_file: Path) -> None:
        """Initialises the extractor by loading the given MOT file.

        Args:
            mot_file: Path to a MOT-format ``.txt`` file.
        """
        self.video_name: str = mot_file.stem
        self.data: Optional[pd.DataFrame] = self._load(mot_file)

    def _load(self, mot_file: Path) -> Optional[pd.DataFrame]:
        """Loads a MOT-format file into a DataFrame.

        Args:
            mot_file: Path to the MOT file.

        Returns:
            A DataFrame with MOT columns, or ``None`` if the file does not exist
            or cannot be parsed.
        """
        if not mot_file.exists():
            return None
        try:
            df = pd.read_csv(mot_file, header=None, names=self.MOT_COLUMNS)
            return df
        except Exception as exc:
            print(f"[WARN] Error loading {mot_file}: {exc}")
            return None

    def get_first_event_frame(
        self,
        class_id: int,
        min_conf: float,
        min_track_age: int = 1,
    ) -> Optional[int]:
        """Finds the first frame of a stable track for the given class.

        Simulates the track-based logic of the ``EventDetector``: an event is
        detected when a track of the given class has at least ``min_track_age``
        consecutive detections above ``min_conf``.

        Args:
            class_id: Detection class identifier (use ``DetectionClass`` enum).
            min_conf: Minimum confidence score required for a detection to count.
            min_track_age: Minimum number of consecutive frames required for a
                track to be considered stable.

        Returns:
            The frame number of the first qualifying stable event, or ``None``
            if no such event is found.
        """
        if self.data is None:
            return None

        filtered = self.data[
            (self.data["class_id"] == class_id) & (self.data["conf"] >= min_conf)
        ].copy()

        if filtered.empty:
            return None

        if min_track_age <= 1:
            return int(filtered["frame"].min())

        best_event_frame: Optional[int] = None

        for _track_id, track_data in filtered.groupby("track_id"):
            frames = sorted(track_data["frame"].unique())

            if len(frames) < min_track_age:
                continue

            consecutive_count = 1
            first_frame_of_run = frames[0]

            for i in range(1, len(frames)):
                gap = frames[i] - frames[i - 1]
                if gap <= 2:  # allow small gaps (ByteTrack may skip 1 frame)
                    consecutive_count += 1
                else:
                    consecutive_count = 1
                    first_frame_of_run = frames[i]

                if consecutive_count >= min_track_age:
                    if best_event_frame is None or first_frame_of_run < best_event_frame:
                        best_event_frame = first_frame_of_run
                    break

        return best_event_frame


# =============================================================================
# THRESHOLD OPTIMIZER
# =============================================================================


class ThresholdOptimizer:
    """Optimises confidence thresholds based on pre-generated MOT data."""

    def __init__(
        self,
        mot_dir: Path,
        ground_truth: dict[str, dict],
        tolerance: int = 30,
        min_track_age: int = 3,
    ) -> None:
        """Initialises the optimiser and loads all relevant MOT files.

        Args:
            mot_dir: Directory containing MOT-format ``.txt`` files.
            ground_truth: Mapping of video name to ground-truth frames, e.g.
                ``{"clip_01": {"skydiver_frame": 120, "parachute_frame": 450}}``.
            tolerance: Frame tolerance used when computing precision and recall.
            min_track_age: Minimum number of consecutive frames for a track to
                be considered stable (passed to :class:`MOTEventExtractor`).
        """
        self.mot_dir = mot_dir
        self.ground_truth = ground_truth
        self.tolerance = tolerance
        self.min_track_age = min_track_age

        self.extractors: dict[str, MOTEventExtractor] = {}
        for mot_file in mot_dir.glob("*.txt"):
            video_name = mot_file.stem
            if video_name in ground_truth:
                self.extractors[video_name] = MOTEventExtractor(mot_file)

        print(f" Loaded: {len(self.extractors)} videos with ground truth")

    def _get_event_results(self, class_id: int, threshold: float) -> list[EventResult]:
        """Builds a list of :class:`EventResult` objects for all videos at one threshold.

        Args:
            class_id: Detection class identifier (use ``DetectionClass`` enum).
            threshold: Confidence threshold to apply.

        Returns:
            A list of :class:`EventResult` instances, one per video.
        """
        results: list[EventResult] = []
        gt_key = "skydiver_frame" if class_id == DetectionClass.SKYDIVER else "parachute_frame"

        for video_name, extractor in self.extractors.items():
            predicted = extractor.get_first_event_frame(class_id, threshold, self.min_track_age)
            gt_frame = self.ground_truth[video_name].get(gt_key)
            results.append(EventResult(video_name=video_name, predicted_frame=predicted, gt_frame=gt_frame))

        return results

    def evaluate_threshold(self, class_id: int, threshold: float) -> dict:
        """Computes detection metrics for a single threshold value.

        Args:
            class_id: Detection class identifier (use ``DetectionClass`` enum).
            threshold: Confidence threshold to evaluate.

        Returns:
            A dictionary with keys ``threshold``, ``mae``, ``std``, ``median``,
            ``n_valid``, ``precision``, ``recall``, ``f1``, ``tp``, ``fp``, ``fn``.
        """
        results = self._get_event_results(class_id, threshold)

        stats_calc = ErrorStatisticsCalculator(results)
        stats = stats_calc.calculate()

        metrics_calc = EventMetricsCalculator(results)
        tol_metrics = metrics_calc.calculate_for_tolerance(self.tolerance)

        return {
            "threshold": threshold,
            "mae": stats.mae if stats else float("nan"),
            "std": stats.std if stats else float("nan"),
            "median": stats.median if stats else float("nan"),
            "n_valid": stats.n_samples if stats else 0,
            "precision": tol_metrics.precision,
            "recall": tol_metrics.recall,
            "f1": tol_metrics.f1_score,
            "tp": tol_metrics.true_positives,
            "fp": tol_metrics.false_positives,
            "fn": tol_metrics.false_negatives,
        }

    def sweep(self, class_id: int, threshold_range: ThresholdRange) -> pd.DataFrame:
        """Tests all thresholds in the given range and returns per-threshold metrics.

        Args:
            class_id: Detection class identifier (use ``DetectionClass`` enum).
            threshold_range: The range of thresholds to sweep over.

        Returns:
            A DataFrame with one row per threshold, containing all metrics.
        """
        event_name = DETECTION_CLASS_NAMES.get(class_id, f"Class_{class_id}")
        thresholds = threshold_range.values()

        print(
            f"\n Sweep {event_name}: {len(thresholds)} thresholds "
            f"[{threshold_range.min_val} - {threshold_range.max_val}], step={threshold_range.step}"
        )

        results = []
        for thresh in thresholds:
            metrics = self.evaluate_threshold(class_id, thresh)
            results.append(metrics)

        return pd.DataFrame(results)

    def find_optimal(self, class_id: int, threshold_range: ThresholdRange) -> OptimizationResult:
        """Finds optimal thresholds by both MAE and F1 score.

        Args:
            class_id: Detection class identifier (use ``DetectionClass`` enum).
            threshold_range: The range of thresholds to sweep over.

        Returns:
            An :class:`OptimizationResult` containing the best threshold and
            metric value for both MAE and F1 criteria.
        """
        event_name = DETECTION_CLASS_NAMES.get(class_id, f"Class_{class_id}")
        sweep_df = self.sweep(class_id, threshold_range)

        valid_mae = sweep_df[sweep_df["mae"].notna()]
        if not valid_mae.empty:
            idx_mae = valid_mae["mae"].idxmin()
            opt_thresh_mae = valid_mae.loc[idx_mae, "threshold"]
            opt_mae = valid_mae.loc[idx_mae, "mae"]
        else:
            opt_thresh_mae, opt_mae = float("nan"), float("nan")

        idx_f1 = sweep_df["f1"].idxmax()
        opt_thresh_f1 = sweep_df.loc[idx_f1, "threshold"]
        opt_f1 = sweep_df.loc[idx_f1, "f1"]

        return OptimizationResult(
            event_type=event_name,
            optimal_threshold_mae=opt_thresh_mae,
            optimal_mae=opt_mae,
            optimal_threshold_f1=opt_thresh_f1,
            optimal_f1=opt_f1,
            sweep_data=sweep_df,
        )


# =============================================================================
# VISUALIZATION
# =============================================================================


class ThresholdVisualizer:
    """Creates plots for the threshold optimisation results."""

    def __init__(self, output_dir: Path) -> None:
        """Initialises the visualiser and ensures the output directory exists.

        Args:
            output_dir: Directory where generated plots will be saved.
        """
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def plot_sweep_curves(
        self,
        skydiver_result: OptimizationResult,
        canopy_result: OptimizationResult,
    ) -> Path:
        """Creates a combined 2x2 plot for both event types.

        Args:
            skydiver_result: Optimisation result for the skydiver event.
            canopy_result: Optimisation result for the canopy event.

        Returns:
            Path to the saved plot file.
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        for col, (result, color) in enumerate([
            (skydiver_result, "#E74C3C"),
            (canopy_result, "#3498DB"),
        ]):
            df = result.sweep_data

            ax_mae = axes[0, col]
            ax_mae.plot(df["threshold"], df["mae"], "o-", color=color, linewidth=2, markersize=6)
            ax_mae.axvline(
                result.optimal_threshold_mae,
                color="green",
                linestyle="--",
                label=f"Optimal: {result.optimal_threshold_mae:.2f}",
            )
            ax_mae.scatter(
                [result.optimal_threshold_mae],
                [result.optimal_mae],
                color="green",
                s=150,
                zorder=5,
                marker="*",
            )
            ax_mae.set_xlabel("Confidence Threshold")
            ax_mae.set_ylabel("MAE (Frames)")
            ax_mae.set_title(
                f"{result.event_type} - MAE\n"
                f"Optimal: {result.optimal_threshold_mae:.2f} -> MAE={result.optimal_mae:.1f}"
            )
            ax_mae.legend()
            ax_mae.grid(True, alpha=0.3)

            ax_f1 = axes[1, col]
            ax_f1.plot(
                df["threshold"], df["precision"], "s--", color="#9B59B6",
                linewidth=1.5, markersize=5, label="Precision", alpha=0.7,
            )
            ax_f1.plot(
                df["threshold"], df["recall"], "^--", color="#F39C12",
                linewidth=1.5, markersize=5, label="Recall", alpha=0.7,
            )
            ax_f1.plot(
                df["threshold"], df["f1"], "o-", color=color,
                linewidth=2, markersize=6, label="F1",
            )
            ax_f1.axvline(result.optimal_threshold_f1, color="green", linestyle="--")
            ax_f1.scatter(
                [result.optimal_threshold_f1],
                [result.optimal_f1],
                color="green",
                s=150,
                zorder=5,
                marker="*",
            )
            ax_f1.set_xlabel("Confidence Threshold")
            ax_f1.set_ylabel("Score")
            ax_f1.set_title(
                f"{result.event_type} - Precision/Recall/F1\n"
                f"Optimal: {result.optimal_threshold_f1:.2f} -> F1={result.optimal_f1:.1%}"
            )
            ax_f1.legend(loc="lower left")
            ax_f1.grid(True, alpha=0.3)
            ax_f1.set_ylim(0, 1.05)

        plt.tight_layout()

        filepath = self.output_dir / "threshold_optimization.png"
        fig.savefig(filepath, dpi=150, bbox_inches="tight")
        plt.close(fig)

        return filepath

    def plot_single_event(self, result: OptimizationResult) -> Path:
        """Creates a detailed two-panel plot for a single event type.

        Args:
            result: Optimisation result for the event to visualise.

        Returns:
            Path to the saved plot file.
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        df = result.sweep_data

        ax1.fill_between(
            df["threshold"],
            df["mae"] - df["std"],
            df["mae"] + df["std"],
            alpha=0.2,
            color="blue",
        )
        ax1.plot(df["threshold"], df["mae"], "o-", linewidth=2, markersize=6)
        ax1.axvline(result.optimal_threshold_mae, color="green", linestyle="--", linewidth=2)
        ax1.set_xlabel("Confidence Threshold", fontsize=12)
        ax1.set_ylabel("MAE +- Std (Frames)", fontsize=12)
        ax1.set_title(f"{result.event_type}: MAE vs Threshold", fontsize=14, fontweight="bold")
        ax1.grid(True, alpha=0.3)

        ax2.plot(df["threshold"], df["precision"], "s-", label="Precision", linewidth=2)
        ax2.plot(df["threshold"], df["recall"], "^-", label="Recall", linewidth=2)
        ax2.plot(df["threshold"], df["f1"], "o-", label="F1", linewidth=2)
        ax2.axvline(result.optimal_threshold_f1, color="green", linestyle="--", linewidth=2)
        ax2.set_xlabel("Confidence Threshold", fontsize=12)
        ax2.set_ylabel("Score", fontsize=12)
        ax2.set_title(f"{result.event_type}: P/R/F1 vs Threshold", fontsize=14, fontweight="bold")
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        ax2.set_ylim(0, 1.05)

        plt.tight_layout()

        filename = f"threshold_{result.event_type.lower()}.png"
        filepath = self.output_dir / filename
        fig.savefig(filepath, dpi=150, bbox_inches="tight")
        plt.close(fig)

        return filepath


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================


def load_ground_truth(gt_path: Path) -> dict[str, dict]:
    """Loads a ground-truth CSV file (semicolon or comma separated, BOM-safe).

    Values of ``0`` are treated as ``None`` (no event).

    Args:
        gt_path: Path to the ground-truth CSV file containing columns
            ``video_name``, ``skydiver_frame``, and ``parachute_frame``.

    Returns:
        A mapping from video name to a dict with keys ``skydiver_frame`` and
        ``parachute_frame`` (both ``int`` or ``None``).

    Raises:
        FileNotFoundError: If the file at ``gt_path`` does not exist.
    """
    if not gt_path.exists():
        raise FileNotFoundError(f"Ground truth not found: {gt_path}")

    df = pd.read_csv(gt_path, sep=None, engine="python", encoding="utf-8-sig")
    gt_dict: dict[str, dict] = {}

    for _, row in df.iterrows():
        video_name = str(row["video_name"]).strip()

        skydiver_frame: Optional[int] = None
        if pd.notna(row.get("skydiver_frame")):
            val = int(float(row["skydiver_frame"]))
            if val > 0:
                skydiver_frame = val

        parachute_frame: Optional[int] = None
        if pd.notna(row.get("parachute_frame")):
            val = int(float(row["parachute_frame"]))
            if val > 0:
                parachute_frame = val

        gt_dict[video_name] = {
            "skydiver_frame": skydiver_frame,
            "parachute_frame": parachute_frame,
        }

    return gt_dict


def print_results(skydiver: OptimizationResult, canopy: OptimizationResult) -> None:
    """Prints a formatted summary of the optimisation results to stdout.

    Args:
        skydiver: Optimisation result for the skydiver event.
        canopy: Optimisation result for the canopy event.
    """
    print(f"\n{"="*70}")
    print(" OPTIMIZATION RESULTS")
    print(f"{"="*70}")

    print(f"\n{"Event":<12} {"Metric":<8} {"Threshold":>10} {"Value":>12}")
    print("-" * 50)

    print(f"{"Skydiver":<12} {"MAE":<8} {skydiver.optimal_threshold_mae:>10.2f} {skydiver.optimal_mae:>10.1f} frames")
    print(f"{"Skydiver":<12} {"F1":<8} {skydiver.optimal_threshold_f1:>10.2f} {skydiver.optimal_f1:>10.1%}")
    print(f"{"Canopy":<12} {"MAE":<8} {canopy.optimal_threshold_mae:>10.2f} {canopy.optimal_mae:>10.1f} frames")
    print(f"{"Canopy":<12} {"F1":<8} {canopy.optimal_threshold_f1:>10.2f} {canopy.optimal_f1:>10.1%}")

    print(f"\n{"="*70}")
    print(" RECOMMENDATION")
    print(f"{"="*70}")
    print(f"   Skydiver Threshold: {skydiver.optimal_threshold_mae:.2f} (by MAE)")
    print(f"   Canopy Threshold:   {canopy.optimal_threshold_mae:.2f} (by MAE)")
    print(f"{"="*70}\n")


# =============================================================================
# PUBLIC API
# =============================================================================


def run_threshold_optimization(cfg: dict) -> tuple[OptimizationResult, OptimizationResult]:
    """Runs the full threshold optimisation pipeline from a configuration dict.

    Reads MOT data and ground-truth paths from ``cfg``, sweeps confidence
    thresholds for both the skydiver and canopy classes, and returns the
    optimisation results.

    Expected ``cfg`` keys:

    - ``threshold_optimizer.mot_dir`` (str): Path to the MOT data directory.
    - ``threshold_optimizer.ground_truth`` (str): Path to the ground-truth CSV.
    - ``threshold_optimizer.skydiver_range`` (dict): Keys ``min``, ``max``, ``step``.
    - ``threshold_optimizer.canopy_range`` (dict): Keys ``min``, ``max``, ``step``.
    - ``threshold_optimizer.tolerance`` (int): Frame tolerance for P/R (default 30).
    - ``threshold_optimizer.min_track_age`` (int): Min stable frames (default 3).
    - ``threshold_optimizer.output_dir`` (str, optional): Where to save plots/CSVs.

    Args:
        cfg: Nested configuration dictionary (e.g. loaded from a YAML file).

    Returns:
        A tuple ``(skydiver_result, canopy_result)`` where each element is an
        :class:`OptimizationResult` for the respective event type.
    """
    opt_cfg: dict = cfg.get("threshold_optimizer", cfg)

    mot_dir: Path = resolve_path(opt_cfg, "mot_dir")
    gt_path: Path = resolve_path(opt_cfg, "ground_truth")
    tolerance: int = int(opt_cfg.get("tolerance", 30))
    min_track_age: int = int(opt_cfg.get("min_track_age", 3))

    sky_range_cfg: dict = opt_cfg.get("skydiver_range", {})
    skydiver_range = ThresholdRange(
        min_val=float(sky_range_cfg.get("min", 0.1)),
        max_val=float(sky_range_cfg.get("max", 0.9)),
        step=float(sky_range_cfg.get("step", 0.05)),
    )

    can_range_cfg: dict = opt_cfg.get("canopy_range", {})
    canopy_range = ThresholdRange(
        min_val=float(can_range_cfg.get("min", 0.1)),
        max_val=float(can_range_cfg.get("max", 0.9)),
        step=float(can_range_cfg.get("step", 0.05)),
    )

    ground_truth = load_ground_truth(gt_path)

    print(f"\n{"="*70}")
    print(" THRESHOLD OPTIMIZER")
    print(f"{"="*70}")
    print(f"   MOT data:       {mot_dir}")
    print(f"   Ground truth:   {gt_path} ({len(ground_truth)} videos)")
    print(f"   Min track age:  {min_track_age} frames")
    print(f"   Tolerance:      +-{tolerance} frames")
    print(f"   Skydiver range: [{skydiver_range.min_val}, {skydiver_range.max_val}], step={skydiver_range.step}")
    print(f"   Canopy range:   [{canopy_range.min_val}, {canopy_range.max_val}], step={canopy_range.step}")

    optimizer = ThresholdOptimizer(mot_dir, ground_truth, tolerance=tolerance, min_track_age=min_track_age)

    skydiver_result = optimizer.find_optimal(DetectionClass.SKYDIVER, skydiver_range)
    canopy_result = optimizer.find_optimal(DetectionClass.CANOPY, canopy_range)

    print_results(skydiver_result, canopy_result)

    output_dir_raw: Optional[str] = opt_cfg.get("output_dir")
    if output_dir_raw:
        output_dir: Path = resolve_path(opt_cfg, "output_dir")
    else:
        output_dir = mot_dir.parent / "threshold_optimization"

    output_dir.mkdir(parents=True, exist_ok=True)

    visualizer = ThresholdVisualizer(output_dir)
    combined_plot = visualizer.plot_sweep_curves(skydiver_result, canopy_result)
    print(f" Plot saved: {combined_plot}")

    sky_plot = visualizer.plot_single_event(skydiver_result)
    can_plot = visualizer.plot_single_event(canopy_result)
    print(f" Individual plots: {sky_plot.name}, {can_plot.name}")

    skydiver_result.sweep_data.to_csv(output_dir / "skydiver_sweep.csv", index=False)
    canopy_result.sweep_data.to_csv(output_dir / "canopy_sweep.csv", index=False)
    print(f" CSVs saved to: {output_dir}")

    summary = pd.DataFrame([
        {"event": "Skydiver", "metric": "MAE", "optimal_threshold": skydiver_result.optimal_threshold_mae, "value": skydiver_result.optimal_mae},
        {"event": "Skydiver", "metric": "F1", "optimal_threshold": skydiver_result.optimal_threshold_f1, "value": skydiver_result.optimal_f1},
        {"event": "Canopy", "metric": "MAE", "optimal_threshold": canopy_result.optimal_threshold_mae, "value": canopy_result.optimal_mae},
        {"event": "Canopy", "metric": "F1", "optimal_threshold": canopy_result.optimal_threshold_f1, "value": canopy_result.optimal_f1},
    ])
    summary.to_csv(output_dir / "optimal_thresholds.csv", index=False)

    print(f"\n Done. All results in: {output_dir.absolute()}")

    return skydiver_result, canopy_result
