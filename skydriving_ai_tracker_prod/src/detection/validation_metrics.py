"""
validation_metrics.py
=====================

Modular metric library for skydiving event-detection validation.

Contains:
- EventMetrics: Precision, recall, F1 for various tolerance windows.
- ErrorStatistics: MAE, standard deviation, median.
- TrackingAnalyzer: ID switches and track stability.
- ValidationVisualizer: Histograms and plots.

Author: Thomas Gaube
Date: December 2024
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from dataclasses import dataclass, field
from pathlib import Path

from src.common.constants import DETECTION_CLASS_NAMES


# =============================================================================
# DATA CLASSES
# =============================================================================


@dataclass
class EventResult:
    """Result of a single event detection for one video.

    Attributes:
        video_name: Name of the video file.
        predicted_frame: Frame number predicted by the model, or None if no
            prediction was made.
        gt_frame: Ground-truth frame number, or None if no annotation exists.
    """

    video_name: str
    predicted_frame: int | None
    gt_frame: int | None

    @property
    def error(self) -> int | None:
        """Signed error: positive means prediction is too late, negative means too early.

        Returns:
            The signed frame difference (prediction - ground truth), or None if
            either value is missing.
        """
        if self.predicted_frame is not None and self.gt_frame is not None:
            return self.predicted_frame - self.gt_frame
        return None

    @property
    def absolute_error(self) -> int | None:
        """Absolute error in frames.

        Returns:
            Absolute value of the signed error, or None if the error cannot be
            computed.
        """
        if self.error is not None:
            return abs(self.error)
        return None

    def is_within_tolerance(self, tolerance: int) -> bool | None:
        """Check whether the prediction falls within the given tolerance window.

        Args:
            tolerance: Maximum allowed frame difference (inclusive).

        Returns:
            True if the absolute error is within the tolerance, False if it
            exceeds it, or None if the error cannot be computed.
        """
        if self.absolute_error is not None:
            return self.absolute_error <= tolerance
        return None

    def get_classification(self, tolerance: int) -> str:
        """Classify the result as TP, FP, FN, or TN.

        Classification rules:
            - TP: Ground truth present AND prediction within tolerance.
            - FP: Prediction present but no ground truth, OR outside tolerance.
            - FN: Ground truth present but no prediction.
            - TN: Neither ground truth nor prediction.

        Args:
            tolerance: Tolerance window in frames (±).

        Returns:
            One of ``"TP"``, ``"FP"``, ``"FN"``, or ``"TN"``.
        """
        has_prediction = self.predicted_frame is not None
        has_gt = self.gt_frame is not None

        if has_gt and has_prediction:
            if self.is_within_tolerance(tolerance):
                return "TP"
            else:
                return "FP"
        elif has_gt and not has_prediction:
            return "FN"
        elif not has_gt and has_prediction:
            return "FP"
        else:
            return "TN"


@dataclass
class ToleranceMetrics:
    """Metrics computed for a specific tolerance threshold.

    Attributes:
        tolerance: The tolerance window in frames used for this computation.
        true_positives: Number of true-positive detections.
        false_positives: Number of false-positive detections.
        false_negatives: Number of false-negative detections.
    """

    tolerance: int
    true_positives: int
    false_positives: int
    false_negatives: int

    @property
    def precision(self) -> float:
        """Precision = TP / (TP + FP).

        Returns:
            Precision value in [0, 1], or 0.0 when the denominator is zero.
        """
        denominator = self.true_positives + self.false_positives
        return self.true_positives / denominator if denominator > 0 else 0.0

    @property
    def recall(self) -> float:
        """Recall = TP / (TP + FN).

        Returns:
            Recall value in [0, 1], or 0.0 when the denominator is zero.
        """
        denominator = self.true_positives + self.false_negatives
        return self.true_positives / denominator if denominator > 0 else 0.0

    @property
    def f1_score(self) -> float:
        """F1 = 2 * (Precision * Recall) / (Precision + Recall).

        Returns:
            F1 score in [0, 1], or 0.0 when both precision and recall are zero.
        """
        denominator = self.precision + self.recall
        return 2 * (self.precision * self.recall) / denominator if denominator > 0 else 0.0

    def to_dict(self) -> dict:
        """Serialize the metrics to a plain dictionary.

        Returns:
            Dictionary containing tolerance, TP, FP, FN, precision, recall,
            and f1_score.
        """
        return {
            "tolerance": self.tolerance,
            "TP": self.true_positives,
            "FP": self.false_positives,
            "FN": self.false_negatives,
            "precision": self.precision,
            "recall": self.recall,
            "f1_score": self.f1_score,
        }


@dataclass
class ErrorStatistics:
    """Statistical summary of frame-level detection errors.

    Attributes:
        mae: Mean absolute error.
        std: Standard deviation of absolute errors.
        median: Median absolute error.
        mean_signed: Mean signed error, indicating systematic bias.
        min_error: Minimum absolute error observed.
        max_error: Maximum absolute error observed.
        n_samples: Number of samples included in the statistics.
    """

    mae: float
    std: float
    median: float
    mean_signed: float
    min_error: int
    max_error: int
    n_samples: int

    def to_dict(self) -> dict:
        """Serialize the statistics to a plain dictionary.

        Returns:
            Dictionary containing all statistical fields.
        """
        return {
            "mae": self.mae,
            "std": self.std,
            "median": self.median,
            "mean_signed": self.mean_signed,
            "min_error": self.min_error,
            "max_error": self.max_error,
            "n_samples": self.n_samples,
        }


@dataclass
class TrackStats:
    """Tracking statistics for a single video and detection class.

    Attributes:
        video_name: Name of the source video.
        class_id: Numeric class identifier.
        class_name: Human-readable class label.
        unique_track_ids: Number of distinct track IDs observed.
        total_detections: Total number of detections for this class.
        expected_objects: Expected number of objects of this class (default 1).
    """

    video_name: str
    class_id: int
    class_name: str
    unique_track_ids: int
    total_detections: int
    expected_objects: int = 1

    @property
    def has_id_switches(self) -> bool:
        """True when more track IDs were observed than expected.

        Returns:
            Boolean indicating whether ID switches likely occurred.
        """
        return self.unique_track_ids > self.expected_objects

    @property
    def extra_ids(self) -> int:
        """Number of track IDs beyond the expected count.

        Returns:
            Non-negative integer representing surplus track IDs.
        """
        return max(0, self.unique_track_ids - self.expected_objects)


# =============================================================================
# EVENT METRICS CALCULATOR
# =============================================================================


class EventMetricsCalculator:
    """Calculate precision, recall, and F1 for event detection across tolerance thresholds.

    Args:
        event_results: List of :class:`EventResult` objects to evaluate.
    """

    def __init__(self, event_results: list[EventResult]) -> None:
        """Initialize the calculator with a list of event results.

        Args:
            event_results: List of EventResult objects.
        """
        self.results = event_results

    def calculate_for_tolerance(self, tolerance: int) -> ToleranceMetrics:
        """Compute TP, FP, and FN counts for a single tolerance threshold.

        Args:
            tolerance: Tolerance window in frames (±).

        Returns:
            A :class:`ToleranceMetrics` instance for the given tolerance.
        """
        tp, fp, fn = 0, 0, 0

        for result in self.results:
            classification = result.get_classification(tolerance)
            if classification == "TP":
                tp += 1
            elif classification == "FP":
                fp += 1
            elif classification == "FN":
                fn += 1

        return ToleranceMetrics(
            tolerance=tolerance,
            true_positives=tp,
            false_positives=fp,
            false_negatives=fn,
        )

    def calculate_for_multiple_tolerances(
        self, tolerances: list[int]
    ) -> list[ToleranceMetrics]:
        """Compute metrics for each value in a list of tolerance thresholds.

        Args:
            tolerances: List of tolerance values in frames.

        Returns:
            List of :class:`ToleranceMetrics` objects, sorted by tolerance.
        """
        return [self.calculate_for_tolerance(t) for t in sorted(tolerances)]

    def to_dataframe(self, tolerances: list[int]) -> pd.DataFrame:
        """Export metrics for multiple tolerances as a DataFrame.

        Args:
            tolerances: List of tolerance values in frames.

        Returns:
            DataFrame with one row per tolerance threshold.
        """
        metrics = self.calculate_for_multiple_tolerances(tolerances)
        return pd.DataFrame([m.to_dict() for m in metrics])


# =============================================================================
# ERROR STATISTICS CALCULATOR
# =============================================================================


class ErrorStatisticsCalculator:
    """Compute statistical summaries of frame-level detection errors.

    Args:
        event_results: List of :class:`EventResult` objects. Only results
            where both a prediction and a ground-truth frame exist contribute
            to the statistics.
    """

    def __init__(self, event_results: list[EventResult]) -> None:
        """Initialize the calculator and extract valid error values.

        Args:
            event_results: List of EventResult objects.
        """
        self.results = event_results

        self.signed_errors = [r.error for r in self.results if r.error is not None]
        self.absolute_errors = [
            r.absolute_error for r in self.results if r.absolute_error is not None
        ]

    def calculate(self) -> ErrorStatistics | None:
        """Compute all statistical measures over the valid errors.

        Returns:
            An :class:`ErrorStatistics` instance, or ``None`` when no valid
            error samples are available.
        """
        if not self.absolute_errors:
            return None

        abs_arr = np.array(self.absolute_errors)
        signed_arr = np.array(self.signed_errors)

        return ErrorStatistics(
            mae=float(np.mean(abs_arr)),
            std=float(np.std(abs_arr)),
            median=float(np.median(abs_arr)),
            mean_signed=float(np.mean(signed_arr)),
            min_error=int(np.min(abs_arr)),
            max_error=int(np.max(abs_arr)),
            n_samples=len(abs_arr),
        )

    def get_cumulative_accuracy(self, max_tolerance: int = 100) -> pd.DataFrame:
        """Compute cumulative accuracy for increasing tolerance thresholds.

        Shows what fraction of predictions fall within ±N frames for each N
        from 0 to ``max_tolerance``.

        Args:
            max_tolerance: Upper bound of the tolerance range to evaluate.

        Returns:
            DataFrame with columns ``tolerance``, ``cumulative_accuracy``, and
            ``n_within``. Returns an empty DataFrame when no valid errors exist.
        """
        if not self.absolute_errors:
            return pd.DataFrame()

        abs_arr = np.array(self.absolute_errors)
        n_total = len(abs_arr)

        data = []
        for tol in range(0, max_tolerance + 1):
            n_within = np.sum(abs_arr <= tol)
            accuracy = n_within / n_total
            data.append({"tolerance": tol, "cumulative_accuracy": accuracy, "n_within": n_within})

        return pd.DataFrame(data)


# =============================================================================
# TRACKING ANALYZER
# =============================================================================


class TrackingAnalyzer:
    """Analyze tracking data for ID switches and track stability.

    Reads MOT-format files and quantifies the number of unique track IDs per
    class and potential ID switches (more IDs than expected).

    Args:
        mot_file_path: Path to the MOT-format tracking result file.
    """

    def __init__(self, mot_file_path: Path) -> None:
        """Initialize the analyzer and load MOT data from disk.

        Args:
            mot_file_path: Path to a MOT-format ``.txt`` file.
        """
        self.mot_file = mot_file_path
        self.video_name = mot_file_path.stem
        self.data = self._load_mot_data()

    def _load_mot_data(self) -> pd.DataFrame | None:
        """Load tracking data from a MOT-format file.

        Returns:
            DataFrame with columns ``frame``, ``track_id``, ``x1``, ``y1``,
            ``w``, ``h``, ``conf``, ``class_id``, ``dummy1``, ``dummy2``, or
            ``None`` if the file does not exist or cannot be parsed.
        """
        if not self.mot_file.exists():
            return None

        try:
            df = pd.read_csv(
                self.mot_file,
                header=None,
                names=["frame", "track_id", "x1", "y1", "w", "h", "conf", "class_id", "dummy1", "dummy2"],
            )
            return df
        except Exception as e:
            print(f"Error loading {self.mot_file}: {e}")
            return None

    def analyze_class(self, class_id: int, expected_objects: int = 1) -> TrackStats | None:
        """Analyze tracking stability for a single detection class.

        Args:
            class_id: Numeric class ID (0=Helicopter, 1=Aircraft, 2=Skydiver,
                3=Canopy).
            expected_objects: Expected number of objects of this class in the
                video.

        Returns:
            A :class:`TrackStats` instance, or ``None`` when no tracking data
            was loaded.
        """
        if self.data is None:
            return None

        class_data = self.data[self.data["class_id"] == class_id]

        if class_data.empty:
            return TrackStats(
                video_name=self.video_name,
                class_id=class_id,
                class_name=DETECTION_CLASS_NAMES.get(class_id, f"Class_{class_id}"),
                unique_track_ids=0,
                total_detections=0,
                expected_objects=expected_objects,
            )

        return TrackStats(
            video_name=self.video_name,
            class_id=class_id,
            class_name=DETECTION_CLASS_NAMES.get(class_id, f"Class_{class_id}"),
            unique_track_ids=class_data["track_id"].nunique(),
            total_detections=len(class_data),
            expected_objects=expected_objects,
        )

    def analyze_all_classes(self) -> list[TrackStats]:
        """Analyze tracking stability for every known detection class.

        Returns:
            List of :class:`TrackStats` objects, one per class that produced a
            valid result.
        """
        stats = []
        for class_id in DETECTION_CLASS_NAMES.keys():
            result = self.analyze_class(class_id)
            if result:
                stats.append(result)
        return stats

    def get_id_switch_summary(self) -> dict:
        """Return a summary of ID-switch information per class.

        Only classes that have at least one detection are included.

        Returns:
            Dictionary mapping class name to a nested dictionary with keys
            ``unique_ids``, ``expected``, ``extra_ids``, and ``has_switches``.
        """
        summary = {}
        for stat in self.analyze_all_classes():
            if stat.unique_track_ids > 0:
                summary[stat.class_name] = {
                    "unique_ids": stat.unique_track_ids,
                    "expected": stat.expected_objects,
                    "extra_ids": stat.extra_ids,
                    "has_switches": stat.has_id_switches,
                }
        return summary


# =============================================================================
# BATCH TRACKING ANALYZER
# =============================================================================


class BatchTrackingAnalyzer:
    """Analyze tracking data for multiple videos stored in a directory.

    Args:
        mot_dir: Directory containing MOT-format ``.txt`` files.
    """

    def __init__(self, mot_dir: Path) -> None:
        """Initialize the batch analyzer and discover MOT files.

        Args:
            mot_dir: Path to the directory with MOT tracking result files.
        """
        self.mot_dir = mot_dir
        self.mot_files = list(mot_dir.glob("*.txt"))

    def analyze_all(self) -> pd.DataFrame:
        """Analyze every MOT file and return aggregated statistics.

        Returns:
            DataFrame with one row per (video, class) combination, containing
            tracking statistics columns.
        """
        all_stats = []

        for mot_file in self.mot_files:
            analyzer = TrackingAnalyzer(mot_file)
            for stat in analyzer.analyze_all_classes():
                all_stats.append({
                    "video_name": stat.video_name,
                    "class_id": stat.class_id,
                    "class_name": stat.class_name,
                    "unique_track_ids": stat.unique_track_ids,
                    "total_detections": stat.total_detections,
                    "expected_objects": stat.expected_objects,
                    "extra_ids": stat.extra_ids,
                    "has_id_switches": stat.has_id_switches,
                })

        return pd.DataFrame(all_stats)

    def get_id_switch_summary(self) -> pd.DataFrame:
        """Compute aggregated ID-switch statistics grouped by class.

        Returns:
            DataFrame with one row per class and summary columns for unique
            IDs, extra IDs, and the number of videos with switches. Returns an
            empty DataFrame when no data is available.
        """
        df = self.analyze_all()

        if df.empty:
            return pd.DataFrame()

        summary = df.groupby("class_name").agg({
            "unique_track_ids": ["mean", "max", "sum"],
            "extra_ids": ["sum", "mean"],
            "has_id_switches": "sum",
            "video_name": "count",
        }).round(2)

        summary.columns = [
            "avg_unique_ids",
            "max_unique_ids",
            "total_unique_ids",
            "total_extra_ids",
            "avg_extra_ids",
            "videos_with_switches",
            "total_videos",
        ]

        return summary.reset_index()


# =============================================================================
# VISUALIZATION
# =============================================================================


class ValidationVisualizer:
    """Create visualizations for validation results.

    Args:
        output_dir: Directory where generated plot files are saved.
    """

    def __init__(self, output_dir: Path) -> None:
        """Initialize the visualizer and ensure the output directory exists.

        Args:
            output_dir: Path to the directory for saving plots.
        """
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

        plt.style.use("seaborn-v0_8-whitegrid")
        self.figsize = (10, 6)
        self.colors = {
            "skydiver": "#E74C3C",
            "canopy": "#3498DB",
            "positive": "#27AE60",
            "negative": "#E74C3C",
        }

    def plot_error_histogram(
        self,
        signed_errors: list[int],
        event_name: str,
        bins: int = 30,
        show_stats: bool = True,
    ) -> Path:
        """Create a signed-error histogram for a detection event.

        Negative values indicate predictions that are too early; positive
        values indicate predictions that are too late.

        Args:
            signed_errors: List of signed frame errors (prediction - ground
                truth).
            event_name: Human-readable event label used in the title and
                filename.
            bins: Number of histogram bins.
            show_stats: Whether to overlay a statistics text box.

        Returns:
            Path to the saved PNG file.
        """
        fig, ax = plt.subplots(figsize=self.figsize)

        errors = np.array(signed_errors)

        n, bins_edges, patches = ax.hist(errors, bins=bins, edgecolor="white", alpha=0.7)

        for patch, left_edge in zip(patches, bins_edges[:-1]):
            if left_edge < 0:
                patch.set_facecolor(self.colors["negative"])
            else:
                patch.set_facecolor(self.colors["positive"])

        ax.axvline(x=0, color="black", linestyle="--", linewidth=2, label="Ground Truth")

        if show_stats and len(errors) > 0:
            stats_text = (
                f"n = {len(errors)}\n"
                f"MAE = {np.mean(np.abs(errors)):.1f} frames\n"
                f"SD = {np.std(errors):.1f} frames\n"
                f"Median = {np.median(errors):.1f} frames\n"
                f"Bias = {np.mean(errors):+.1f} frames"
            )
            ax.text(
                0.98,
                0.98,
                stats_text,
                transform=ax.transAxes,
                verticalalignment="top",
                horizontalalignment="right",
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
                fontsize=10,
                family="monospace",
            )

        ax.set_xlabel("Frame difference (prediction - ground truth)", fontsize=12)
        ax.set_ylabel("Number of videos", fontsize=12)
        ax.set_title(f"Distribution of detection errors: {event_name}", fontsize=14, fontweight="bold")

        from matplotlib.patches import Patch

        legend_elements = [
            Patch(facecolor=self.colors["negative"], label="Detected too early"),
            Patch(facecolor=self.colors["positive"], label="Detected too late"),
        ]
        ax.legend(handles=legend_elements, loc="upper left")

        plt.tight_layout()

        filename = f"error_histogram_{event_name.lower().replace(' ', '_')}.png"
        filepath = self.output_dir / filename
        fig.savefig(filepath, dpi=150, bbox_inches="tight")
        plt.close(fig)

        return filepath

    def plot_cumulative_accuracy(
        self,
        cumulative_data: pd.DataFrame,
        event_name: str,
        highlight_tolerances: list[int] | None = None,
    ) -> Path:
        """Create a cumulative accuracy curve over increasing tolerance values.

        The plot shows what percentage of predictions fall within ±N frames for
        each N.

        Args:
            cumulative_data: DataFrame with columns ``tolerance`` and
                ``cumulative_accuracy`` as returned by
                :meth:`ErrorStatisticsCalculator.get_cumulative_accuracy`.
            event_name: Human-readable event label used in the title and
                filename.
            highlight_tolerances: Optional list of tolerance values to annotate
                individually on the plot.

        Returns:
            Path to the saved PNG file.
        """
        fig, ax = plt.subplots(figsize=self.figsize)

        ax.plot(
            cumulative_data["tolerance"],
            cumulative_data["cumulative_accuracy"] * 100,
            linewidth=2,
            color="#2C3E50",
        )
        ax.fill_between(
            cumulative_data["tolerance"],
            cumulative_data["cumulative_accuracy"] * 100,
            alpha=0.3,
            color="#3498DB",
        )

        if highlight_tolerances:
            for tol in highlight_tolerances:
                row = cumulative_data[cumulative_data["tolerance"] == tol]
                if not row.empty:
                    acc = row["cumulative_accuracy"].values[0] * 100
                    ax.axvline(x=tol, color="red", linestyle=":", alpha=0.7)
                    ax.scatter([tol], [acc], color="red", s=100, zorder=5)
                    ax.annotate(
                        f"±{tol}f: {acc:.1f}%",
                        xy=(tol, acc),
                        xytext=(tol + 5, acc - 5),
                        fontsize=10,
                        arrowprops=dict(arrowstyle="->", color="red", alpha=0.7),
                    )

        ax.set_xlabel("Tolerance (±frames)", fontsize=12)
        ax.set_ylabel("Cumulative accuracy (%)", fontsize=12)
        ax.set_title(f"Cumulative detection accuracy: {event_name}", fontsize=14, fontweight="bold")
        ax.set_ylim(0, 105)
        ax.set_xlim(0, cumulative_data["tolerance"].max())

        for threshold in [90, 95, 99]:
            ax.axhline(y=threshold, color="gray", linestyle="--", alpha=0.5)
            ax.text(
                cumulative_data["tolerance"].max() * 0.02,
                threshold + 1,
                f"{threshold}%",
                fontsize=9,
                color="gray",
            )

        plt.tight_layout()

        filename = f"cumulative_accuracy_{event_name.lower().replace(' ', '_')}.png"
        filepath = self.output_dir / filename
        fig.savefig(filepath, dpi=150, bbox_inches="tight")
        plt.close(fig)

        return filepath

    def plot_precision_recall_vs_tolerance(
        self,
        metrics_df: pd.DataFrame,
        event_name: str,
    ) -> Path:
        """Plot precision, recall, and F1 score across tolerance thresholds.

        Args:
            metrics_df: DataFrame with columns ``tolerance``, ``precision``,
                ``recall``, and ``f1_score``.
            event_name: Human-readable event label used in the title and
                filename.

        Returns:
            Path to the saved PNG file.
        """
        fig, ax = plt.subplots(figsize=self.figsize)

        ax.plot(
            metrics_df["tolerance"],
            metrics_df["precision"] * 100,
            "o-",
            label="Precision",
            linewidth=2,
            markersize=8,
            color="#E74C3C",
        )
        ax.plot(
            metrics_df["tolerance"],
            metrics_df["recall"] * 100,
            "s-",
            label="Recall",
            linewidth=2,
            markersize=8,
            color="#3498DB",
        )
        ax.plot(
            metrics_df["tolerance"],
            metrics_df["f1_score"] * 100,
            "^-",
            label="F1 Score",
            linewidth=2,
            markersize=8,
            color="#27AE60",
        )

        ax.set_xlabel("Tolerance (±frames)", fontsize=12)
        ax.set_ylabel("Score (%)", fontsize=12)
        ax.set_title(
            f"Precision / Recall vs. tolerance: {event_name}", fontsize=14, fontweight="bold"
        )
        ax.set_ylim(0, 105)
        ax.legend(loc="lower right", fontsize=11)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        filename = f"precision_recall_tolerance_{event_name.lower().replace(' ', '_')}.png"
        filepath = self.output_dir / filename
        fig.savefig(filepath, dpi=150, bbox_inches="tight")
        plt.close(fig)

        return filepath

    def plot_id_switches_summary(self, tracking_summary: pd.DataFrame) -> Path | None:
        """Create an overview of ID switches per detection class.

        Args:
            tracking_summary: DataFrame as returned by
                :meth:`BatchTrackingAnalyzer.get_id_switch_summary`.

        Returns:
            Path to the saved PNG file, or ``None`` when the input DataFrame is
            empty.
        """
        if tracking_summary.empty:
            return None

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        ax1 = axes[0]
        bars1 = ax1.bar(
            tracking_summary["class_name"],
            tracking_summary["avg_unique_ids"],
            color=["#3498DB", "#E74C3C", "#27AE60", "#F39C12"],
            edgecolor="white",
        )
        ax1.axhline(y=1, color="black", linestyle="--", label="Expected (1 ID)")
        ax1.set_ylabel("Average unique track IDs", fontsize=12)
        ax1.set_title("Tracking stability: IDs per class", fontsize=14, fontweight="bold")
        ax1.legend()

        for bar, val in zip(bars1, tracking_summary["avg_unique_ids"]):
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.05,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=10,
            )

        ax2 = axes[1]
        total = tracking_summary["total_videos"].values
        switches = tracking_summary["videos_with_switches"].values

        x = np.arange(len(tracking_summary))
        width = 0.35

        ax2.bar(x - width / 2, total, width, label="Total", color="#BDC3C7")
        ax2.bar(x + width / 2, switches, width, label="With ID switches", color="#E74C3C")

        ax2.set_ylabel("Number of videos", fontsize=12)
        ax2.set_title("Videos with ID switches", fontsize=14, fontweight="bold")
        ax2.set_xticks(x)
        ax2.set_xticklabels(tracking_summary["class_name"])
        ax2.legend()

        plt.tight_layout()

        filepath = self.output_dir / "id_switches_summary.png"
        fig.savefig(filepath, dpi=150, bbox_inches="tight")
        plt.close(fig)

        return filepath

    def plot_combined_histograms(
        self,
        skydiver_errors: list[int],
        canopy_errors: list[int],
    ) -> Path:
        """Create side-by-side histograms for skydiver and canopy detection errors.

        Args:
            skydiver_errors: Signed frame errors for skydiver exit detection.
            canopy_errors: Signed frame errors for canopy opening detection.

        Returns:
            Path to the saved PNG file.
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        for ax, errors, name, color in [
            (axes[0], skydiver_errors, "Skydiver Exit", self.colors["skydiver"]),
            (axes[1], canopy_errors, "Canopy Opening", self.colors["canopy"]),
        ]:
            if errors:
                errors_arr = np.array(errors)
                ax.hist(errors_arr, bins=25, edgecolor="white", alpha=0.7, color=color)
                ax.axvline(x=0, color="black", linestyle="--", linewidth=2)

                stats_text = (
                    f"n = {len(errors_arr)}\n"
                    f"MAE = {np.mean(np.abs(errors_arr)):.1f}\n"
                    f"SD = {np.std(errors_arr):.1f}\n"
                    f"Bias = {np.mean(errors_arr):+.1f}"
                )
                ax.text(
                    0.98,
                    0.98,
                    stats_text,
                    transform=ax.transAxes,
                    va="top",
                    ha="right",
                    fontsize=10,
                    family="monospace",
                    bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
                )

            ax.set_xlabel("Frame difference", fontsize=12)
            ax.set_ylabel("Number of videos", fontsize=12)
            ax.set_title(name, fontsize=14, fontweight="bold")

        plt.suptitle(
            "Distribution of detection errors", fontsize=16, fontweight="bold", y=1.02
        )
        plt.tight_layout()

        filepath = self.output_dir / "combined_error_histograms.png"
        fig.savefig(filepath, dpi=150, bbox_inches="tight")
        plt.close(fig)

        return filepath


# =============================================================================
# REPORT GENERATOR
# =============================================================================


class ValidationReportGenerator:
    """Generate a plain-text summary report of validation results.

    Args:
        output_dir: Directory where the report file is saved.
    """

    def __init__(self, output_dir: Path) -> None:
        """Initialize the report generator.

        Args:
            output_dir: Path to the directory for saving the report.
        """
        self.output_dir = output_dir

    def generate_report(
        self,
        skydiver_stats: ErrorStatistics | None,
        canopy_stats: ErrorStatistics | None,
        skydiver_tolerance_metrics: list[ToleranceMetrics],
        canopy_tolerance_metrics: list[ToleranceMetrics],
        tracking_summary: pd.DataFrame,
        config: dict,
    ) -> Path:
        """Generate a comprehensive validation report and write it to disk.

        Args:
            skydiver_stats: Error statistics for skydiver exit detection, or
                ``None`` if unavailable.
            canopy_stats: Error statistics for canopy opening detection, or
                ``None`` if unavailable.
            skydiver_tolerance_metrics: List of tolerance metrics for skydiver
                exit detection.
            canopy_tolerance_metrics: List of tolerance metrics for canopy
                opening detection.
            tracking_summary: DataFrame from
                :meth:`BatchTrackingAnalyzer.get_id_switch_summary`.
            config: Dictionary of configuration key-value pairs to include in
                the report header.

        Returns:
            Path to the written report text file.
        """
        lines = []
        lines.append("=" * 80)
        lines.append("VALIDATION REPORT - Skydiving Event Detection")
        lines.append("=" * 80)
        lines.append("")

        lines.append("CONFIGURATION")
        lines.append("-" * 40)
        for key, value in config.items():
            lines.append(f"  {key}: {value}")
        lines.append("")

        lines.append("ERROR STATISTICS")
        lines.append("-" * 40)

        for name, stats in [("Skydiver Exit", skydiver_stats), ("Canopy Opening", canopy_stats)]:
            lines.append(f"\n  {name}:")
            if stats:
                lines.append(f"    Samples:     {stats.n_samples}")
                lines.append(f"    MAE:         {stats.mae:.2f} frames")
                lines.append(f"    Std Dev:     {stats.std:.2f} frames")
                lines.append(f"    Median:      {stats.median:.2f} frames")
                lines.append(f"    Bias:        {stats.mean_signed:+.2f} frames")
                lines.append(f"    Range:       [{stats.min_error}, {stats.max_error}] frames")
            else:
                lines.append("    No valid data")

        lines.append("")

        lines.append("PRECISION / RECALL (by Tolerance)")
        lines.append("-" * 40)

        for name, metrics in [
            ("Skydiver Exit", skydiver_tolerance_metrics),
            ("Canopy Opening", canopy_tolerance_metrics),
        ]:
            lines.append(f"\n  {name}:")
            lines.append(
                f"    {'Tol':>6} {'Prec':>8} {'Recall':>8} {'F1':>8} {'TP':>5} {'FP':>5} {'FN':>5}"
            )
            lines.append("    " + "-" * 50)
            for m in metrics:
                lines.append(
                    f"    {m.tolerance:>5}f {m.precision:>8.1%} {m.recall:>8.1%} "
                    f"{m.f1_score:>8.1%} {m.true_positives:>5} {m.false_positives:>5} {m.false_negatives:>5}"
                )

        lines.append("")

        lines.append("TRACKING STABILITY (ID Switches)")
        lines.append("-" * 40)

        if not tracking_summary.empty:
            for _, row in tracking_summary.iterrows():
                lines.append(f"\n  {row['class_name']}:")
                lines.append(f"    Avg unique IDs:       {row['avg_unique_ids']:.2f}")
                lines.append(f"    Max unique IDs:       {row['max_unique_ids']}")
                lines.append(
                    f"    Videos with switches: {int(row['videos_with_switches'])} / {int(row['total_videos'])}"
                )
        else:
            lines.append("  No tracking data available")

        lines.append("")
        lines.append("=" * 80)
        lines.append("END OF REPORT")
        lines.append("=" * 80)

        report_path = self.output_dir / "validation_report.txt"
        report_path.write_text("\n".join(lines), encoding="utf-8")

        return report_path
