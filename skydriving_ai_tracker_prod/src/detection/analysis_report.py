"""Interactive HTML analysis report for Experiment 1 validation results.

Generates a self-contained HTML report showing:
- Summary statistics (MAE, detection rate, false negatives)
- Sortable results table (worst predictions first)
- Per-video expandable cards with timeline SVG and event images
- Toggle between Exit and Canopy event types

Usage::

    from src.detection.analysis_report import run_analysis

    html_path = run_analysis(
        results_dir=Path("results/detection_events/runs/.../fold1_ravenna/ravenna"),
        worst_n=20,
    )
"""

from __future__ import annotations

import base64
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd


# =============================================================================
# DATA CLASSES
# =============================================================================


@dataclass
class VideoAnalysis:
    """Aggregated analysis data for a single video."""

    video_name: str
    total_frames: int
    fps: float
    # Exit event
    exit_predicted: int | None
    exit_gt: int | None
    exit_error: int | None
    exit_abs_error: int | None
    exit_avg_conf: float | None
    # Canopy event
    canopy_predicted: int | None
    canopy_gt: int | None
    canopy_error: int | None
    canopy_abs_error: int | None
    canopy_avg_conf: float | None
    # --- Fields with defaults (must come after non-default fields) ---
    # Error in seconds (computed from abs_error / fps)
    exit_error_seconds: float | None = None
    canopy_error_seconds: float | None = None
    # Images (base64-encoded JPEG)
    exit_image_b64: str | None = None
    canopy_image_b64: str | None = None
    # MOT confidence data: list of (frame, max_confidence) per class
    # Used for confidence curve in timeline SVG
    exit_conf_curve: list[tuple[int, float]] | None = None
    canopy_conf_curve: list[tuple[int, float]] | None = None

    def get_field(self, event_type: str, field: str) -> int | float | None:
        """Get a field value for the given event type.

        Args:
            event_type: "exit" or "canopy".
            field: One of "predicted", "gt", "error", "abs_error", "avg_conf".

        Returns:
            The field value, or None if not available.
        """
        return getattr(self, f"{event_type}_{field}", None)

    def sort_key(self, event_type: str) -> float:
        """Sort key for ordering by worst error (descending).

        False negatives (no prediction) get infinity so they sort first.
        """
        val = self.get_field(event_type, "abs_error")
        if val is None:
            # FN if GT exists but no prediction
            if self.get_field(event_type, "gt") is not None:
                return float("inf")
            return -1.0  # No GT either — skip
        return float(val)


@dataclass
class SummaryStats:
    """Aggregate statistics for an event type across all videos."""

    total_videos: int
    detected: int
    detection_rate: float
    mae: float
    median_error: float
    std_error: float
    max_error: int
    false_negatives: int
    mae_seconds: float = 0.0
    median_error_seconds: float = 0.0


# =============================================================================
# DATA LOADING
# =============================================================================


def load_fold_data(results_dir: Path) -> list[VideoAnalysis]:
    """Load all validation data from a fold results directory.

    Reads ``csv_data/detailed_results.csv`` and ``csv_data/raw_results.csv``,
    merges them, and loads event images as base64.

    Args:
        results_dir: Path to fold directory, e.g.
            ``results/detection_events/runs/.../final_n/fold1_ravenna/ravenna/``.

    Returns:
        List of :class:`VideoAnalysis` objects, one per video.

    Raises:
        FileNotFoundError: If required CSV files are missing.
    """
    csv_dir = results_dir / "csv_data"
    detailed_csv = csv_dir / "detailed_results.csv"
    raw_csv = csv_dir / "raw_results.csv"

    if not detailed_csv.exists():
        raise FileNotFoundError(f"Missing: {detailed_csv}")
    if not raw_csv.exists():
        raise FileNotFoundError(f"Missing: {raw_csv}")

    df_detailed = pd.read_csv(detailed_csv)
    df_raw = pd.read_csv(raw_csv)

    # Merge on video_name
    df = df_detailed.merge(df_raw[["video_name", "total_frames", "fps",
                                    "exit_avg_conf", "canopy_avg_conf"]],
                           on="video_name", how="left")

    images_dir = results_dir / "event_images"

    analyses: list[VideoAnalysis] = []
    for _, row in df.iterrows():
        video_name = str(row["video_name"])

        # Parse values (handle NaN)
        def _int_or_none(val: object) -> int | None:
            if pd.isna(val):
                return None
            return int(float(val))

        def _float_or_none(val: object) -> float | None:
            if pd.isna(val):
                return None
            return float(val)

        va = VideoAnalysis(
            video_name=video_name,
            total_frames=int(row.get("total_frames", 0)),
            fps=float(row.get("fps", 120.0)),
            exit_predicted=_int_or_none(row["skydiver_predicted"]),
            exit_gt=_int_or_none(row["skydiver_gt"]),
            exit_error=_int_or_none(row["skydiver_error"]),
            exit_abs_error=_int_or_none(row["skydiver_abs_error"]),
            exit_avg_conf=_float_or_none(row.get("exit_avg_conf")),
            canopy_predicted=_int_or_none(row["canopy_predicted"]),
            canopy_gt=_int_or_none(row["canopy_gt"]),
            canopy_error=_int_or_none(row["canopy_error"]),
            canopy_abs_error=_int_or_none(row["canopy_abs_error"]),
            canopy_avg_conf=_float_or_none(row.get("canopy_avg_conf")),
        )

        # Compute error in seconds
        fps = va.fps if va.fps > 0 else 120.0
        if va.exit_abs_error is not None:
            va.exit_error_seconds = va.exit_abs_error / fps
        if va.canopy_abs_error is not None:
            va.canopy_error_seconds = va.canopy_abs_error / fps

        # Load event images as base64
        va.exit_image_b64 = _load_image_b64(images_dir, video_name, "skydiver")
        va.canopy_image_b64 = _load_image_b64(images_dir, video_name, "canopy")

        # Load MOT confidence curves
        mot_dir = results_dir / "mot_data"
        va.exit_conf_curve = _load_mot_conf_curve(mot_dir, video_name, class_id=2)  # Skydiver
        va.canopy_conf_curve = _load_mot_conf_curve(mot_dir, video_name, class_id=3)  # Canopy

        analyses.append(va)

    return analyses


def _load_image_b64(images_dir: Path, video_name: str, event_type: str) -> str | None:
    """Load an event image as base64 string.

    Args:
        images_dir: Path to ``event_images/`` directory.
        video_name: Video name (e.g. ``1_101``).
        event_type: ``skydiver`` or ``canopy``.

    Returns:
        Base64-encoded JPEG string, or None if no image found.
    """
    if not images_dir.exists():
        return None

    matches = list(images_dir.glob(f"{video_name}_{event_type}_frame*.jpg"))
    if not matches:
        return None

    # Take the first match
    img_path = matches[0]
    img_bytes = img_path.read_bytes()
    return base64.b64encode(img_bytes).decode("ascii")


def _load_mot_conf_curve(
    mot_dir: Path,
    video_name: str,
    class_id: int,
    subsample: int = 10,
) -> list[tuple[int, float]] | None:
    """Load per-frame max confidence for a class from MOT data.

    Reads the MOT file, filters to the given class_id, and returns the
    maximum confidence per frame (subsampled for SVG performance).

    Args:
        mot_dir: Path to ``mot_data/`` directory.
        video_name: Video name (e.g. ``1_101``).
        class_id: Detection class ID (2=Skydiver, 3=Canopy).
        subsample: Only keep every N-th frame for the curve.

    Returns:
        List of ``(frame, max_confidence)`` tuples, or None if no data.
    """
    if not mot_dir.exists():
        return None

    mot_file = mot_dir / f"{video_name}.txt"
    if not mot_file.exists():
        return None

    try:
        # MOT format: frame, track_id, x1, y1, w, h, conf, class_id, -1, -1
        df = pd.read_csv(
            mot_file,
            header=None,
            names=["frame", "track_id", "x1", "y1", "w", "h", "conf", "cls", "d1", "d2"],
        )
        df_cls = df[df["cls"] == class_id]
        if df_cls.empty:
            return None

        # Max confidence per frame
        grouped = df_cls.groupby("frame")["conf"].max().sort_index()

        # Subsample for SVG performance
        curve: list[tuple[int, float]] = []
        for i, (frame, conf) in enumerate(grouped.items()):
            if i % subsample == 0:
                curve.append((int(frame), float(conf)))

        return curve if curve else None
    except Exception:
        return None


# =============================================================================
# SUMMARY STATISTICS
# =============================================================================


def compute_summary(analyses: list[VideoAnalysis], event_type: str) -> SummaryStats:
    """Compute aggregate statistics for an event type.

    Args:
        analyses: All video analyses from the fold.
        event_type: ``"exit"`` or ``"canopy"``.

    Returns:
        :class:`SummaryStats` with aggregate metrics.
    """
    errors: list[float] = []
    errors_seconds: list[float] = []
    detected = 0
    false_negatives = 0
    total_with_gt = 0

    for va in analyses:
        gt = va.get_field(event_type, "gt")
        pred = va.get_field(event_type, "predicted")
        abs_err = va.get_field(event_type, "abs_error")
        err_sec = getattr(va, f"{event_type}_error_seconds", None)

        if gt is None:
            continue  # No ground truth for this event
        total_with_gt += 1

        if pred is not None and abs_err is not None:
            detected += 1
            errors.append(float(abs_err))
            if err_sec is not None:
                errors_seconds.append(float(err_sec))
        else:
            false_negatives += 1

    if errors:
        mae = sum(errors) / len(errors)
        sorted_errors = sorted(errors)
        n = len(sorted_errors)
        median_error = sorted_errors[n // 2] if n % 2 == 1 else (sorted_errors[n // 2 - 1] + sorted_errors[n // 2]) / 2
        std_error = math.sqrt(sum((e - mae) ** 2 for e in errors) / max(len(errors) - 1, 1))
        max_error = int(max(errors))
    else:
        mae = median_error = std_error = 0.0
        max_error = 0

    if errors_seconds:
        mae_seconds = sum(errors_seconds) / len(errors_seconds)
        sorted_sec = sorted(errors_seconds)
        ns = len(sorted_sec)
        median_error_seconds = sorted_sec[ns // 2] if ns % 2 == 1 else (sorted_sec[ns // 2 - 1] + sorted_sec[ns // 2]) / 2
    else:
        mae_seconds = median_error_seconds = 0.0

    return SummaryStats(
        total_videos=total_with_gt,
        detected=detected,
        detection_rate=detected / max(total_with_gt, 1),
        mae=mae,
        median_error=median_error,
        std_error=std_error,
        max_error=max_error,
        false_negatives=false_negatives,
        mae_seconds=mae_seconds,
        median_error_seconds=median_error_seconds,
    )


# =============================================================================
# SVG TIMELINE RENDERING
# =============================================================================


def _render_timeline_svg(
    video: VideoAnalysis,
    event_type: str,
    threshold: float = 0.0,
    width: int = 700,
    height: int = 180,
) -> str:
    """Render an inline SVG timeline for one video.

    Shows GT marker (green), predicted marker (red/orange), the error
    span between them, and a confidence curve with threshold line.

    Args:
        video: The video analysis data.
        event_type: ``"exit"`` or ``"canopy"``.
        threshold: Confidence threshold line to draw (e.g. 0.70).
        width: SVG width in pixels.
        height: SVG height in pixels.

    Returns:
        SVG markup string.
    """
    total = max(video.total_frames, 1)
    margin_left = 35
    margin_right = 10
    usable_w = width - margin_left - margin_right

    # Layout: confidence chart on top, timeline bar below
    chart_top = 25
    chart_h = 80
    chart_bottom = chart_top + chart_h
    bar_y = chart_bottom + 15
    bar_h = 10

    gt = video.get_field(event_type, "gt")
    pred = video.get_field(event_type, "predicted")
    conf = video.get_field(event_type, "avg_conf")
    error = video.get_field(event_type, "error")
    conf_curve = getattr(video, f"{event_type}_conf_curve", None)

    def frame_to_x(frame: int | float) -> float:
        return margin_left + (frame / total) * usable_w

    def conf_to_y(c: float) -> float:
        """Map confidence [0, 1] to Y coordinate (inverted: 1=top, 0=bottom)."""
        return chart_bottom - (c * chart_h)

    parts: list[str] = []
    parts.append(f'<svg width="{width}" height="{height}" xmlns="http://www.w3.org/2000/svg">')

    # ── Confidence Chart Area ──
    # Chart background
    parts.append(f'  <rect x="{margin_left}" y="{chart_top}" width="{usable_w}" '
                 f'height="{chart_h}" fill="#fafafa" stroke="#e0e0e0" stroke-width="0.5" />')

    # Y-axis labels (confidence)
    for c_val in [0.0, 0.25, 0.5, 0.75, 1.0]:
        cy = conf_to_y(c_val)
        parts.append(f'  <text x="{margin_left - 4}" y="{cy + 3:.1f}" text-anchor="end" '
                     f'font-size="9" fill="#aaa">{c_val:.2f}</text>')
        parts.append(f'  <line x1="{margin_left}" y1="{cy:.1f}" '
                     f'x2="{margin_left + usable_w}" y2="{cy:.1f}" '
                     f'stroke="#eee" stroke-width="0.5" />')

    # Threshold line (dashed)
    if threshold > 0:
        ty = conf_to_y(threshold)
        parts.append(f'  <line x1="{margin_left}" y1="{ty:.1f}" '
                     f'x2="{margin_left + usable_w}" y2="{ty:.1f}" '
                     f'stroke="#E91E63" stroke-width="1.5" stroke-dasharray="6,3" />')
        parts.append(f'  <text x="{margin_left + usable_w + 2}" y="{ty + 3:.1f}" '
                     f'font-size="9" font-weight="bold" fill="#E91E63">{threshold:.2f}</text>')

    # Confidence curve (polyline)
    if conf_curve:
        points: list[str] = []
        for frame, c in conf_curve:
            x = frame_to_x(frame)
            y = conf_to_y(c)
            points.append(f"{x:.1f},{y:.1f}")
        if points:
            # Filled area under curve
            first_x = frame_to_x(conf_curve[0][0])
            last_x = frame_to_x(conf_curve[-1][0])
            fill_points = (f"{first_x:.1f},{chart_bottom:.1f} "
                           + " ".join(points)
                           + f" {last_x:.1f},{chart_bottom:.1f}")
            parts.append(f'  <polygon points="{fill_points}" '
                         f'fill="rgba(33, 150, 243, 0.15)" />')
            # Line
            parts.append(f'  <polyline points="{" ".join(points)}" '
                         f'fill="none" stroke="#2196F3" stroke-width="1.2" />')

    # Y-axis title
    parts.append(f'  <text x="10" y="{chart_top + chart_h / 2}" '
                 f'font-size="10" fill="#888" '
                 f'transform="rotate(-90, 10, {chart_top + chart_h / 2})" '
                 f'text-anchor="middle">Confidence</text>')

    # ── Timeline Bar ──
    parts.append(f'  <rect x="{margin_left}" y="{bar_y}" width="{usable_w}" '
                 f'height="{bar_h}" rx="3" fill="#e0e0e0" />')

    # Frame axis labels
    for frac in [0.0, 0.25, 0.5, 0.75, 1.0]:
        frame = int(frac * total)
        x = frame_to_x(frame)
        parts.append(f'  <text x="{x:.1f}" y="{height - 2}" text-anchor="middle" '
                     f'font-size="9" fill="#888">{frame}</text>')
        # Vertical grid line through both chart and bar
        parts.append(f'  <line x1="{x:.1f}" y1="{bar_y}" x2="{x:.1f}" '
                     f'y2="{bar_y + bar_h}" stroke="#ccc" stroke-width="0.5" />')

    # Error span (colored rectangle between GT and predicted)
    if gt is not None and pred is not None:
        x1 = frame_to_x(min(gt, pred))
        x2 = frame_to_x(max(gt, pred))
        abs_err = abs(pred - gt)
        if abs_err <= 15:
            span_color = "rgba(76, 175, 80, 0.3)"
        elif abs_err <= 30:
            span_color = "rgba(255, 193, 7, 0.3)"
        elif abs_err <= 60:
            span_color = "rgba(255, 152, 0, 0.3)"
        else:
            span_color = "rgba(244, 67, 54, 0.3)"
        parts.append(f'  <rect x="{x1:.1f}" y="{bar_y - 3}" '
                     f'width="{max(x2 - x1, 1):.1f}" height="{bar_h + 6}" '
                     f'fill="{span_color}" />')

    # GT marker (green triangle pointing down into bar)
    if gt is not None:
        gx = frame_to_x(gt)
        parts.append(f'  <polygon points="{gx:.1f},{bar_y - 2} {gx - 5:.1f},{bar_y - 10} '
                     f'{gx + 5:.1f},{bar_y - 10}" fill="#4CAF50" />')
        # Vertical line through chart
        parts.append(f'  <line x1="{gx:.1f}" y1="{chart_top}" x2="{gx:.1f}" '
                     f'y2="{bar_y - 2}" stroke="#4CAF50" stroke-width="1" stroke-dasharray="3,2" />')

    # Predicted marker (triangle pointing up from below bar) or FN label
    if pred is not None:
        px = frame_to_x(pred)
        pred_color = "#F44336" if (error is not None and abs(error) > 30) else "#FF9800"
        parts.append(f'  <polygon points="{px:.1f},{bar_y + bar_h + 2} '
                     f'{px - 5:.1f},{bar_y + bar_h + 10} '
                     f'{px + 5:.1f},{bar_y + bar_h + 10}" fill="{pred_color}" />')
        conf_label = f" ({conf:.2f})" if conf is not None else ""
        parts.append(f'  <text x="{px:.1f}" y="{bar_y + bar_h + 22}" text-anchor="middle" '
                     f'font-size="9" font-weight="bold" fill="{pred_color}">'
                     f'Pred {pred}{conf_label}</text>')
        # Vertical line through chart
        parts.append(f'  <line x1="{px:.1f}" y1="{chart_top}" x2="{px:.1f}" '
                     f'y2="{bar_y + bar_h + 2}" stroke="{pred_color}" '
                     f'stroke-width="1" stroke-dasharray="3,2" />')
    elif gt is not None:
        parts.append(f'  <text x="{margin_left + usable_w / 2:.1f}" y="{bar_y + bar_h + 20}" '
                     f'text-anchor="middle" font-size="12" font-weight="bold" '
                     f'fill="#B71C1C">NOT DETECTED</text>')

    # GT label below
    if gt is not None:
        gx = frame_to_x(gt)
        # Adjust label position to avoid overlap with predicted label
        label_y = bar_y - 12
        parts.append(f'  <text x="{gx:.1f}" y="{label_y}" text-anchor="middle" '
                     f'font-size="9" font-weight="bold" fill="#4CAF50">GT {gt}</text>')

    # Legend (top-right)
    lx = margin_left + usable_w - 200
    parts.append(f'  <circle cx="{lx}" cy="12" r="4" fill="#4CAF50" />')
    parts.append(f'  <text x="{lx + 7}" y="15" font-size="9" fill="#666">Ground Truth</text>')
    parts.append(f'  <circle cx="{lx + 80}" cy="12" r="4" fill="#FF9800" />')
    parts.append(f'  <text x="{lx + 87}" y="15" font-size="9" fill="#666">Predicted</text>')
    if threshold > 0:
        parts.append(f'  <line x1="{lx + 145}" y1="12" x2="{lx + 160}" y2="12" '
                     f'stroke="#E91E63" stroke-width="1.5" stroke-dasharray="4,2" />')
        parts.append(f'  <text x="{lx + 163}" y="15" font-size="9" fill="#666">Threshold</text>')

    parts.append("</svg>")
    return "\n".join(parts)


# =============================================================================
# HTML GENERATION
# =============================================================================


def _error_color_class(abs_error: int | None, has_gt: bool) -> str:
    """Return a CSS class name based on error severity."""
    if abs_error is None:
        return "error-fn" if has_gt else "error-na"
    if abs_error <= 15:
        return "error-good"
    if abs_error <= 30:
        return "error-ok"
    if abs_error <= 60:
        return "error-warn"
    return "error-bad"


def _error_badge(abs_error: int | None, has_gt: bool) -> str:
    """Return an HTML badge string for error display."""
    if abs_error is None:
        if has_gt:
            return '<span class="badge error-fn">FN</span>'
        return '<span class="badge error-na">N/A</span>'
    cls = _error_color_class(abs_error, has_gt)
    return f'<span class="badge {cls}">{abs_error}f</span>'


def generate_analysis_html(
    analyses: list[VideoAnalysis],
    output_path: Path,
    fold_name: str = "",
    exit_threshold: float = 0.70,
    canopy_threshold: float = 0.45,
) -> Path:
    """Generate a self-contained interactive HTML analysis report.

    Both exit and canopy data are embedded as JSON; the user can toggle
    between them in the browser.

    Args:
        analyses: All video analyses from the fold.
        output_path: Where to write the HTML file.
        fold_name: Display name for the fold (e.g. ``fold1_ravenna``).
        exit_threshold: Confidence threshold for exit (skydiver) detection.
        canopy_threshold: Confidence threshold for canopy detection.

    Returns:
        Path to the generated HTML file.
    """
    exit_summary = compute_summary(analyses, "exit")
    canopy_summary = compute_summary(analyses, "canopy")

    # Pre-render SVG timelines
    exit_svgs: dict[str, str] = {}
    canopy_svgs: dict[str, str] = {}
    for va in analyses:
        exit_svgs[va.video_name] = _render_timeline_svg(va, "exit", threshold=exit_threshold)
        canopy_svgs[va.video_name] = _render_timeline_svg(va, "canopy", threshold=canopy_threshold)

    # Build JSON data for JS
    json_data: list[dict] = []
    for va in analyses:
        d = {
            "video_name": va.video_name,
            "total_frames": va.total_frames,
            "fps": va.fps,
            "exit_predicted": va.exit_predicted,
            "exit_gt": va.exit_gt,
            "exit_error": va.exit_error,
            "exit_abs_error": va.exit_abs_error,
            "exit_avg_conf": va.exit_avg_conf,
            "canopy_predicted": va.canopy_predicted,
            "canopy_gt": va.canopy_gt,
            "canopy_error": va.canopy_error,
            "canopy_abs_error": va.canopy_abs_error,
            "canopy_avg_conf": va.canopy_avg_conf,
            "exit_error_seconds": va.exit_error_seconds,
            "canopy_error_seconds": va.canopy_error_seconds,
            "exit_sort_key": va.sort_key("exit"),
            "canopy_sort_key": va.sort_key("canopy"),
        }
        json_data.append(d)

    parts: list[str] = []

    # ── HEAD ──
    parts.append("""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Experiment 1 — Event Detection Analysis</title>
<style>
:root {
    --bg: #f5f5f5;
    --card-bg: #fff;
    --text: #333;
    --border: #ddd;
    --green: #4CAF50;
    --yellow: #FFC107;
    --orange: #FF9800;
    --red: #F44336;
    --dark-red: #B71C1C;
}
* { box-sizing: border-box; margin: 0; padding: 0; }
body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
       background: var(--bg); color: var(--text); padding: 20px; max-width: 1200px; margin: 0 auto; }
h1 { font-size: 1.6em; margin-bottom: 4px; }
.subtitle { color: #666; font-size: 0.95em; margin-bottom: 20px; }

/* Controls */
.controls { display: flex; gap: 16px; align-items: center; flex-wrap: wrap;
            background: var(--card-bg); border: 1px solid var(--border); border-radius: 8px;
            padding: 12px 16px; margin-bottom: 20px; }
.controls label { font-weight: 600; font-size: 0.85em; color: #555; }
.controls select, .controls input { padding: 4px 8px; border: 1px solid var(--border);
                                      border-radius: 4px; font-size: 0.9em; }
.controls button { padding: 6px 14px; border: 1px solid var(--border); border-radius: 4px;
                   background: var(--card-bg); cursor: pointer; font-size: 0.85em; }
.controls button:hover { background: #eee; }
.toggle-btn { padding: 6px 16px; border: 2px solid var(--border); border-radius: 20px;
              background: var(--card-bg); cursor: pointer; font-weight: 600; font-size: 0.9em; }
.toggle-btn.active { background: #1976D2; color: #fff; border-color: #1976D2; }

/* Summary */
.summary-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
                gap: 12px; margin-bottom: 20px; }
.stat-card { background: var(--card-bg); border: 1px solid var(--border); border-radius: 8px;
             padding: 14px; text-align: center; }
.stat-card .value { font-size: 1.8em; font-weight: 700; }
.stat-card .label { font-size: 0.8em; color: #888; margin-top: 2px; }
.stat-good { color: var(--green); }
.stat-warn { color: var(--orange); }
.stat-bad { color: var(--red); }

/* Table */
.results-table { width: 100%; border-collapse: collapse; background: var(--card-bg);
                 border: 1px solid var(--border); border-radius: 8px; margin-bottom: 20px;
                 font-size: 0.85em; overflow: hidden; }
.results-table th { background: #f0f0f0; padding: 10px 12px; text-align: left;
                    cursor: pointer; user-select: none; font-weight: 600; position: sticky; top: 0; }
.results-table th:hover { background: #e0e0e0; }
.results-table td { padding: 8px 12px; border-top: 1px solid #eee; }
.results-table tr:hover { background: #f8f8f8; cursor: pointer; }
.results-table tr.row-good { border-left: 3px solid var(--green); }
.results-table tr.row-ok { border-left: 3px solid var(--yellow); }
.results-table tr.row-warn { border-left: 3px solid var(--orange); }
.results-table tr.row-bad { border-left: 3px solid var(--red); }
.results-table tr.row-fn { border-left: 3px solid var(--dark-red); background: #fff5f5; }

/* Badges */
.badge { display: inline-block; padding: 2px 8px; border-radius: 12px;
         font-size: 0.8em; font-weight: 600; color: #fff; }
.error-good { background: var(--green); }
.error-ok { background: var(--yellow); color: #333; }
.error-warn { background: var(--orange); }
.error-bad { background: var(--red); }
.error-fn { background: var(--dark-red); }
.error-na { background: #999; }

/* Video Cards */
.video-card { background: var(--card-bg); border: 1px solid var(--border); border-radius: 8px;
              margin-bottom: 10px; overflow: hidden; }
.card-header { display: flex; align-items: center; gap: 12px; padding: 12px 16px;
               cursor: pointer; user-select: none; }
.card-header:hover { background: #fafafa; }
.card-header .video-name { font-weight: 700; font-size: 1em; min-width: 80px; }
.card-header .card-meta { font-size: 0.85em; color: #666; }
.card-header .arrow { margin-left: auto; transition: transform 0.2s; font-size: 1.2em; color: #999; }
.card-header .arrow.open { transform: rotate(90deg); }
.card-body { display: none; padding: 16px; border-top: 1px solid var(--border); }
.card-body.open { display: block; }
.card-body .timeline-container { margin-bottom: 16px; }
.card-body .event-image { max-width: 800px; border-radius: 6px; cursor: pointer;
                          border: 1px solid var(--border); }
.card-body .detail-table { font-size: 0.85em; margin-top: 12px; }
.card-body .detail-table td { padding: 4px 12px 4px 0; }
.card-body .detail-table td:first-child { font-weight: 600; color: #666; }

/* Lightbox */
.lightbox { display: none; position: fixed; top: 0; left: 0; width: 100%; height: 100%;
            background: rgba(0,0,0,0.85); z-index: 1000; justify-content: center;
            align-items: center; cursor: pointer; }
.lightbox.active { display: flex; }
.lightbox img { max-width: 95%; max-height: 95%; border-radius: 4px; }

/* Filter info */
.filter-info { font-size: 0.85em; color: #888; margin-bottom: 10px; }
</style>
</head>
<body>
""")

    # ── HEADER ──
    parts.append(f"""
<h1>Experiment 1 — Event Detection Analysis</h1>
<p class="subtitle">{fold_name} &nbsp;|&nbsp; {len(analyses)} videos</p>
""")

    # ── CONTROLS ──
    parts.append("""
<div class="controls">
    <div>
        <button class="toggle-btn active" id="btn-exit" onclick="switchEvent('exit')">Exit</button>
        <button class="toggle-btn" id="btn-canopy" onclick="switchEvent('canopy')">Canopy</button>
    </div>
    <div>
        <label>Sort:</label>
        <select id="sort-select" onchange="applySort()">
            <option value="error_desc">Worst Error First</option>
            <option value="error_asc">Best Error First</option>
            <option value="name">Video Name</option>
            <option value="conf_asc">Lowest Confidence</option>
        </select>
    </div>
    <div>
        <label>Show top:</label>
        <input type="number" id="worst-n" value="999" min="1" max="999"
               style="width:60px" onchange="applyFilter()">
    </div>
    <div>
        <label>Min error:</label>
        <input type="number" id="min-error" value="0" min="0"
               style="width:60px" onchange="applyFilter()">
    </div>
    <div>
        <button onclick="expandAll()">Expand All</button>
        <button onclick="collapseAll()">Collapse All</button>
    </div>
</div>
""")

    # ── SUMMARY (placeholder, filled by JS) ──
    parts.append('<div class="summary-grid" id="summary-grid"></div>')

    # ── FILTER INFO ──
    parts.append('<p class="filter-info" id="filter-info"></p>')

    # ── TABLE ──
    parts.append("""
<div style="max-height: 400px; overflow-y: auto; margin-bottom: 20px;">
<table class="results-table" id="results-table">
<thead>
<tr>
    <th onclick="sortTable('name')">Video</th>
    <th onclick="sortTable('gt')">GT Frame</th>
    <th onclick="sortTable('predicted')">Predicted</th>
    <th onclick="sortTable('error')">Error (f)</th>
    <th onclick="sortTable('abs_error')">Abs Error (f)</th>
    <th onclick="sortTable('error_sec')">Error (s)</th>
    <th onclick="sortTable('conf')">Confidence</th>
    <th>Status</th>
</tr>
</thead>
<tbody id="table-body"></tbody>
</table>
</div>
""")

    # ── VIDEO CARDS CONTAINER ──
    parts.append('<div id="cards-container">')

    # Generate all cards (hidden by default, JS controls visibility)
    for va in analyses:
        vid = va.video_name
        exit_svg = exit_svgs[vid]
        canopy_svg = canopy_svgs[vid]

        # Error badges for header
        exit_badge = _error_badge(va.exit_abs_error, va.exit_gt is not None)
        canopy_badge = _error_badge(va.canopy_abs_error, va.canopy_gt is not None)

        exit_conf_str = f"{va.exit_avg_conf:.3f}" if va.exit_avg_conf is not None else "—"
        canopy_conf_str = f"{va.canopy_avg_conf:.3f}" if va.canopy_avg_conf is not None else "—"

        # Detail table rows for both event types
        def _detail_rows(event_type: str) -> str:
            gt = va.get_field(event_type, "gt")
            pred = va.get_field(event_type, "predicted")
            err = va.get_field(event_type, "error")
            abs_err = va.get_field(event_type, "abs_error")
            conf = va.get_field(event_type, "avg_conf")
            gt_sec = f"{gt / va.fps:.2f}s" if gt is not None and va.fps > 0 else "—"
            pred_sec = f"{pred / va.fps:.2f}s" if pred is not None and va.fps > 0 else "—"
            return f"""
            <table class="detail-table">
            <tr><td>Ground Truth</td><td>{gt if gt is not None else "—"} ({gt_sec})</td></tr>
            <tr><td>Predicted</td><td>{pred if pred is not None else "NOT DETECTED"} ({pred_sec})</td></tr>
            <tr><td>Error (signed)</td><td>{f"{err:+d}" if err is not None else "—"} frames</td></tr>
            <tr><td>Absolute Error</td><td>{abs_err if abs_err is not None else "—"} frames</td></tr>
            <tr><td>Avg Confidence</td><td>{f"{conf:.4f}" if conf is not None else "—"}</td></tr>
            <tr><td>Total Frames</td><td>{va.total_frames} ({va.total_frames / va.fps:.1f}s @ {va.fps:.0f} FPS)</td></tr>
            </table>"""

        # Image tags
        exit_img = (f'<img class="event-image" src="data:image/jpeg;base64,{va.exit_image_b64}" '
                    f'onclick="openLightbox(this.src)" alt="Exit event">'
                    if va.exit_image_b64 else '<p style="color:#999">No event image available</p>')
        canopy_img = (f'<img class="event-image" src="data:image/jpeg;base64,{va.canopy_image_b64}" '
                      f'onclick="openLightbox(this.src)" alt="Canopy event">'
                      if va.canopy_image_b64 else '<p style="color:#999">No event image available</p>')

        parts.append(f"""
<div class="video-card" id="card-{vid}" data-video="{vid}">
    <div class="card-header" onclick="toggleCard('{vid}')">
        <span class="video-name">{vid}</span>
        <span class="card-badge-exit">{exit_badge}</span>
        <span class="card-badge-canopy" style="display:none">{canopy_badge}</span>
        <span class="card-meta card-meta-exit">conf: {exit_conf_str}</span>
        <span class="card-meta card-meta-canopy" style="display:none">conf: {canopy_conf_str}</span>
        <span class="arrow" id="arrow-{vid}">&#9654;</span>
    </div>
    <div class="card-body" id="body-{vid}">
        <div class="timeline-container timeline-exit">{exit_svg}</div>
        <div class="timeline-container timeline-canopy" style="display:none">{canopy_svg}</div>
        <div class="image-exit">{exit_img}</div>
        <div class="image-canopy" style="display:none">{canopy_img}</div>
        <div class="details-exit">{_detail_rows("exit")}</div>
        <div class="details-canopy" style="display:none">{_detail_rows("canopy")}</div>
    </div>
</div>
""")

    parts.append("</div>")  # end cards-container

    # ── LIGHTBOX ──
    parts.append("""
<div class="lightbox" id="lightbox" onclick="closeLightbox()">
    <img id="lightbox-img" src="" alt="Full size">
</div>
""")

    # ── JAVASCRIPT ──
    json_str = json.dumps(json_data, ensure_ascii=False)
    exit_summary_json = json.dumps(asdict(exit_summary))
    canopy_summary_json = json.dumps(asdict(canopy_summary))

    parts.append(f"""
<script>
const ALL_DATA = {json_str};
const SUMMARIES = {{ exit: {exit_summary_json}, canopy: {canopy_summary_json} }};
let currentEvent = "exit";

function switchEvent(eventType) {{
    currentEvent = eventType;
    document.getElementById("btn-exit").classList.toggle("active", eventType === "exit");
    document.getElementById("btn-canopy").classList.toggle("active", eventType === "canopy");

    // Toggle card content visibility
    document.querySelectorAll(".card-badge-exit, .card-meta-exit, .timeline-exit, .image-exit, .details-exit")
        .forEach(el => el.style.display = eventType === "exit" ? "" : "none");
    document.querySelectorAll(".card-badge-canopy, .card-meta-canopy, .timeline-canopy, .image-canopy, .details-canopy")
        .forEach(el => el.style.display = eventType === "canopy" ? "" : "none");

    renderSummary();
    renderTable();
    applySort();
}}

function renderSummary() {{
    const s = SUMMARIES[currentEvent];
    const rateClass = s.detection_rate >= 0.95 ? "stat-good" : s.detection_rate >= 0.8 ? "stat-warn" : "stat-bad";
    const maeClass = s.mae <= 15 ? "stat-good" : s.mae <= 30 ? "stat-warn" : "stat-bad";
    document.getElementById("summary-grid").innerHTML = `
        <div class="stat-card"><div class="value">${{s.total_videos}}</div><div class="label">Total Videos</div></div>
        <div class="stat-card"><div class="value ${{rateClass}}">${{(s.detection_rate*100).toFixed(1)}}%</div><div class="label">Detection Rate</div></div>
        <div class="stat-card"><div class="value ${{maeClass}}">${{s.mae.toFixed(1)}}</div><div class="label">MAE (frames)</div></div>
        <div class="stat-card"><div class="value">${{s.mae_seconds.toFixed(3)}}s</div><div class="label">MAE (seconds)</div></div>
        <div class="stat-card"><div class="value">${{s.median_error.toFixed(1)}}</div><div class="label">Median (frames)</div></div>
        <div class="stat-card"><div class="value">${{s.median_error_seconds.toFixed(3)}}s</div><div class="label">Median (seconds)</div></div>
        <div class="stat-card"><div class="value">${{s.max_error}}</div><div class="label">Max Error</div></div>
        <div class="stat-card"><div class="value ${{s.false_negatives > 0 ? 'stat-bad' : 'stat-good'}}">${{s.false_negatives}}</div><div class="label">False Negatives</div></div>
    `;
}}

function renderTable() {{
    const tbody = document.getElementById("table-body");
    const sortKey = currentEvent + "_sort_key";
    const sorted = [...ALL_DATA].sort((a, b) => b[sortKey] - a[sortKey]);
    let html = "";
    for (const d of sorted) {{
        const gt = d[currentEvent + "_gt"];
        const pred = d[currentEvent + "_predicted"];
        const err = d[currentEvent + "_error"];
        const absErr = d[currentEvent + "_abs_error"];
        const errSec = d[currentEvent + "_error_seconds"];
        const conf = d[currentEvent + "_avg_conf"];
        const isFN = gt !== null && pred === null;
        const rowClass = isFN ? "row-fn" : absErr === null ? "" :
            absErr <= 15 ? "row-good" : absErr <= 30 ? "row-ok" : absErr <= 60 ? "row-warn" : "row-bad";
        html += `<tr class="${{rowClass}}" onclick="scrollToCard('${{d.video_name}}')">
            <td>${{d.video_name}}</td>
            <td>${{gt !== null ? gt : "—"}}</td>
            <td>${{pred !== null ? pred : "—"}}</td>
            <td>${{err !== null ? (err > 0 ? "+" + err : err) : (isFN ? "FN" : "—")}}</td>
            <td>${{absErr !== null ? absErr : (isFN ? "∞" : "—")}}</td>
            <td>${{errSec !== null ? errSec.toFixed(3) + "s" : (isFN ? "∞" : "—")}}</td>
            <td>${{conf !== null ? conf.toFixed(3) : "—"}}</td>
            <td>${{isFN ? '<span class="badge error-fn">MISS</span>' :
                  absErr !== null ? (absErr <= 15 ? '<span class="badge error-good">OK</span>' :
                  absErr <= 30 ? '<span class="badge error-ok">OK</span>' :
                  absErr <= 60 ? '<span class="badge error-warn">WARN</span>' :
                  '<span class="badge error-bad">BAD</span>') : "—"}}</td>
        </tr>`;
    }}
    tbody.innerHTML = html;
}}

function applySort() {{
    const sortMode = document.getElementById("sort-select").value;
    const container = document.getElementById("cards-container");
    const cards = [...container.querySelectorAll(".video-card")];

    cards.sort((a, b) => {{
        const aName = a.dataset.video;
        const bName = b.dataset.video;
        const aData = ALL_DATA.find(d => d.video_name === aName);
        const bData = ALL_DATA.find(d => d.video_name === bName);
        if (!aData || !bData) return 0;

        switch (sortMode) {{
            case "error_desc":
                return bData[currentEvent + "_sort_key"] - aData[currentEvent + "_sort_key"];
            case "error_asc":
                return aData[currentEvent + "_sort_key"] - bData[currentEvent + "_sort_key"];
            case "name":
                return aName.localeCompare(bName, undefined, {{numeric: true}});
            case "conf_asc":
                const ac = aData[currentEvent + "_avg_conf"] ?? 999;
                const bc = bData[currentEvent + "_avg_conf"] ?? 999;
                return ac - bc;
        }}
        return 0;
    }});

    cards.forEach(card => container.appendChild(card));
    applyFilter();
}}

function applyFilter() {{
    const worstN = parseInt(document.getElementById("worst-n").value) || 999;
    const minError = parseInt(document.getElementById("min-error").value) || 0;
    const container = document.getElementById("cards-container");
    const cards = [...container.querySelectorAll(".video-card")];
    let shown = 0;
    let total = 0;

    cards.forEach(card => {{
        const name = card.dataset.video;
        const data = ALL_DATA.find(d => d.video_name === name);
        if (!data) return;

        const absErr = data[currentEvent + "_abs_error"];
        const gt = data[currentEvent + "_gt"];
        const isFN = gt !== null && data[currentEvent + "_predicted"] === null;
        const meetsError = isFN || (absErr !== null && absErr >= minError);

        total++;
        if (meetsError && shown < worstN) {{
            card.style.display = "";
            shown++;
        }} else {{
            card.style.display = "none";
        }}
    }});

    document.getElementById("filter-info").textContent =
        `Showing ${{shown}} of ${{total}} videos`;
}}

function toggleCard(vid) {{
    const body = document.getElementById("body-" + vid);
    const arrow = document.getElementById("arrow-" + vid);
    body.classList.toggle("open");
    arrow.classList.toggle("open");
}}

function expandAll() {{
    document.querySelectorAll(".card-body").forEach(el => el.classList.add("open"));
    document.querySelectorAll(".arrow").forEach(el => el.classList.add("open"));
}}

function collapseAll() {{
    document.querySelectorAll(".card-body").forEach(el => el.classList.remove("open"));
    document.querySelectorAll(".arrow").forEach(el => el.classList.remove("open"));
}}

function scrollToCard(vid) {{
    const card = document.getElementById("card-" + vid);
    if (card) {{
        card.scrollIntoView({{ behavior: "smooth", block: "center" }});
        const body = document.getElementById("body-" + vid);
        const arrow = document.getElementById("arrow-" + vid);
        body.classList.add("open");
        arrow.classList.add("open");
    }}
}}

function openLightbox(src) {{
    document.getElementById("lightbox-img").src = src;
    document.getElementById("lightbox").classList.add("active");
}}

function closeLightbox() {{
    document.getElementById("lightbox").classList.remove("active");
}}

// Keyboard: Escape closes lightbox
document.addEventListener("keydown", e => {{
    if (e.key === "Escape") closeLightbox();
}});

// Initial render
switchEvent("exit");
</script>
</body>
</html>
""")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(parts), encoding="utf-8")
    print(f"\n  Report saved: {output_path}")
    return output_path


# =============================================================================
# PUBLIC API
# =============================================================================


def run_analysis(
    results_dir: Path,
    worst_n: int = 20,
    exit_threshold: float = 0.70,
    canopy_threshold: float = 0.45,
) -> Path:
    """Generate an interactive HTML analysis report for a fold directory.

    Args:
        results_dir: Path to fold results directory containing ``csv_data/``,
            ``event_images/``, and ``mot_data/``.
        worst_n: Number of worst predictions shown by default (all are
            included in the HTML; this sets the initial filter).
        exit_threshold: Confidence threshold for exit (skydiver) detection.
        canopy_threshold: Confidence threshold for canopy detection.

    Returns:
        Path to the generated HTML report.

    Raises:
        FileNotFoundError: If results_dir or required CSVs are missing.
    """
    results_dir = Path(results_dir).resolve()
    if not results_dir.exists():
        raise FileNotFoundError(f"Results directory not found: {results_dir}")

    # Derive fold name from path
    fold_name = f"{results_dir.parent.name}/{results_dir.name}"

    print(f"\n{'=' * 70}")
    print(" EVENT DETECTION ANALYSIS REPORT")
    print(f"{'=' * 70}")
    print(f"  Results dir: {results_dir}")
    print(f"  Fold:        {fold_name}")
    print(f"  Thresholds:  exit={exit_threshold:.2f}, canopy={canopy_threshold:.2f}")

    analyses = load_fold_data(results_dir)
    print(f"  Videos:      {len(analyses)}")

    output_path = results_dir / "analysis_report.html"
    generate_analysis_html(
        analyses,
        output_path,
        fold_name=fold_name,
        exit_threshold=exit_threshold,
        canopy_threshold=canopy_threshold,
    )

    # Print quick summary
    for et in ["exit", "canopy"]:
        s = compute_summary(analyses, et)
        print(f"\n  {et.upper()}: MAE={s.mae:.1f}f ({s.mae_seconds:.3f}s), "
              f"Median={s.median_error:.1f}f ({s.median_error_seconds:.3f}s), "
              f"DetRate={s.detection_rate * 100:.1f}%, FN={s.false_negatives}")

    return output_path
