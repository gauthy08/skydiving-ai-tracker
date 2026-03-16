"""
tracking_validation.py
======================

Validation pipeline for skydiving event detection.

Uses the central event_detection module for track-based event recognition
with YOLO + ByteTrack. Computes precision/recall at configurable frame
tolerances, error statistics (MAE, std, median, bias), per-class ID-switch
analysis, and produces visualisations together with a full validation report.

Entry point: run_tracking_validation(cfg, model_name, fold_name)
"""

import traceback
import warnings
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

warnings.filterwarnings("ignore", category=UserWarning)

from src.common.config import load_config, resolve_path
from src.common.constants import DetectionClass, DETECTION_CLASS_NAMES
from src.detection.event_detection import EventDetector, FrameDetections, DetectedEvent
from src.detection.validation_metrics import (
    EventResult,
    EventMetricsCalculator,
    ErrorStatisticsCalculator,
    TrackingAnalyzer,
    BatchTrackingAnalyzer,
    ValidationVisualizer,
    ValidationReportGenerator,
)


# =============================================================================
# CONSTANTS
# =============================================================================

VIDEO_EXTENSIONS: frozenset[str] = frozenset({".mp4", ".avi", ".mov", ".mkv"})


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================


def get_video_files(input_dir: Path) -> list[Path]:
    """Return all video files in *input_dir*, sorted alphabetically.

    Args:
        input_dir: Directory to search for video files.

    Returns:
        Sorted list of paths whose suffix matches VIDEO_EXTENSIONS.
    """
    return sorted(
        f for f in input_dir.iterdir()
        if f.is_file() and f.suffix.lower() in VIDEO_EXTENSIONS
    )


def load_ground_truth(gt_path: Path) -> dict[str, dict]:
    """Load a ground-truth CSV and return a per-video dictionary.

    Expected CSV columns::

        video_name, skydiver_frame, parachute_frame

    Additional rotation columns (Experiment 2) are preserved when present.
    A ``parachute_frame`` value of ``0`` means no canopy event is visible in
    that video; it is stored as ``None``.

    Args:
        gt_path: Path to the ground-truth CSV file.  Separator is
            auto-detected; UTF-8-BOM encoding is handled transparently.

    Returns:
        Mapping of video stem name to a dict with keys
        ``"skydiver_frame"``, ``"parachute_frame"``, and any rotation columns
        present in the CSV.  Returns an empty dict when the file is missing.
    """
    if not gt_path.exists():
        print(f" Ground truth file not found: {gt_path}")
        return {}

    df = pd.read_csv(gt_path, sep=None, engine="python", encoding="utf-8-sig")

    gt_dict: dict[str, dict] = {}
    n_no_canopy = 0

    for _, row in df.iterrows():
        video_name = str(row["video_name"]).strip()

        skydiver_frame: int | None = None
        if pd.notna(row.get("skydiver_frame")):
            val = int(float(row["skydiver_frame"]))
            if val > 0:
                skydiver_frame = val

        parachute_frame: int | None = None
        if pd.notna(row.get("parachute_frame")):
            val = int(float(row["parachute_frame"]))
            if val > 0:
                parachute_frame = val
            else:
                n_no_canopy += 1

        entry: dict = {
            "skydiver_frame": skydiver_frame,
            "parachute_frame": parachute_frame,
        }

        rotation_cols = [
            "left_rotation_1_frame",
            "left_rotation_2_frame",
            "back_rotation_1_frame",
            "back_rotation_2_frame",
            "right_rotation_1_frame",
            "right_rotation_2_frame",
            "maneuver_stop_frame",
        ]
        for col in rotation_cols:
            if col in row.index and pd.notna(row[col]):
                val = int(float(row[col]))
                entry[col] = val if val > 0 else None

        gt_dict[video_name] = entry

    print(f"   GT loaded: {len(gt_dict)} videos, {n_no_canopy} without canopy event")
    return gt_dict


def save_event_image(
    frame: np.ndarray,
    output_path: Path,
    video_name: str,
    event_type: str,
    frame_id: int,
    boxes: np.ndarray | None = None,
    confidences: np.ndarray | None = None,
    class_ids: np.ndarray | None = None,
    track_ids: np.ndarray | None = None,
) -> Path:
    """Save an event frame as a JPEG with annotated bounding boxes.

    Each box is drawn in a class-specific colour.  The class name, optional
    track ID and confidence are rendered above each box.  The frame number is
    shown in the top-left corner.

    Args:
        frame: BGR image array.
        output_path: Directory where the image file will be written.
        video_name: Video stem used in the filename.
        event_type: Short label (e.g. ``"skydiver"`` or ``"canopy"``).
        frame_id: Frame number shown in the image.
        boxes: Array of shape ``(N, 4)`` with xyxy coordinates.
        confidences: Array of length ``N`` with detection scores.
        class_ids: Array of length ``N`` with integer class IDs.
        track_ids: Optional array of length ``N`` with ByteTrack IDs.

    Returns:
        Path to the saved image file.
    """
    annotated_frame = frame.copy()

    # BGR colours per class
    colours: dict[int, tuple[int, int, int]] = {
        DetectionClass.HELICOPTER: (255, 0, 0),
        DetectionClass.AIRCRAFT: (0, 255, 0),
        DetectionClass.SKYDIVER: (0, 0, 255),
        DetectionClass.CANOPY: (255, 255, 0),
    }

    if boxes is not None and confidences is not None and class_ids is not None:
        for i, (box, conf, cls_id) in enumerate(zip(boxes, confidences, class_ids)):
            x1, y1, x2, y2 = map(int, box)
            colour = colours.get(int(cls_id), (255, 255, 255))

            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), colour, 2)

            class_name = DETECTION_CLASS_NAMES.get(int(cls_id), f"Class{cls_id}")
            if track_ids is not None:
                label = f"{class_name} #{track_ids[i]} {conf:.2f}"
            else:
                label = f"{class_name} {conf:.2f}"

            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            label_y = y1 - 10 if y1 - 10 > 10 else y1 + 20

            cv2.rectangle(
                annotated_frame,
                (x1, label_y - label_size[1] - 5),
                (x1 + label_size[0], label_y + 5),
                colour,
                -1,
            )
            cv2.putText(
                annotated_frame, label, (x1, label_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2,
            )

    cv2.putText(
        annotated_frame, f"Frame: {frame_id}", (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2,
    )

    filename = f"{video_name}_{event_type}_frame{frame_id}.jpg"
    filepath = output_path / filename
    cv2.imwrite(str(filepath), annotated_frame)
    return filepath


# =============================================================================
# PER-CLASS CONFIDENCE FILTERING
# =============================================================================


def filter_detections_by_class_conf(
    detections: FrameDetections,
    conf_skydiver: float,
    conf_canopy: float,
) -> FrameDetections | None:
    """Filter detections by per-class confidence thresholds.

    Aircraft and helicopter detections are passed through unmodified because
    they are not used for event detection.

    Args:
        detections: Original ``FrameDetections`` produced by YOLO.
        conf_skydiver: Minimum confidence score for the skydiver class.
        conf_canopy: Minimum confidence score for the canopy class.

    Returns:
        A new ``FrameDetections`` containing only the surviving detections,
        or ``None`` when every detection is filtered out.
    """
    mask = np.ones(len(detections), dtype=bool)

    sky_mask = detections.class_ids == DetectionClass.SKYDIVER
    mask[sky_mask & (detections.confidences < conf_skydiver)] = False

    can_mask = detections.class_ids == DetectionClass.CANOPY
    mask[can_mask & (detections.confidences < conf_canopy)] = False

    if not mask.any():
        return None

    return FrameDetections(
        frame_id=detections.frame_id,
        boxes=detections.boxes[mask],
        track_ids=detections.track_ids[mask],
        confidences=detections.confidences[mask],
        class_ids=detections.class_ids[mask],
    )


# =============================================================================
# VIDEO PROCESSING
# =============================================================================


class VideoProcessor:
    """Process a single video with YOLO + ByteTrack and detect events.

    Uses :class:`~src.detection.event_detection.EventDetector` for
    track-stability-based event recognition.  Writes raw tracking data in
    MOT format and saves annotated event frames to disk.

    Args:
        model: Loaded ``YOLO`` model instance.
        conf_threshold: Global YOLO confidence threshold (ByteTrack input).
        min_track_age: Minimum consecutive frames required for a track to be
            considered stable.
        save_video: Whether to write annotated tracking videos.
        imgsz: Input image size passed to YOLO inference.
        conf_skydiver: Optional per-class threshold for the skydiver class;
            falls back to *conf_threshold* when ``None``.
        conf_canopy: Optional per-class threshold for the canopy class;
            falls back to *conf_threshold* when ``None``.
    """

    def __init__(
        self,
        model: YOLO,
        conf_threshold: float = 0.5,
        min_track_age: int = 3,
        save_video: bool = False,
        imgsz: int = 640,
        conf_skydiver: float | None = None,
        conf_canopy: float | None = None,
    ) -> None:
        self.model = model
        self.min_track_age = min_track_age
        self.save_video = save_video
        self.imgsz = imgsz

        self.conf_skydiver = conf_skydiver if conf_skydiver is not None else conf_threshold
        self.conf_canopy = conf_canopy if conf_canopy is not None else conf_threshold
        self.conf_threshold = conf_threshold
        self.per_class_filtering = conf_skydiver is not None or conf_canopy is not None

    def process(
        self,
        video_path: Path,
        output_dir: Path,
        ground_truth: dict[str, dict],
    ) -> dict | None:
        """Run YOLO tracking on one video and return event detection results.

        Writes a MOT-format tracking file, saves event frame images, and
        optionally writes an annotated video.

        Args:
            video_path: Path to the input video file.
            output_dir: Root output directory; sub-directories are created
                automatically (``mot_data/``, ``event_images/``,
                ``videos/``).
            ground_truth: Mapping returned by :func:`load_ground_truth`.

        Returns:
            A results dict with predicted and ground-truth frame numbers, track
            metadata and diagnostic counts, or ``None`` when the video cannot
            be opened.
        """
        video_name = video_path.stem

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print(f" Error opening video: {video_path}")
            return None

        fps: float = cap.get(cv2.CAP_PROP_FPS)
        width: int = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height: int = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames: int = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        gt = ground_truth.get(video_name, {})

        print(f"\n{'=' * 60}")
        print(f" {video_name}")
        print(f"   {width}x{height} @ {fps:.1f} FPS | {total_frames} frames")
        print(f"   GT: Exit={gt.get('skydiver_frame')}, Canopy={gt.get('parachute_frame')}")
        print(f"   Min Track Age: {self.min_track_age} frames")
        if self.per_class_filtering:
            print(
                f"   Conf: skydiver={self.conf_skydiver}, "
                f"canopy={self.conf_canopy} (YOLO={self.conf_threshold})"
            )

        mot_dir = output_dir / "mot_data"
        mot_dir.mkdir(exist_ok=True)
        mot_file = open(mot_dir / f"{video_name}.txt", "w")

        events_dir = output_dir / "event_images"
        events_dir.mkdir(exist_ok=True)

        out: cv2.VideoWriter | None = None
        if self.save_video:
            videos_dir = output_dir / "videos"
            videos_dir.mkdir(exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            out = cv2.VideoWriter(
                str(videos_dir / f"{video_name}_tracked.mp4"),
                fourcc, fps, (width, height),
            )

        detector = EventDetector(min_track_age=self.min_track_age)
        frame_cache: dict[int, tuple] = {}
        cache_size = self.min_track_age + 5

        frame_id = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            results = self.model.track(
                source=frame,
                tracker="bytetrack.yaml",
                conf=self.conf_threshold,
                imgsz=self.imgsz,
                persist=True,
                verbose=False,
            )

            detections = FrameDetections.from_yolo_results(frame_id, results[0])

            if detections is not None:
                # Write all detections to MOT file (before per-class filtering)
                for box, track_id, conf, cls_id in detections:
                    x1, y1, x2, y2 = box
                    w, h = x2 - x1, y2 - y1
                    mot_file.write(
                        f"{frame_id},{track_id},{x1:.2f},{y1:.2f},"
                        f"{w:.2f},{h:.2f},{conf:.4f},{cls_id},-1,-1\n"
                    )

                if self.per_class_filtering:
                    filtered = filter_detections_by_class_conf(
                        detections, self.conf_skydiver, self.conf_canopy
                    )
                else:
                    filtered = detections

                frame_cache[frame_id] = (
                    frame.copy(),
                    detections.boxes.copy(),
                    detections.confidences.copy(),
                    detections.class_ids.copy(),
                    detections.track_ids.copy(),
                )

                if len(frame_cache) > cache_size:
                    oldest = min(frame_cache.keys())
                    del frame_cache[oldest]

                new_events: list[DetectedEvent] = []
                if filtered is not None:
                    new_events = detector.process_frame(filtered)

                for event in new_events:
                    event_frame_id = event.frame
                    event_type = "skydiver" if event.event_type == "exit" else "canopy"

                    if event_frame_id in frame_cache:
                        cached = frame_cache[event_frame_id]
                        save_event_image(
                            cached[0], events_dir, video_name, event_type,
                            event_frame_id, cached[1], cached[2], cached[3], cached[4],
                        )
                    else:
                        save_event_image(
                            frame, events_dir, video_name, event_type,
                            frame_id, detections.boxes, detections.confidences,
                            detections.class_ids, detections.track_ids,
                        )

                    print(
                        f"    {event.event_type.capitalize()} @ frame {event.frame} "
                        f"(confirmed: {event.confirmed_frame})"
                    )

            if out is not None:
                out.write(results[0].plot())

            frame_id += 1

            if frame_id % 200 == 0:
                pct = 100 * frame_id / total_frames
                print(f"   Frame {frame_id}/{total_frames} ({pct:.0f}%)")

        cap.release()
        mot_file.close()
        if out:
            out.release()

        exit_event: DetectedEvent | None = detector.get_exit_event()
        canopy_event: DetectedEvent | None = detector.get_canopy_event()
        diagnostics: dict = detector.get_diagnostics()

        if exit_event is None and diagnostics["exit"]["first_detection_frame"] is not None:
            print(
                f"    Exit: first detection @ {diagnostics['exit']['first_detection_frame']}, "
                f"but track not stable enough"
            )

        if canopy_event is None and diagnostics["canopy"]["first_detection_frame"] is not None:
            print(
                f"    Canopy: first detection @ {diagnostics['canopy']['first_detection_frame']}, "
                f"but track not stable enough"
            )

        return {
            "video_name": video_name,
            "total_frames": total_frames,
            "fps": fps,
            "predicted_skydiver_frame": exit_event.frame if exit_event else None,
            "predicted_canopy_frame": canopy_event.frame if canopy_event else None,
            "gt_skydiver_frame": gt.get("skydiver_frame"),
            "gt_canopy_frame": gt.get("parachute_frame"),
            "exit_confirmed_frame": exit_event.confirmed_frame if exit_event else None,
            "canopy_confirmed_frame": canopy_event.confirmed_frame if canopy_event else None,
            "exit_track_id": exit_event.track_id if exit_event else None,
            "canopy_track_id": canopy_event.track_id if canopy_event else None,
            "exit_avg_conf": exit_event.avg_confidence if exit_event else None,
            "canopy_avg_conf": canopy_event.avg_confidence if canopy_event else None,
            "total_tracks": diagnostics["total_tracks"],
            "tracks_by_class": diagnostics["tracks_by_class"],
        }


# =============================================================================
# VALIDATION PIPELINE
# =============================================================================


class ValidationPipeline:
    """Orchestrate the full tracking validation.

    Loads the YOLO model, processes all videos, calculates metrics,
    creates visualisations and generates a written report.

    Args:
        model_path: Path to the YOLO ``.pt`` weights file.
        conf_threshold: Global YOLO confidence threshold (ByteTrack input).
        min_track_age: Minimum consecutive frames for track stability.
        save_videos: Whether to write annotated tracking videos.
        tolerances: Frame-tolerance values used for precision/recall analysis.
        skydiver_tolerance: Default tolerance for skydiver event matching.
        canopy_tolerance: Default tolerance for canopy event matching.
        imgsz: Input image size for YOLO inference.
        conf_skydiver: Optional per-class threshold for skydiver detection.
        conf_canopy: Optional per-class threshold for canopy detection.
    """

    def __init__(
        self,
        model_path: Path,
        conf_threshold: float = 0.5,
        min_track_age: int = 3,
        save_videos: bool = False,
        tolerances: list[int] | None = None,
        skydiver_tolerance: int = 30,
        canopy_tolerance: int = 30,
        imgsz: int = 640,
        conf_skydiver: float | None = None,
        conf_canopy: float | None = None,
    ) -> None:
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.min_track_age = min_track_age
        self.save_videos = save_videos
        self.tolerances = tolerances or [5, 10, 15, 20, 30, 45, 60, 90]
        self.skydiver_tolerance = skydiver_tolerance
        self.canopy_tolerance = canopy_tolerance
        self.imgsz = imgsz
        self.conf_skydiver = conf_skydiver
        self.conf_canopy = conf_canopy

        print(f"\n Loading model: {model_path}")
        self.model = YOLO(str(model_path))
        self.processor = VideoProcessor(
            self.model,
            conf_threshold,
            min_track_age,
            save_videos,
            imgsz,
            conf_skydiver=conf_skydiver,
            conf_canopy=conf_canopy,
        )

    def run(
        self,
        video_dir: Path,
        ground_truth_path: Path,
        output_dir: Path,
        limit: int | None = None,
    ) -> dict:
        """Run the complete validation and return aggregated results.

        Args:
            video_dir: Directory containing the input videos.
            ground_truth_path: Path to the ground-truth CSV file.
            output_dir: Root directory for all output artefacts.
            limit: Optional cap on the number of videos to process.

        Returns:
            Dict containing:
            ``"results_df"`` (raw per-video DataFrame),
            ``"metrics"`` (all computed metrics),
            ``"visualization_paths"`` (mapping of plot name to file path),
            ``"report_path"`` (path to the generated HTML/text report),
            ``"processing_time"`` (wall-clock seconds as float).

        Raises:
            ValueError: When no ground-truth data or no video files are found.
        """
        output_dir.mkdir(parents=True, exist_ok=True)

        ground_truth = load_ground_truth(ground_truth_path)
        if not ground_truth:
            raise ValueError("No ground truth data found!")

        video_files = get_video_files(video_dir)
        if not video_files:
            raise ValueError(f"No video files found in: {video_dir}")

        if limit:
            video_files = video_files[:limit]

        print(f"\n{'=' * 80}")
        print(" VALIDATION PIPELINE v3 (Track-based Event Detection)")
        print(f"{'=' * 80}")
        print(f"   Videos: {len(video_files)}")
        print(f"   Ground truth entries: {len(ground_truth)}")
        print(f"   Confidence threshold: {self.conf_threshold}")
        if self.conf_skydiver or self.conf_canopy:
            print(f"   Conf skydiver: {self.conf_skydiver or self.conf_threshold}")
            print(f"   Conf canopy:   {self.conf_canopy or self.conf_threshold}")
        print(f"   Image size: {self.imgsz}")
        print(f"   Min track age: {self.min_track_age} frames")
        print(f"   Tolerances: {self.tolerances}")
        print(f"   Skydiver tolerance (default): +-{self.skydiver_tolerance} frames")
        print(f"   Canopy tolerance (default): +-{self.canopy_tolerance} frames")
        print(f"   Output: {output_dir}")

        results: list[dict] = []
        start_time = datetime.now()

        for i, video_path in enumerate(video_files, 1):
            print(f"\n[{i}/{len(video_files)}]", end="")
            try:
                result = self.processor.process(video_path, output_dir, ground_truth)
                if result:
                    results.append(result)
            except Exception as exc:
                print(f" Error processing {video_path.name}: {exc}")
                traceback.print_exc()

        processing_time = (datetime.now() - start_time).total_seconds()

        results_df = pd.DataFrame(results)

        skydiver_events = [
            EventResult(
                video_name=r["video_name"],
                predicted_frame=r["predicted_skydiver_frame"],
                gt_frame=r["gt_skydiver_frame"],
            )
            for r in results
        ]

        canopy_events = [
            EventResult(
                video_name=r["video_name"],
                predicted_frame=r["predicted_canopy_frame"],
                gt_frame=r["gt_canopy_frame"],
            )
            for r in results
        ]

        print(f"\n\n{'=' * 80}")
        print(" COMPUTING METRICS...")
        print(f"{'=' * 80}")

        metrics = self._calculate_all_metrics(skydiver_events, canopy_events, output_dir)

        print("\n Creating visualisations...")
        viz_paths = self._create_visualizations(
            skydiver_events, canopy_events, metrics, output_dir
        )

        print(" Generating report...")
        report_path = self._generate_report(metrics, output_dir)

        self._save_csv_outputs(results_df, skydiver_events, canopy_events, metrics, output_dir)

        self._print_summary(metrics, processing_time, len(results))

        return {
            "results_df": results_df,
            "metrics": metrics,
            "visualization_paths": viz_paths,
            "report_path": report_path,
            "processing_time": processing_time,
        }

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _calculate_all_metrics(
        self,
        skydiver_events: list[EventResult],
        canopy_events: list[EventResult],
        output_dir: Path,
    ) -> dict:
        """Compute all validation metrics and return them in a single dict.

        Args:
            skydiver_events: Per-video skydiver-exit ``EventResult`` list.
            canopy_events: Per-video canopy-opening ``EventResult`` list.
            output_dir: Root output directory (used to locate ``mot_data/``).

        Returns:
            Dict with keys: ``skydiver_error_stats``, ``canopy_error_stats``,
            ``skydiver_cumulative``, ``canopy_cumulative``,
            ``skydiver_tolerance_metrics``, ``canopy_tolerance_metrics``,
            ``skydiver_tolerance_df``, ``canopy_tolerance_df``,
            ``tracking_details``, ``tracking_summary``,
            ``skydiver_signed_errors``, ``canopy_signed_errors``.
        """
        metrics: dict = {}

        sky_stats_calc = ErrorStatisticsCalculator(skydiver_events)
        can_stats_calc = ErrorStatisticsCalculator(canopy_events)

        metrics["skydiver_error_stats"] = sky_stats_calc.calculate()
        metrics["canopy_error_stats"] = can_stats_calc.calculate()

        metrics["skydiver_cumulative"] = sky_stats_calc.get_cumulative_accuracy(max_tolerance=100)
        metrics["canopy_cumulative"] = can_stats_calc.get_cumulative_accuracy(max_tolerance=100)

        sky_metrics_calc = EventMetricsCalculator(skydiver_events)
        can_metrics_calc = EventMetricsCalculator(canopy_events)

        metrics["skydiver_tolerance_metrics"] = (
            sky_metrics_calc.calculate_for_multiple_tolerances(self.tolerances)
        )
        metrics["canopy_tolerance_metrics"] = (
            can_metrics_calc.calculate_for_multiple_tolerances(self.tolerances)
        )

        metrics["skydiver_tolerance_df"] = sky_metrics_calc.to_dataframe(self.tolerances)
        metrics["canopy_tolerance_df"] = can_metrics_calc.to_dataframe(self.tolerances)

        mot_dir = output_dir / "mot_data"
        if mot_dir.exists():
            batch_analyzer = BatchTrackingAnalyzer(mot_dir)
            metrics["tracking_details"] = batch_analyzer.analyze_all()
            metrics["tracking_summary"] = batch_analyzer.get_id_switch_summary()
        else:
            metrics["tracking_details"] = pd.DataFrame()
            metrics["tracking_summary"] = pd.DataFrame()

        metrics["skydiver_signed_errors"] = [
            e.error for e in skydiver_events if e.error is not None
        ]
        metrics["canopy_signed_errors"] = [
            e.error for e in canopy_events if e.error is not None
        ]

        return metrics

    def _create_visualizations(
        self,
        skydiver_events: list[EventResult],
        canopy_events: list[EventResult],
        metrics: dict,
        output_dir: Path,
    ) -> dict[str, Path]:
        """Create all validation visualisations and return their paths.

        Args:
            skydiver_events: Per-video skydiver-exit ``EventResult`` list.
            canopy_events: Per-video canopy-opening ``EventResult`` list.
            metrics: Metrics dict returned by :meth:`_calculate_all_metrics`.
            output_dir: Root output directory; plots go into ``visualizations/``.

        Returns:
            Dict mapping plot name to the ``Path`` of the saved file.
        """
        viz_dir = output_dir / "visualizations"
        visualizer = ValidationVisualizer(viz_dir)
        paths: dict[str, Path] = {}

        if metrics["skydiver_signed_errors"]:
            paths["skydiver_histogram"] = visualizer.plot_error_histogram(
                metrics["skydiver_signed_errors"], "Skydiver Exit"
            )

        if metrics["canopy_signed_errors"]:
            paths["canopy_histogram"] = visualizer.plot_error_histogram(
                metrics["canopy_signed_errors"], "Canopy Opening"
            )

        if metrics["skydiver_signed_errors"] or metrics["canopy_signed_errors"]:
            paths["combined_histogram"] = visualizer.plot_combined_histograms(
                metrics["skydiver_signed_errors"],
                metrics["canopy_signed_errors"],
            )

        if not metrics["skydiver_cumulative"].empty:
            paths["skydiver_cumulative"] = visualizer.plot_cumulative_accuracy(
                metrics["skydiver_cumulative"],
                "Skydiver Exit",
                highlight_tolerances=[self.skydiver_tolerance, 15, 60],
            )

        if not metrics["canopy_cumulative"].empty:
            paths["canopy_cumulative"] = visualizer.plot_cumulative_accuracy(
                metrics["canopy_cumulative"],
                "Canopy Opening",
                highlight_tolerances=[self.canopy_tolerance, 15, 60],
            )

        if not metrics["skydiver_tolerance_df"].empty:
            paths["skydiver_pr_curve"] = visualizer.plot_precision_recall_vs_tolerance(
                metrics["skydiver_tolerance_df"], "Skydiver Exit"
            )

        if not metrics["canopy_tolerance_df"].empty:
            paths["canopy_pr_curve"] = visualizer.plot_precision_recall_vs_tolerance(
                metrics["canopy_tolerance_df"], "Canopy Opening"
            )

        if not metrics["tracking_summary"].empty:
            paths["id_switches"] = visualizer.plot_id_switches_summary(
                metrics["tracking_summary"]
            )

        return paths

    def _generate_report(self, metrics: dict, output_dir: Path) -> Path:
        """Generate a human-readable validation report.

        Args:
            metrics: Metrics dict returned by :meth:`_calculate_all_metrics`.
            output_dir: Directory where the report file will be written.

        Returns:
            Path to the generated report file.
        """
        generator = ValidationReportGenerator(output_dir)

        config = {
            "Model": str(self.model_path),
            "Confidence Threshold": self.conf_threshold,
            "Conf Skydiver": self.conf_skydiver or self.conf_threshold,
            "Conf Canopy": self.conf_canopy or self.conf_threshold,
            "Image Size": self.imgsz,
            "Min Track Age": f"{self.min_track_age} frames",
            "Tolerances Analyzed": self.tolerances,
            "Skydiver Default Tolerance": f"+-{self.skydiver_tolerance} frames",
            "Canopy Default Tolerance": f"+-{self.canopy_tolerance} frames",
            "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }

        return generator.generate_report(
            skydiver_stats=metrics["skydiver_error_stats"],
            canopy_stats=metrics["canopy_error_stats"],
            skydiver_tolerance_metrics=metrics["skydiver_tolerance_metrics"],
            canopy_tolerance_metrics=metrics["canopy_tolerance_metrics"],
            tracking_summary=metrics["tracking_summary"],
            config=config,
        )

    def _save_csv_outputs(
        self,
        results_df: pd.DataFrame,
        skydiver_events: list[EventResult],
        canopy_events: list[EventResult],
        metrics: dict,
        output_dir: Path,
    ) -> None:
        """Persist all tabular results to CSV files under ``csv_data/``.

        Args:
            results_df: Raw per-video results DataFrame.
            skydiver_events: Per-video skydiver-exit ``EventResult`` list.
            canopy_events: Per-video canopy-opening ``EventResult`` list.
            metrics: Metrics dict returned by :meth:`_calculate_all_metrics`.
            output_dir: Root output directory.
        """
        csv_dir = output_dir / "csv_data"
        csv_dir.mkdir(exist_ok=True)

        results_df.to_csv(csv_dir / "raw_results.csv", index=False)

        detailed_data = [
            {
                "video_name": se.video_name,
                "skydiver_predicted": se.predicted_frame,
                "skydiver_gt": se.gt_frame,
                "skydiver_error": se.error,
                "skydiver_abs_error": se.absolute_error,
                "canopy_predicted": ce.predicted_frame,
                "canopy_gt": ce.gt_frame,
                "canopy_error": ce.error,
                "canopy_abs_error": ce.absolute_error,
            }
            for se, ce in zip(skydiver_events, canopy_events)
        ]
        pd.DataFrame(detailed_data).to_csv(csv_dir / "detailed_results.csv", index=False)

        metrics["skydiver_tolerance_df"].to_csv(
            csv_dir / "skydiver_tolerance_metrics.csv", index=False
        )
        metrics["canopy_tolerance_df"].to_csv(
            csv_dir / "canopy_tolerance_metrics.csv", index=False
        )

        metrics["skydiver_cumulative"].to_csv(
            csv_dir / "skydiver_cumulative_accuracy.csv", index=False
        )
        metrics["canopy_cumulative"].to_csv(
            csv_dir / "canopy_cumulative_accuracy.csv", index=False
        )

        if not metrics["tracking_details"].empty:
            metrics["tracking_details"].to_csv(csv_dir / "tracking_details.csv", index=False)
        if not metrics["tracking_summary"].empty:
            metrics["tracking_summary"].to_csv(csv_dir / "tracking_summary.csv", index=False)

    def _print_summary(
        self, metrics: dict, processing_time: float, n_videos: int
    ) -> None:
        """Print a concise summary table to stdout.

        Args:
            metrics: Metrics dict returned by :meth:`_calculate_all_metrics`.
            processing_time: Total wall-clock seconds for video processing.
            n_videos: Number of videos processed.
        """
        print(f"\n\n{'=' * 80}")
        print(" VALIDATION COMPLETE")
        print(f"{'=' * 80}")

        print(f"\n ERROR STATISTICS:")
        print(f"   {'Metric':<20} {'Skydiver':>12} {'Canopy':>12}")
        print(f"   {'-' * 44}")

        sky = metrics["skydiver_error_stats"]
        can = metrics["canopy_error_stats"]

        if sky and can:
            print(f"   {'MAE (frames)':<20} {sky.mae:>12.1f} {can.mae:>12.1f}")
            print(f"   {'Std Dev':<20} {sky.std:>12.1f} {can.std:>12.1f}")
            print(f"   {'Median':<20} {sky.median:>12.1f} {can.median:>12.1f}")
            print(f"   {'Bias':<20} {sky.mean_signed:>+12.1f} {can.mean_signed:>+12.1f}")

        print(f"\n PRECISION/RECALL @ Default Tolerances:")

        sky_default = next(
            (m for m in metrics["skydiver_tolerance_metrics"]
             if m.tolerance == self.skydiver_tolerance),
            None,
        )
        can_default = next(
            (m for m in metrics["canopy_tolerance_metrics"]
             if m.tolerance == self.canopy_tolerance),
            None,
        )

        if sky_default:
            print(
                f"   Skydiver (+-{self.skydiver_tolerance}f): "
                f"P={sky_default.precision:.1%}, "
                f"R={sky_default.recall:.1%}, "
                f"F1={sky_default.f1_score:.1%}"
            )
        if can_default:
            print(
                f"   Canopy (+-{self.canopy_tolerance}f): "
                f"P={can_default.precision:.1%}, "
                f"R={can_default.recall:.1%}, "
                f"F1={can_default.f1_score:.1%}"
            )

        print(f"\n ID SWITCHES:")
        if not metrics["tracking_summary"].empty:
            for _, row in metrics["tracking_summary"].iterrows():
                print(
                    f"   {row['class_name']}: "
                    f"{int(row['videos_with_switches'])}/{int(row['total_videos'])} "
                    f"videos with extra IDs"
                )

        print(
            f"\n+- Processing: {processing_time / 60:.1f} min "
            f"({processing_time / n_videos:.1f}s/video)"
        )
        print(f"{'=' * 80}\n")


# =============================================================================
# PUBLIC ENTRY POINT
# =============================================================================


def run_tracking_validation(
    cfg: dict,
    model_name: str,
    fold_name: str | None = None,
) -> dict:
    """Run the tracking validation pipeline from a loaded config dict.

    Resolves all paths from *cfg* using :func:`~src.common.config.resolve_path`,
    selects the model and fold defined in the config, and delegates to
    :class:`ValidationPipeline`.

    The output directory is structured as::

        <output_dir>/<model_name>/<fold_name>/

    where *fold_name* defaults to ``"all"`` when not specified.

    Args:
        cfg: Config dict loaded via :func:`~src.common.config.load_config`
            (typically ``experiment1.yaml``).
        model_name: Name of the model entry in ``cfg["models"]`` (e.g.
            ``"final_n"``).
        fold_name: Optional evaluation fold name from
            ``cfg["evaluation"]["folds"]`` (e.g. ``"fold1_ravenna"``).
            When ``None``, all sources defined in ``cfg["paths"]["sources"]``
            are processed together.

    Returns:
        Dict returned by :meth:`ValidationPipeline.run` containing
        ``"results_df"``, ``"metrics"``, ``"visualization_paths"``,
        ``"report_path"`` and ``"processing_time"``.

    Raises:
        ValueError: When *model_name* is not found in the config, or when
            *fold_name* is given but not found in the evaluation folds.
    """
    # --- Resolve model weights ---
    model_entries: list[dict] = cfg["models"]
    model_entry = next((m for m in model_entries if m["name"] == model_name), None)
    if model_entry is None:
        available = [m["name"] for m in model_entries]
        raise ValueError(
            f"Model '{model_name}' not found in config. Available: {available}"
        )

    model_path = resolve_path(cfg, "models",
                              str(model_entries.index(model_entry)), "weights")

    # --- Resolve source (video dir + ground truth) ---
    sources: list[dict] = cfg["paths"]["sources"]

    if fold_name is not None:
        folds: list[dict] = cfg["evaluation"]["folds"]
        fold = next((f for f in folds if f["name"] == fold_name), None)
        if fold is None:
            available_folds = [f["name"] for f in folds]
            raise ValueError(
                f"Fold '{fold_name}' not found in config. Available: {available_folds}"
            )
        test_source_name: str = fold["test_source"]
        source_entries = [s for s in sources if s["name"] == test_source_name]
        effective_fold_name = fold_name
    else:
        # Use all sources; combine them by running the pipeline once per source
        # and aggregate — or simply use the first source when there is only one.
        source_entries = sources
        effective_fold_name = "all"

    # --- Detection / thresholds ---
    detection_cfg: dict = cfg.get("detection", {})
    threshold_cfg: dict = cfg.get("thresholds", {}).get("optimal", {})
    event_cfg: dict = cfg.get("event_detection", {})
    eval_cfg: dict = cfg.get("evaluation", {})

    conf_threshold: float = float(detection_cfg.get("conf", 0.1))
    conf_skydiver: float | None = (
        float(threshold_cfg["skydiver"]) if "skydiver" in threshold_cfg else None
    )
    conf_canopy: float | None = (
        float(threshold_cfg["canopy"]) if "canopy" in threshold_cfg else None
    )
    imgsz: int = int(detection_cfg.get("imgsz", 640))
    min_track_age: int = int(event_cfg.get("min_track_age", 3))
    tolerances: list[int] = [int(t) for t in eval_cfg.get("tolerances", [5, 10, 15, 20, 30, 45, 60, 90])]

    base_output_dir = resolve_path(cfg, "paths", "output_dir")

    # --- Run pipeline per source ---
    all_results: list[dict] = []

    for source in source_entries:
        source_name: str = source["name"]

        # Resolve video directory and ground truth path
        source_idx = sources.index(source)
        video_dir = resolve_path(cfg, "paths", "sources", str(source_idx), "video_dir")
        gt_path = resolve_path(cfg, "paths", "sources", str(source_idx), "ground_truth")

        output_dir = base_output_dir / model_name / effective_fold_name / source_name

        pipeline = ValidationPipeline(
            model_path=model_path,
            conf_threshold=conf_threshold,
            min_track_age=min_track_age,
            save_videos=False,
            tolerances=tolerances,
            imgsz=imgsz,
            conf_skydiver=conf_skydiver,
            conf_canopy=conf_canopy,
        )

        source_results = pipeline.run(
            video_dir=video_dir,
            ground_truth_path=gt_path,
            output_dir=output_dir,
        )
        source_results["source_name"] = source_name
        all_results.append(source_results)

    # When only one source, return its results directly for backward compat
    if len(all_results) == 1:
        return all_results[0]

    # Multiple sources: merge DataFrames, keep last report/viz paths
    merged_df = pd.concat(
        [r["results_df"] for r in all_results], ignore_index=True
    )
    last = all_results[-1]
    return {
        "results_df": merged_df,
        "metrics": last["metrics"],
        "visualization_paths": last["visualization_paths"],
        "report_path": last["report_path"],
        "processing_time": sum(r["processing_time"] for r in all_results),
        "per_source_results": all_results,
    }
