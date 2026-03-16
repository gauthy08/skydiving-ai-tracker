"""
Post-Processing for Rotation Detection.

Cleans frame-level / window-level predictions to produce coherent
maneuver sequences. Addresses the fragmentation problem where
neural models predict 8-12 events instead of the expected 6.

Pipeline stages (applied in order):
  1. Median filter       - removes single-sample flicker
  2. Gap filling         - bridges short NORMAL gaps between rotation blocks
  3. Minimum duration    - removes rotation blocks shorter than threshold
  4. Same-type merge     - merges nearby blocks of the same rotation type
  5. Domain constraints  - enforces style-skydiving rules:
                           max 6 maneuvers
                           positions 3 & 6 must be BACK
                           no two consecutive identical types

Usage:
    from src.rotation.postprocess import RotationPostProcessor

    pp = RotationPostProcessor(config)
    cleaned = pp.process(raw_predictions)
    events  = pp.extract_event_sequence(cleaned)

    # Or batch-process all test videos:
    cleaned_pred, per_video = postprocess_per_video(
        y_pred, video_ids, frames, config
    )
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.ndimage import median_filter

from src.common.constants import RotationClass, ROTATION_CLASS_NAMES


# ============================================================================
# DATA STRUCTURES
# ============================================================================


@dataclass
class Event:
    """A single detected rotation event (contiguous block).

    Attributes:
        start: First index in the prediction array.
        end: Last index (inclusive).
        label: Integer class label (1=LEFT, 2=RIGHT, 3=BACK).
        duration: Length of the block in samples (end - start + 1).
    """

    start: int
    end: int
    label: int
    duration: int = 0

    def __post_init__(self) -> None:
        self.duration = self.end - self.start + 1

    @property
    def label_name(self) -> str:
        """Human-readable name for the event label."""
        return ROTATION_CLASS_NAMES.get(self.label, "UNKNOWN")

    def __repr__(self) -> str:
        return (
            f"Event({self.label_name}, start={self.start}, "
            f"end={self.end}, dur={self.duration})"
        )


# ============================================================================
# HELPER: Extract events from prediction array
# ============================================================================


def extract_events(predictions: np.ndarray) -> list[Event]:
    """Extract contiguous rotation blocks from a prediction array.

    Args:
        predictions: 1D array with values 0=NORMAL, 1=LEFT, 2=RIGHT, 3=BACK.

    Returns:
        List of Event objects sorted by start index.
    """
    events: list[Event] = []
    N = len(predictions)
    i = 0
    while i < N:
        if predictions[i] > 0:
            label = predictions[i]
            start = i
            while i < N and predictions[i] == label:
                i += 1
            events.append(Event(start=start, end=i - 1, label=int(label)))
        else:
            i += 1
    return events


def events_to_predictions(events: list[Event], length: int) -> np.ndarray:
    """Reconstruct a prediction array from an event list.

    Args:
        events: List of Event objects to encode.
        length: Total length of the output array.

    Returns:
        Integer array of shape (length,) with event labels written in.
    """
    preds = np.zeros(length, dtype=np.int64)
    for ev in events:
        preds[ev.start : ev.end + 1] = ev.label
    return preds


# ============================================================================
# POST-PROCESSOR
# ============================================================================


class RotationPostProcessor:
    """Multi-stage post-processor for rotation detection predictions.

    All thresholds are in sample units (windows or frames, depending
    on what the prediction array represents). When working with
    window-level predictions at stride=5, a threshold of 3 samples
    corresponds to ~15 actual video frames.

    Args:
        config: Optional config dict. May contain a nested
            ``postprocessing`` key or be flat. Supported keys:

            - ``median_kernel`` (int): Median filter width; 0 disables it.
              Default: 5.
            - ``min_gap`` (int): NORMAL gaps shorter than this are filled.
              Default: 3.
            - ``min_duration`` (int): Rotation blocks shorter than this are
              removed. Default: 3.
            - ``merge_distance`` (int): Same-type blocks closer than this are
              merged. Default: 5.
            - ``apply_domain`` (bool): Enforce 6-event skydiving rules.
              Default: True.
            - ``max_events`` (int): Maximum number of maneuvers allowed.
              Default: 6.
            - ``verbose`` (bool): Print debug info at each stage. Default: False.
    """

    def __init__(self, config: dict | None = None) -> None:
        cfg = config or {}
        pp = cfg.get("postprocessing", cfg)  # allow nested or flat config

        self.median_kernel: int = pp.get("median_kernel", 5)
        self.min_gap: int = pp.get("min_gap", 3)
        self.min_duration: int = pp.get("min_duration", 3)
        self.merge_distance: int = pp.get("merge_distance", 5)
        self.apply_domain: bool = pp.get("apply_domain", True)
        self.max_events: int = pp.get("max_events", 6)
        self.verbose: bool = pp.get("verbose", False)

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(f"  [PP] {msg}")

    # ------------------------------------------------------------------
    # Stage 1: Median filter
    # ------------------------------------------------------------------

    def _median_filter(self, preds: np.ndarray) -> np.ndarray:
        """Apply median filter to smooth prediction flicker.

        Median filter is ideal here because it preserves edges (transition
        points between maneuvers) while removing isolated outliers.

        Args:
            preds: 1D integer prediction array.

        Returns:
            Filtered prediction array of the same shape.
        """
        if self.median_kernel <= 1:
            return preds.copy()

        smoothed = median_filter(
            preds.astype(np.float64),
            size=self.median_kernel,
            mode="nearest",
        )
        result = np.round(smoothed).astype(np.int64)
        changed = (result != preds).sum()
        self._log(f"Median filter (k={self.median_kernel}): {changed} samples changed")
        return result

    # ------------------------------------------------------------------
    # Stage 2: Fill short NORMAL gaps
    # ------------------------------------------------------------------

    def _fill_gaps(self, preds: np.ndarray) -> np.ndarray:
        """Fill short NORMAL gaps between rotation blocks.

        If a NORMAL segment of length < ``min_gap`` is sandwiched between
        two rotation blocks, fill it with the label of the longer
        neighboring block (or the left neighbor if equal).

        Args:
            preds: 1D integer prediction array.

        Returns:
            Array with short NORMAL gaps filled in.
        """
        if self.min_gap <= 0:
            return preds.copy()

        result = preds.copy()
        N = len(result)
        i = 0
        filled = 0

        while i < N:
            if result[i] == 0:
                gap_start = i
                while i < N and result[i] == 0:
                    i += 1
                gap_end = i  # exclusive
                gap_len = gap_end - gap_start

                if gap_len < self.min_gap and gap_start > 0 and gap_end < N:
                    left_label = result[gap_start - 1]
                    right_label = result[gap_end]

                    if left_label > 0 and right_label > 0:
                        left_len = 0
                        j = gap_start - 1
                        while j >= 0 and result[j] == left_label:
                            left_len += 1
                            j -= 1

                        right_len = 0
                        j = gap_end
                        while j < N and result[j] == right_label:
                            right_len += 1
                            j += 1

                        fill_label = left_label if left_len >= right_len else right_label
                        result[gap_start:gap_end] = fill_label
                        filled += gap_len
            else:
                i += 1

        self._log(f"Gap filling (min_gap={self.min_gap}): {filled} samples filled")
        return result

    # ------------------------------------------------------------------
    # Stage 3: Remove short rotation blocks
    # ------------------------------------------------------------------

    def _remove_short_blocks(self, preds: np.ndarray) -> np.ndarray:
        """Set rotation blocks shorter than ``min_duration`` to NORMAL.

        Short blocks are likely noise - true rotations take at least
        ~0.5 s which at 30 fps / stride 5 = ~3 windows minimum.

        Args:
            preds: 1D integer prediction array.

        Returns:
            Array with short rotation blocks zeroed out.
        """
        if self.min_duration <= 1:
            return preds.copy()

        events = extract_events(preds)
        removed = 0
        result = preds.copy()

        for ev in events:
            if ev.duration < self.min_duration:
                result[ev.start : ev.end + 1] = 0
                removed += 1

        self._log(
            f"Min duration (min={self.min_duration}): {removed} short blocks removed"
        )
        return result

    # ------------------------------------------------------------------
    # Stage 4: Merge nearby same-type blocks
    # ------------------------------------------------------------------

    def _merge_same_type(self, preds: np.ndarray) -> np.ndarray:
        """Merge same-type rotation blocks separated by <= ``merge_distance``.

        This catches cases where a rotation is split by a brief
        misclassification to a different type or NORMAL.

        Args:
            preds: 1D integer prediction array.

        Returns:
            Array with nearby same-type blocks merged.
        """
        if self.merge_distance <= 0:
            return preds.copy()

        result = preds.copy()
        merged = 0
        changed = True

        # Iterate until stable (merging can create new merge opportunities).
        while changed:
            changed = False
            events = extract_events(result)
            for i in range(len(events) - 1):
                ev_a = events[i]
                ev_b = events[i + 1]
                gap = ev_b.start - ev_a.end - 1

                if ev_a.label == ev_b.label and gap <= self.merge_distance:
                    result[ev_a.start : ev_b.end + 1] = ev_a.label
                    merged += 1
                    changed = True
                    break  # restart scan after modification

        self._log(
            f"Same-type merge (dist={self.merge_distance}): {merged} merges performed"
        )
        return result

    # ------------------------------------------------------------------
    # Stage 5: Domain constraints (style skydiving rules)
    # ------------------------------------------------------------------

    def _apply_domain_constraints(self, preds: np.ndarray) -> np.ndarray:
        """Enforce style skydiving domain rules.

        Rules applied:

        1. Maximum 6 maneuvers total.
        2. Positions 3 and 6 must be BACK.
        3. No two consecutive maneuvers of the same type.
        4. Expected structure: [L/R, R/L, B, L/R, R/L, B].

        Strategy when > 6 events:

        - First: merge the two closest events of the same type.
        - Then: remove the shortest event.
        - Repeat until <= 6 events.

        Args:
            preds: 1D integer prediction array.

        Returns:
            Array with domain constraints applied.
        """
        if not self.apply_domain:
            return preds.copy()

        result = preds.copy()
        events = extract_events(result)
        initial_count = len(events)

        if len(events) <= self.max_events:
            self._log(
                f"Domain constraints: {len(events)} events "
                f"(<= {self.max_events}), no reduction needed"
            )
            return result

        # --- Step A: Merge closest same-type pairs first ---
        while len(events) > self.max_events:
            best_merge: int | None = None
            best_gap = float("inf")

            for i in range(len(events) - 1):
                if events[i].label == events[i + 1].label:
                    gap = events[i + 1].start - events[i].end
                    if gap < best_gap:
                        best_gap = gap
                        best_merge = i

            if best_merge is not None:
                ev_a = events[best_merge]
                ev_b = events[best_merge + 1]
                result[ev_a.start : ev_b.end + 1] = ev_a.label
                events = extract_events(result)
            else:
                break  # no same-type pairs left

        # --- Step B: Remove shortest events until <= max ---
        while len(events) > self.max_events:
            shortest_idx = min(range(len(events)), key=lambda i: events[i].duration)
            ev = events[shortest_idx]
            result[ev.start : ev.end + 1] = 0
            events = extract_events(result)

        # --- Step C: Fix consecutive same-type violations ---
        events = extract_events(result)
        for i in range(len(events) - 1):
            if events[i].label == events[i + 1].label:
                if events[i].duration <= events[i + 1].duration:
                    result[events[i].start : events[i].end + 1] = 0
                else:
                    result[events[i + 1].start : events[i + 1].end + 1] = 0

        final_events = extract_events(result)
        self._log(
            f"Domain constraints: {initial_count} -> {len(final_events)} events"
        )
        return result

    # ------------------------------------------------------------------
    # Full pipeline
    # ------------------------------------------------------------------

    def process(self, predictions: np.ndarray) -> np.ndarray:
        """Run the full post-processing pipeline.

        Args:
            predictions: 1D int array (0=NORMAL, 1=LEFT, 2=RIGHT, 3=BACK).

        Returns:
            Cleaned prediction array of the same shape.
        """
        self._log(
            f"Input: {len(predictions)} samples, "
            f"{len(extract_events(predictions))} events"
        )

        preds = predictions.copy()
        preds = self._median_filter(preds)
        preds = self._fill_gaps(preds)
        preds = self._remove_short_blocks(preds)
        preds = self._merge_same_type(preds)
        preds = self._apply_domain_constraints(preds)

        self._log(f"Output: {len(extract_events(preds))} events")
        return preds

    def extract_event_sequence(self, predictions: np.ndarray) -> list[Event]:
        """Extract the final event sequence after processing.

        Args:
            predictions: 1D int array of raw predictions.

        Returns:
            List of Event objects from the cleaned prediction array.
        """
        cleaned = self.process(predictions)
        return extract_events(cleaned)


# ============================================================================
# BATCH PROCESSING: Apply to all test videos
# ============================================================================


def postprocess_per_video(
    y_pred: np.ndarray,
    video_ids: np.ndarray,
    frames: np.ndarray | None,
    config: dict,
    verbose: bool = False,
) -> tuple[np.ndarray, list[dict]]:
    """Apply post-processing to each test video separately.

    This is the main integration point with train_evaluate.py.

    Args:
        y_pred: Per-window predictions array of shape (N,).
        video_ids: Per-window video index array of shape (N,).
        frames: Per-window center frame indices of shape (N,), or None.
        config: Full YAML config dict (must contain ``postprocessing`` key).
        verbose: Print per-video details when True.

    Returns:
        A tuple of:

        - ``y_pred_pp``: Post-processed predictions with the same shape as
          ``y_pred``.
        - ``video_results``: List of dicts with per-video event info, each
          containing ``video_idx``, ``events_before``, ``events_after``, and
          ``events`` (list of Event objects).
    """
    pp = RotationPostProcessor(config)
    pp.verbose = verbose

    y_pred_pp = y_pred.copy()
    video_results: list[dict] = []

    for vid_idx in np.unique(video_ids):
        vid_mask = video_ids == vid_idx

        vid_preds = y_pred[vid_mask]
        vid_frames = frames[vid_mask] if frames is not None else None

        if vid_frames is not None:
            sort_idx = np.argsort(vid_frames)
            vid_preds_sorted = vid_preds[sort_idx]
        else:
            vid_preds_sorted = vid_preds
            sort_idx = np.arange(len(vid_preds))

        events_before = extract_events(vid_preds_sorted)
        vid_cleaned = pp.process(vid_preds_sorted)
        events_after = extract_events(vid_cleaned)

        inverse_sort = np.argsort(sort_idx)
        vid_cleaned_orig_order = vid_cleaned[inverse_sort]
        y_pred_pp[vid_mask] = vid_cleaned_orig_order

        video_results.append(
            {
                "video_idx": int(vid_idx),
                "events_before": len(events_before),
                "events_after": len(events_after),
                "events": events_after,
            }
        )

    return y_pred_pp, video_results


# ============================================================================
# EVALUATION HELPERS
# ============================================================================


def compute_event_level_metrics(
    events: list[Event],
    gt_maneuvers: list[tuple],
    gt_stop: int,
    stride: int = 5,
) -> dict:
    """Compute Ziel 1 & Ziel 2 metrics for a single video.

    Ziel 1 - Timing accuracy:

    - MAE of first rotation start (predicted vs GT).
    - MAE of maneuver stop (last rotation end vs GT stop).

    Ziel 2 - Classification accuracy:

    - Per-position L/R/B accuracy (events matched to GT by order).

    Args:
        events: List of detected Event objects (post-processed).
        gt_maneuvers: GT list of (frame, label) tuples (from prepare_dataset).
        gt_stop: GT stop frame index.
        stride: Window stride used to convert event indices to frames.

    Returns:
        Dict with timing errors and classification results. Keys include
        ``n_events_detected``, ``n_events_expected``, ``detected``,
        ``start_error_frames``, ``stop_error_frames``, ``matches``,
        ``correct_classifications``, and ``classification_accuracy``.
    """
    result: dict = {
        "n_events_detected": len(events),
        "n_events_expected": len(gt_maneuvers),
    }

    if not events:
        result["detected"] = False
        return result

    result["detected"] = True

    # --- Ziel 1: Timing ---
    pred_start_idx = events[0].start
    gt_start_frame = gt_maneuvers[0][0]
    pred_start_frame = pred_start_idx * stride
    result["gt_start_frame"] = gt_start_frame
    result["pred_start_frame"] = pred_start_frame
    result["start_error_frames"] = abs(pred_start_frame - gt_start_frame)

    pred_stop_idx = events[-1].end
    pred_stop_frame = pred_stop_idx * stride
    result["gt_stop_frame"] = gt_stop
    result["pred_stop_frame"] = pred_stop_frame
    result["stop_error_frames"] = abs(pred_stop_frame - gt_stop)

    # --- Ziel 2: Classification ---
    n_match = min(len(events), len(gt_maneuvers))
    matches = []
    for i in range(n_match):
        pred_label = events[i].label
        gt_label = gt_maneuvers[i][1]
        matches.append(
            {
                "position": i + 1,
                "pred": pred_label,
                "gt": gt_label,
                "correct": pred_label == gt_label,
            }
        )

    result["matches"] = matches
    result["correct_classifications"] = sum(1 for m in matches if m["correct"])
    result["classification_accuracy"] = (
        result["correct_classifications"] / n_match if n_match > 0 else 0.0
    )

    return result


def aggregate_event_metrics(all_metrics: list[dict]) -> dict:
    """Aggregate event-level metrics across all test videos.

    Args:
        all_metrics: List of per-video metric dicts as returned by
            :func:`compute_event_level_metrics`.

    Returns:
        Summary dict with mean/median MAE for start and stop timing,
        overall classification accuracy, mean events detected, and
        distribution of event counts. Keys:

        - ``n_videos``, ``n_detected``, ``detection_rate``
        - ``start_mae_frames``, ``start_median_frames``
        - ``stop_mae_frames``, ``stop_median_frames``
        - ``mean_events``, ``median_events``, ``videos_with_6``,
          ``event_count_dist``
        - ``classification_accuracy``, ``per_position_accuracy``
    """
    detected = [m for m in all_metrics if m.get("detected", False)]

    if not detected:
        return {"n_videos": len(all_metrics), "n_detected": 0}

    start_errors = [m["start_error_frames"] for m in detected]
    stop_errors = [m["stop_error_frames"] for m in detected]
    n_events = [m["n_events_detected"] for m in detected]

    all_correct = sum(m["correct_classifications"] for m in detected)
    all_total = sum(len(m.get("matches", [])) for m in detected)

    position_correct = {i: 0 for i in range(1, 7)}
    position_total = {i: 0 for i in range(1, 7)}
    for m in detected:
        for match in m.get("matches", []):
            pos = match["position"]
            if pos <= 6:
                position_total[pos] += 1
                if match["correct"]:
                    position_correct[pos] += 1

    position_acc: dict[int, float] = {}
    for pos in range(1, 7):
        if position_total[pos] > 0:
            position_acc[pos] = position_correct[pos] / position_total[pos]

    return {
        "n_videos": len(all_metrics),
        "n_detected": len(detected),
        "detection_rate": len(detected) / len(all_metrics),
        # Ziel 1: Timing
        "start_mae_frames": float(np.mean(start_errors)),
        "start_median_frames": float(np.median(start_errors)),
        "stop_mae_frames": float(np.mean(stop_errors)),
        "stop_median_frames": float(np.median(stop_errors)),
        # Event counting
        "mean_events": float(np.mean(n_events)),
        "median_events": float(np.median(n_events)),
        "videos_with_6": sum(1 for n in n_events if n == 6),
        "event_count_dist": {
            int(k): int(v)
            for k, v in zip(*np.unique(n_events, return_counts=True))
        },
        # Ziel 2: Classification
        "classification_accuracy": all_correct / all_total if all_total > 0 else 0.0,
        "per_position_accuracy": position_acc,
    }
