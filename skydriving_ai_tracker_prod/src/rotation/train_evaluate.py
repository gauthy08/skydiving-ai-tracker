"""
Experiment 2 - Stufe 3+4: Train & Evaluate (with Post-Processing)

Trains all model variants on the prepared dataset, applies post-processing,
and generates detailed comparison reports including per-video breakdowns.

Changes vs. original:
  - Integrates postprocess.py for event cleanup
  - Before/after PP comparison in report
  - Per-video GT vs. Prediction breakdown
  - Event-level metrics (Ziel 1: timing, Ziel 2: classification)
  - Saves detailed per-video JSON for visualization
"""

import json
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from torch.utils.data import DataLoader, TensorDataset

from src.common.config import load_config, resolve_path
from src.common.constants import RotationClass
from src.rotation.models import AlgorithmicDetector, create_model
from src.rotation.postprocess import (
    RotationPostProcessor,
    aggregate_event_metrics,
    compute_event_level_metrics,
    events_to_predictions,
    extract_events,
    postprocess_per_video,
)


LABEL_NAMES: dict[int, str] = {
    RotationClass.NORMAL: "NORMAL",
    RotationClass.LEFT: "LEFT",
    RotationClass.RIGHT: "RIGHT",
    RotationClass.BACK: "BACK",
}

LABEL_SHORT: dict[int, str] = {
    RotationClass.NORMAL: "·",
    RotationClass.LEFT: "L",
    RotationClass.RIGHT: "R",
    RotationClass.BACK: "B",
}


# ============================================================================
# DATA LOADING
# ============================================================================


def load_dataset(dataset_dir: Path, pose_name: str) -> dict:
    """Load a pickled dataset for a given pose model.

    Args:
        dataset_dir: Directory containing dataset pickle files.
        pose_name: Name of the pose model (e.g. ``"pose_n"``).

    Returns:
        Deserialized dataset dict with train/val/test splits.
    """
    path = dataset_dir / f"dataset_{pose_name}.pkl"
    with open(path, "rb") as f:
        return pickle.load(f)


# ============================================================================
# CLASS WEIGHTS
# ============================================================================


def compute_class_weights(y_train: np.ndarray, n_classes: int) -> torch.Tensor:
    """Compute inverse-frequency class weights for imbalanced classes.

    Args:
        y_train: Integer label array for the training split.
        n_classes: Total number of classes.

    Returns:
        Float tensor of shape ``(n_classes,)`` with per-class weights.
    """
    counts = np.bincount(y_train, minlength=n_classes).astype(float)
    counts = np.maximum(counts, 1)
    weights = len(y_train) / (n_classes * counts)
    return torch.FloatTensor(weights)


# ============================================================================
# TRAINING
# ============================================================================


def train_neural(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg: dict,
    class_weights: torch.Tensor,
    device: str,
) -> dict:
    """Train a neural model (CNN1D or GRU) with early stopping.

    Args:
        model: PyTorch model to train.
        train_loader: DataLoader for the training split.
        val_loader: DataLoader for the validation split.
        cfg: Training config dict containing ``learning_rate``, ``epochs``,
            and ``patience`` keys.
        class_weights: Per-class loss weights tensor.
        device: PyTorch device string (``"cpu"`` or ``"cuda"``).

    Returns:
        History dict with ``"train_loss"``, ``"val_loss"``, and ``"val_acc"``
        lists (one entry per epoch).
    """
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=7, factor=0.5
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))

    best_val_loss = float("inf")
    best_state = None
    patience_counter = 0
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": [], "val_acc": []}

    for epoch in range(cfg["epochs"]):
        # Train
        model.train()
        train_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(X_batch)
        train_loss /= len(train_loader.dataset)

        # Validate
        model.eval()
        val_loss = 0.0
        correct = 0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                logits = model(X_batch)
                val_loss += criterion(logits, y_batch).item() * len(X_batch)
                correct += (logits.argmax(1) == y_batch).sum().item()
        val_loss /= len(val_loader.dataset)
        val_acc = correct / len(val_loader.dataset)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        scheduler.step(val_loss)

        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        if (epoch + 1) % 10 == 0:
            print(
                f"    Epoch {epoch + 1:3d}: "
                f"train_loss={train_loss:.4f}, "
                f"val_loss={val_loss:.4f}, "
                f"val_acc={val_acc:.3f}"
            )

        if patience_counter >= cfg["patience"]:
            print(f"    Early stopping at epoch {epoch + 1}")
            break

    # Restore best weights
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    return history


# ============================================================================
# EVALUATION
# ============================================================================


def evaluate_neural(
    model: nn.Module, test_loader: DataLoader, device: str
) -> np.ndarray:
    """Collect class predictions from a trained neural model.

    Args:
        model: Trained PyTorch model in eval mode.
        test_loader: DataLoader for the test split.
        device: PyTorch device string.

    Returns:
        1-D integer array of predicted class indices.
    """
    model.eval()
    all_preds: list[np.ndarray] = []
    with torch.no_grad():
        for X_batch, _ in test_loader:
            X_batch = X_batch.to(device)
            logits = model(X_batch)
            preds = logits.argmax(1).cpu().numpy()
            all_preds.append(preds)
    return np.concatenate(all_preds)


def evaluate_algorithmic(
    detector: AlgorithmicDetector,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> np.ndarray:
    """Run an algorithmic detector and return binary predictions.

    Args:
        detector: Fitted :class:`AlgorithmicDetector` instance.
        X_test: Test feature windows array.
        y_test: Ground-truth labels (unused, kept for API symmetry).

    Returns:
        Binary integer array (0 = NORMAL, 1 = ROTATING).
    """
    preds = detector.predict_windows(X_test)
    return preds


# ============================================================================
# PER-VIDEO ANALYSIS
# ============================================================================


def analyze_video_detail(
    vid_preds_raw: np.ndarray,
    vid_preds_pp: np.ndarray,
    vid_frames: np.ndarray,
    gt_data: dict,
    stride: int = 5,
) -> dict:
    """Produce a detailed GT-vs-prediction comparison for a single video.

    Compares raw predictions, post-processed predictions, and ground-truth
    maneuver annotations at both event and timing levels.

    Args:
        vid_preds_raw: Frame-level predictions before post-processing.
        vid_preds_pp: Frame-level predictions after post-processing.
        vid_frames: Absolute frame indices corresponding to each prediction.
        gt_data: Ground-truth dict with ``"maneuvers"``, ``"stop_frame"``,
            and optional ``"exit_frame"`` keys.
        stride: Window stride used when building the dataset (in frames).

    Returns:
        Dict containing:

        - ``gt_events``: list of GT maneuver dicts.
        - ``gt_stop`` / ``gt_exit``: frame numbers.
        - ``raw_events`` / ``pp_events``: predicted event dicts with frame info.
        - ``n_events_raw`` / ``n_events_pp``: event counts.
        - ``matches``: position-aligned GT/pred comparison list.
        - ``timing``: first-rotation and stop timing error.
        - ``n_correct`` / ``n_matched``: classification summary counts.
    """
    gt_maneuvers = gt_data["maneuvers"]
    gt_stop = gt_data["stop_frame"]
    gt_exit = gt_data.get("exit_frame")

    # --- Extract events ---
    events_raw = extract_events(vid_preds_raw)
    events_pp = extract_events(vid_preds_pp)

    # --- Build GT event list for comparison ---
    gt_events: list[dict] = []
    for i, (frame, label) in enumerate(gt_maneuvers):
        if i + 1 < len(gt_maneuvers):
            end_frame = gt_maneuvers[i + 1][0] - 1
        else:
            end_frame = gt_stop
        gt_events.append(
            {
                "position": i + 1,
                "label": label,
                "label_name": LABEL_NAMES[label],
                "start_frame": frame,
                "end_frame": end_frame,
            }
        )

    # --- Convert predicted event indices to approximate frame numbers ---
    def events_to_frame_info(events: list, frames_array: np.ndarray) -> list[dict]:
        """Map window-index events to frame numbers.

        Args:
            events: List of event objects with ``start``, ``end``, ``label``,
                ``label_name``, and ``duration`` attributes.
            frames_array: Array mapping window indices to absolute frame numbers.

        Returns:
            List of dicts with start/end frame and duration information.
        """
        result = []
        for ev in events:
            start_frame = (
                int(frames_array[ev.start]) if ev.start < len(frames_array) else 0
            )
            end_frame = int(frames_array[min(ev.end, len(frames_array) - 1)])
            result.append(
                {
                    "label": ev.label,
                    "label_name": ev.label_name,
                    "start_idx": ev.start,
                    "end_idx": ev.end,
                    "start_frame": start_frame,
                    "end_frame": end_frame,
                    "duration_windows": ev.duration,
                    "duration_frames": end_frame - start_frame,
                }
            )
        return result

    raw_frame_events = events_to_frame_info(events_raw, vid_frames)
    pp_frame_events = events_to_frame_info(events_pp, vid_frames)

    # --- Match PP events to GT by position order ---
    n_match = min(len(pp_frame_events), len(gt_events))
    matches: list[dict] = []
    for i in range(n_match):
        pred = pp_frame_events[i]
        gt = gt_events[i]
        matches.append(
            {
                "position": i + 1,
                "gt_label": gt["label_name"],
                "pred_label": pred["label_name"],
                "correct": pred["label"] == gt["label"],
                "gt_start": gt["start_frame"],
                "pred_start": pred["start_frame"],
                "start_error": pred["start_frame"] - gt["start_frame"],
                "gt_end": gt["end_frame"],
                "pred_end": pred["end_frame"],
            }
        )

    # --- Timing metrics ---
    timing: dict[str, Any] = {}
    if pp_frame_events and gt_maneuvers:
        timing["gt_first_rotation"] = gt_maneuvers[0][0]
        timing["pred_first_rotation"] = pp_frame_events[0]["start_frame"]
        timing["start_error"] = (
            timing["pred_first_rotation"] - timing["gt_first_rotation"]
        )

        timing["gt_stop"] = gt_stop
        timing["pred_stop"] = pp_frame_events[-1]["end_frame"]
        timing["stop_error"] = timing["pred_stop"] - timing["gt_stop"]

    return {
        "gt_events": gt_events,
        "gt_stop": gt_stop,
        "gt_exit": gt_exit,
        "raw_events": raw_frame_events,
        "pp_events": pp_frame_events,
        "n_events_raw": len(events_raw),
        "n_events_pp": len(events_pp),
        "matches": matches,
        "timing": timing,
        "n_correct": sum(1 for m in matches if m["correct"]),
        "n_matched": n_match,
    }


def format_video_report(video_name: str, detail: dict) -> str:
    """Format a human-readable per-video comparison report.

    Produces a box-drawing report showing the GT maneuver sequence, raw
    prediction events, post-processed events, position-aligned matching,
    and timing / classification summary.

    Args:
        video_name: Identifier string for the video (used in the header).
        detail: Detail dict as returned by :func:`analyze_video_detail`.

    Returns:
        Multi-line string with the formatted report.
    """
    lines: list[str] = []
    lines.append(f"┌{'─' * 65}")
    lines.append(f"│ VIDEO: {video_name}")
    lines.append(f"├{'─' * 65}")

    # GT sequence
    lines.append("│ GT Sequence:")
    for gt in detail["gt_events"]:
        suffix = ""
        if gt["position"] == len(detail["gt_events"]):
            suffix = f"  → STOP @ {detail['gt_stop']}"
        lines.append(
            f"│   Pos {gt['position']}: {gt['label_name']:<6s} "
            f"@ frame {gt['start_frame']:5d}{suffix}"
        )

    # Raw predictions
    lines.append("│")
    raw_str = "  ".join(
        f"{e['label_name'][0]}({e['start_frame']}-{e['end_frame']})"
        for e in detail["raw_events"]
    )
    lines.append(
        f"│ Raw Prediction: {detail['n_events_raw']} events "
        f"(expected: {len(detail['gt_events'])})"
    )
    # Wrap long lines
    if len(raw_str) > 60:
        parts = raw_str.split("  ")
        chunk = "│   "
        for p in parts:
            if len(chunk) + len(p) > 68:
                lines.append(chunk)
                chunk = "│   "
            chunk += p + "  "
        if chunk.strip("│ "):
            lines.append(chunk.rstrip())
    else:
        lines.append(f"│   {raw_str}")

    # Post-processed
    lines.append("│")
    pp_str = "  ".join(
        f"{e['label_name'][0]}({e['start_frame']}-{e['end_frame']})"
        for e in detail["pp_events"]
    )
    lines.append(f"│ Post-Processed: {detail['n_events_pp']} events")
    lines.append(f"│   {pp_str}")

    # Matching
    lines.append("│")
    lines.append("│ Matching:")
    for m in detail["matches"]:
        status = "✓" if m["correct"] else "✗"
        lines.append(
            f"│   Pos {m['position']}: "
            f"GT={m['gt_label']:<6s} Pred={m['pred_label']:<6s} {status}  "
            f"(Δstart = {m['start_error']:+d} frames)"
        )

    # Summary
    lines.append("│")
    t = detail["timing"]
    if t:
        lines.append(
            f"│ Timing: Start Δ={t['start_error']:+d}f | "
            f"Stop Δ={t['stop_error']:+d}f"
        )
    n_correct = detail["n_correct"]
    n_match = detail["n_matched"]
    acc = n_correct / n_match * 100 if n_match > 0 else 0
    lines.append(f"│ Classification: {n_correct}/{n_match} correct ({acc:.1f}%)")
    lines.append(f"└{'─' * 65}")

    return "\n".join(lines)


# ============================================================================
# REPORT GENERATION
# ============================================================================


def generate_report(results: dict, out_dir: Path) -> None:
    """Generate and save the comparison report with per-video details.

    Writes three output files to *out_dir*:

    - ``comparison_report.txt``: human-readable text report.
    - ``comparison_results.json``: serializable scalar metrics.
    - ``per_video_details.json``: per-video event and matching data.

    Args:
        results: Mapping of ``"{method}_{pose}"`` keys to result dicts
            as returned by :func:`run_single`.
        out_dir: Directory in which to write the output files.
    """
    report_path = out_dir / "comparison_report.txt"
    json_path = out_dir / "comparison_results.json"
    detail_path = out_dir / "per_video_details.json"

    lines: list[str] = []
    lines.append("=" * 80)
    lines.append(" EXPERIMENT 2 – ROTATION DETECTION COMPARISON")
    lines.append("=" * 80)

    all_video_details: dict[str, dict] = {}

    for key, res in results.items():
        lines.append(f"\n{'─' * 70}")
        lines.append(f" {key}")
        lines.append(f"{'─' * 70}")

        # Rotation-only metrics (PRIMARY)
        if "rotation_only_report" in res:
            lines.append(
                "\n  ROTATION-ONLY Classification (L/R/B, excluding NORMAL):"
            )
            lines.append(f"  {res['rotation_only_report']}")
            lines.append(
                f"  Rotation-only accuracy: {res['rotation_only_accuracy']:.3f}"
            )
            lines.append(
                f"  Rotation-only F1 (macro): {res['rotation_only_f1_macro']:.3f}"
            )

        # Binary
        if "binary_accuracy" in res:
            lines.append("\n  Binary (NORMAL vs ROTATING):")
            lines.append(f"    Accuracy: {res['binary_accuracy']:.3f}")
            lines.append(f"    F1:       {res['binary_f1']:.3f}")

        # Full 4-class (reference only)
        if "accuracy_full" in res:
            lines.append("\n  Full 4-class (incl. NORMAL, for reference):")
            lines.append(f"    Accuracy: {res['accuracy_full']:.3f}")
            lines.append(f"    F1 macro: {res['f1_macro_full']:.3f}")

        # Event counting: BEFORE Post-Processing
        if "mean_events_per_video_raw" in res:
            lines.append("\n  Per-Video Event Counting (BEFORE Post-Processing):")
            lines.append(
                f"    Mean rotations/video:   "
                f"{res['mean_events_per_video_raw']:.1f} (expected: 6)"
            )
            lines.append(
                f"    Median rotations/video: "
                f"{res['median_events_per_video_raw']:.1f}"
            )
            lines.append(
                f"    Videos with exactly 6:  "
                f"{res['videos_with_6_raw']}/{res['videos_tested']}"
            )

        # Event counting: AFTER Post-Processing
        if "mean_events_per_video_pp" in res:
            lines.append("\n  Per-Video Event Counting (AFTER Post-Processing):")
            lines.append(
                f"    Mean rotations/video:   "
                f"{res['mean_events_per_video_pp']:.1f} (expected: 6)"
            )
            lines.append(
                f"    Median rotations/video: "
                f"{res['median_events_per_video_pp']:.1f}"
            )
            lines.append(
                f"    Videos with exactly 6:  "
                f"{res['videos_with_6_pp']}/{res['videos_tested']}"
            )

        # Event-level metrics (Ziel 1 + Ziel 2)
        if "event_metrics_agg" in res:
            agg = res["event_metrics_agg"]
            lines.append("\n  Event-Level Metrics (Ziel 1 + Ziel 2):")
            lines.append(
                f"    Start timing MAE:       "
                f"{agg.get('start_mae_frames', 0):.1f} frames "
                f"(median: {agg.get('start_median_frames', 0):.1f})"
            )
            lines.append(
                f"    Stop timing MAE:        "
                f"{agg.get('stop_mae_frames', 0):.1f} frames "
                f"(median: {agg.get('stop_median_frames', 0):.1f})"
            )
            lines.append(
                f"    Classification accuracy: "
                f"{agg.get('classification_accuracy', 0):.1%}"
            )
            lines.append(
                f"    Mean events detected:    " f"{agg.get('mean_events', 0):.1f}"
            )
            lines.append(
                f"    Videos with exactly 6:   "
                f"{agg.get('videos_with_6', 0)}/{agg.get('n_detected', 0)}"
            )

            pos_acc = agg.get("per_position_accuracy", {})
            if pos_acc:
                pos_str = "  ".join(
                    f"P{p}:{a:.0%}" for p, a in sorted(pos_acc.items())
                )
                lines.append(f"    Per-position accuracy:   {pos_str}")

        # Per-video details
        if "video_details" in res:
            lines.append(f"\n  {'═' * 66}")
            lines.append(
                f"  PER-VIDEO BREAKDOWN ({len(res['video_details'])} test videos)"
            )
            lines.append(f"  {'═' * 66}")
            for vname, detail in res["video_details"].items():
                lines.append("")
                video_report = format_video_report(vname, detail)
                for line in video_report.split("\n"):
                    lines.append(f"  {line}")

            all_video_details[key] = {
                vname: {
                    k: v
                    for k, v in detail.items()
                    if k != "raw_events"  # skip raw events to keep JSON manageable
                }
                for vname, detail in res["video_details"].items()
            }

        if "note" in res:
            lines.append(f"\n  Note: {res['note']}")

        if "training_time" in res:
            lines.append(f"\n  Training time: {res['training_time']:.1f}s")

    report_text = "\n".join(lines)
    print(report_text)

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_text)

    # JSON serialisation helper
    def convert(obj: Any) -> Any:
        """Convert numpy scalars and arrays for JSON serialisation."""
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    # Filter out non-serialisable items for the summary JSON
    json_results: dict[str, dict] = {}
    for key, res in results.items():
        json_res: dict = {}
        for k, v in res.items():
            if k in ("video_details",):
                continue  # saved separately
            if k == "history":
                json_res[k] = v
            else:
                try:
                    json.dumps(v, default=convert)
                    json_res[k] = v
                except (TypeError, ValueError):
                    pass
        json_results[key] = json_res

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(json_results, f, indent=2, default=convert)

    with open(detail_path, "w", encoding="utf-8") as f:
        json.dump(all_video_details, f, indent=2, default=convert)

    print(f"\n  Report:         {report_path}")
    print(f"  JSON:           {json_path}")
    print(f"  Video details:  {detail_path}")


# ============================================================================
# EVALUATION LOGIC
# ============================================================================


def count_contiguous_events(preds: np.ndarray) -> dict[str, int]:
    """Count contiguous rotation blocks in a prediction sequence.

    Used to estimate raw (pre-post-processing) event counts per video.

    Args:
        preds: 1-D integer array of class predictions.

    Returns:
        Dict mapping class names ``"LEFT"``, ``"RIGHT"``, ``"BACK"`` to their
        respective contiguous-block counts.
    """
    counts: dict[str, int] = {"LEFT": 0, "RIGHT": 0, "BACK": 0}
    for cls_id, cls_name in [
        (RotationClass.LEFT, "LEFT"),
        (RotationClass.RIGHT, "RIGHT"),
        (RotationClass.BACK, "BACK"),
    ]:
        in_block = False
        for p in preds:
            if p == cls_id and not in_block:
                counts[cls_name] += 1
                in_block = True
            elif p != cls_id:
                in_block = False
    return counts


def run_single(
    method_cfg: dict,
    dataset: dict,
    train_cfg: dict,
    pp_cfg: dict,
    device: str,
) -> dict:
    """Run training (if neural) and evaluation for one method/dataset pair.

    For neural models (CNN1D, GRU) this trains the model, then evaluates
    rotation-only, full 4-class, and binary metrics, runs per-video analysis
    with post-processing, and saves the trained weights.

    For the algorithmic baseline only binary metrics are computed.

    Args:
        method_cfg: Method config dict with at minimum ``"name"`` and
            ``"type"`` keys.
        dataset: Dataset dict as returned by :func:`load_dataset`.
        train_cfg: Training hyper-parameter dict (``learning_rate``,
            ``epochs``, ``patience``, ``batch_size``, ``model_save_dir``).
        pp_cfg: Post-processing parameter dict passed to
            :func:`postprocess_per_video`.
        device: PyTorch device string.

    Returns:
        Result dict with metric scalars, histories, per-video details, and
        timing information.
    """
    method_name = method_cfg["name"]
    mtype = method_cfg["type"]
    result: dict = {}

    X_train, y_train = dataset["X_train"], dataset["y_train"]
    X_val, y_val = dataset["X_val"], dataset["y_val"]
    X_test, y_test = dataset["X_test"], dataset["y_test"]
    class_names = dataset["class_names"]

    t0 = time.time()

    if mtype == "algorithmic":
        detector = create_model(method_cfg, 0, 0)
        y_pred_binary = evaluate_algorithmic(detector, X_test, y_test)

        y_test_binary = (y_test > 0).astype(np.int64)
        result["binary_accuracy"] = accuracy_score(y_test_binary, y_pred_binary)
        result["binary_f1"] = f1_score(
            y_test_binary, y_pred_binary, average="binary"
        )
        result["confusion_binary"] = confusion_matrix(
            y_test_binary, y_pred_binary
        ).tolist()
        result["note"] = "Algorithmic: binary only (NORMAL vs ROTATING)"

    else:
        # Neural model
        model = create_model(method_cfg, dataset["feature_dim"], dataset["n_classes"])

        train_ds = TensorDataset(
            torch.FloatTensor(X_train), torch.LongTensor(y_train)
        )
        val_ds = TensorDataset(torch.FloatTensor(X_val), torch.LongTensor(y_val))
        test_ds = TensorDataset(torch.FloatTensor(X_test), torch.LongTensor(y_test))

        train_loader = DataLoader(
            train_ds,
            batch_size=train_cfg["batch_size"],
            shuffle=True,
            num_workers=0,
        )
        val_loader = DataLoader(
            val_ds, batch_size=train_cfg["batch_size"], num_workers=0
        )
        test_loader = DataLoader(
            test_ds, batch_size=train_cfg["batch_size"], num_workers=0
        )

        weights = compute_class_weights(y_train, dataset["n_classes"])

        print(f"\n  Training {method_name}...")
        history = train_neural(
            model, train_loader, val_loader, train_cfg, weights, device
        )
        result["history"] = {
            k: [float(v) for v in vals] for k, vals in history.items()
        }

        y_pred = evaluate_neural(model, test_loader, device)

        # Rotation-only metrics (exclude NORMAL=0)
        rot_mask = y_test > 0
        y_test_rot = y_test[rot_mask]
        y_pred_rot = y_pred[rot_mask]
        rot_names = class_names[1:]

        result["rotation_only_accuracy"] = accuracy_score(y_test_rot, y_pred_rot)
        result["rotation_only_f1_macro"] = f1_score(
            y_test_rot,
            y_pred_rot,
            average="macro",
            labels=[1, 2, 3],
            zero_division=0,
        )
        result["rotation_only_report"] = classification_report(
            y_test_rot,
            y_pred_rot,
            labels=[1, 2, 3],
            target_names=rot_names,
            zero_division=0,
        )
        result["rotation_only_confusion"] = confusion_matrix(
            y_test_rot, y_pred_rot, labels=[1, 2, 3]
        ).tolist()

        # Full 4-class metrics
        result["accuracy_full"] = accuracy_score(y_test, y_pred)
        result["f1_macro_full"] = f1_score(y_test, y_pred, average="macro")
        result["classification_report_full"] = classification_report(
            y_test, y_pred, target_names=class_names, zero_division=0
        )
        result["confusion_matrix_full"] = confusion_matrix(y_test, y_pred).tolist()

        # Binary metrics
        y_pred_binary = (y_pred > 0).astype(np.int64)
        y_test_binary = (y_test > 0).astype(np.int64)
        result["binary_accuracy"] = accuracy_score(y_test_binary, y_pred_binary)
        result["binary_f1"] = f1_score(
            y_test_binary, y_pred_binary, average="binary"
        )

        # Per-video analysis (before + after post-processing)
        if "video_ids_test" in dataset and "frames_test" in dataset:
            video_ids = dataset["video_ids_test"]
            video_names = dataset["video_names"]
            frames_test = dataset["frames_test"]
            video_gt_data = dataset.get("video_gt_data", {})
            stride = dataset.get("config", {}).get("dataset", {}).get("stride", 5)

            # BEFORE post-processing: event counts
            event_stats_raw: list[int] = []
            for vid_idx in np.unique(video_ids):
                vid_mask = video_ids == vid_idx
                vid_preds = y_pred[vid_mask]
                counts = count_contiguous_events(vid_preds)
                event_stats_raw.append(sum(counts.values()))

            result["mean_events_per_video_raw"] = float(np.mean(event_stats_raw))
            result["median_events_per_video_raw"] = float(
                np.median(event_stats_raw)
            )
            result["videos_with_6_raw"] = sum(
                1 for t in event_stats_raw if t == 6
            )
            result["videos_tested"] = len(event_stats_raw)

            # AFTER post-processing
            y_pred_pp, pp_video_results = postprocess_per_video(
                y_pred, video_ids, frames_test, pp_cfg, verbose=False
            )

            event_stats_pp = [vr["events_after"] for vr in pp_video_results]
            result["mean_events_per_video_pp"] = float(np.mean(event_stats_pp))
            result["median_events_per_video_pp"] = float(np.median(event_stats_pp))
            result["videos_with_6_pp"] = sum(
                1 for t in event_stats_pp if t == 6
            )

            # Per-video detailed analysis
            video_details: dict[str, dict] = {}
            event_metrics_list: list[dict] = []

            for vid_idx in np.unique(video_ids):
                vid_mask = video_ids == vid_idx
                vid_name = video_names[vid_idx]

                vid_frames = frames_test[vid_mask]
                sort_idx = np.argsort(vid_frames)
                vid_frames_sorted = vid_frames[sort_idx]

                vid_preds_raw = y_pred[vid_mask][sort_idx]
                vid_preds_pp = y_pred_pp[vid_mask][sort_idx]

                gt = video_gt_data.get(vid_name)
                if gt is None:
                    continue

                detail = analyze_video_detail(
                    vid_preds_raw, vid_preds_pp, vid_frames_sorted, gt, stride
                )
                video_details[vid_name] = detail

                pp_events = extract_events(vid_preds_pp)
                metrics = compute_event_level_metrics(
                    pp_events, gt["maneuvers"], gt["stop_frame"], stride
                )
                event_metrics_list.append(metrics)

            result["video_details"] = video_details
            result["event_metrics_agg"] = aggregate_event_metrics(event_metrics_list)

        # Save model weights
        model_dir = Path(
            train_cfg.get("model_save_dir", "results/rotation_detection/models")
        )
        model_dir.mkdir(parents=True, exist_ok=True)
        pose_name = dataset["pose_model"]
        torch.save(
            model.state_dict(), model_dir / f"{method_name}_{pose_name}.pt"
        )

    result["training_time"] = time.time() - t0
    return result


# ============================================================================
# PUBLIC ENTRY POINT
# ============================================================================


def run_train_evaluate(
    cfg: dict,
    pose_name: str | None = None,
    method_name: str | None = None,
) -> dict:
    """Train and evaluate all (or selected) method/pose combinations.

    This is the primary entry point for the module.  It reads dataset
    paths and training settings from *cfg*, iterates over the requested
    pose-model / method combinations, runs :func:`run_single` for each,
    then calls :func:`generate_report` to write output files.

    Args:
        cfg: Loaded config dict as returned by
            :func:`src.common.config.load_config`.  Must contain
            ``paths.output_dir``, ``pose_models``, ``methods``,
            ``training``, and optionally ``postprocessing`` sections.
        pose_name: If given, only process this pose model (e.g.
            ``"pose_n"``).  Defaults to all pose models in the config.
        method_name: If given, only run this method (e.g. ``"GRU"``).
            Defaults to all methods in the config.

    Returns:
        Results dict mapping ``"{method}_{pose}"`` keys to per-run result
        dicts as returned by :func:`run_single`.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = resolve_path(cfg, "paths", "output_dir")
    dataset_dir = out_dir / "datasets"
    out_dir.mkdir(parents=True, exist_ok=True)

    pp_cfg = cfg.get(
        "postprocessing",
        {
            "median_kernel": 5,
            "min_gap": 3,
            "min_duration": 3,
            "merge_distance": 5,
            "apply_domain": True,
            "max_events": 6,
        },
    )

    print("=" * 70)
    print(" TRAIN & EVALUATE – Experiment 2 (with Post-Processing)")
    print("=" * 70)
    print(f"  Device: {device}")
    print(
        f"  Post-processing: median_k={pp_cfg.get('median_kernel', 5)}, "
        f"min_gap={pp_cfg.get('min_gap', 3)}, "
        f"min_dur={pp_cfg.get('min_duration', 3)}, "
        f"merge_dist={pp_cfg.get('merge_distance', 5)}"
    )

    pose_models = (
        [pose_name] if pose_name else [p["name"] for p in cfg["pose_models"]]
    )
    methods = (
        [next(m for m in cfg["methods"] if m["name"] == method_name)]
        if method_name
        else cfg["methods"]
    )

    results: dict = {}
    train_cfg = cfg["training"]
    train_cfg["model_save_dir"] = str(out_dir / "models")

    for pname in pose_models:
        print(f"\n{'=' * 50}")
        print(f"  Pose model: {pname}")
        print(f"{'=' * 50}")

        dataset = load_dataset(dataset_dir, pname)
        print(
            f"  Train: {len(dataset['X_train'])}, "
            f"Val: {len(dataset['X_val'])}, "
            f"Test: {len(dataset['X_test'])}"
        )

        for method_cfg in methods:
            key = f"{method_cfg['name']}_{pname}"
            print(f"\n  ── {key} ──")
            results[key] = run_single(method_cfg, dataset, train_cfg, pp_cfg, device)

    print(f"\n{'=' * 70}")
    generate_report(results, out_dir)
    print("=" * 70)

    return results
