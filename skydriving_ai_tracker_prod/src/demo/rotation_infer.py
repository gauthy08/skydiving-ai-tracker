"""Single-video rotation inference for the demo pipeline.

Reuses the Experiment 2 feature engineering, windowing, GRU model, and 5-stage
post-processing — but for one video at a time, producing both a per-frame rotation
label track (for overlay) and a cleaned event sequence (for GT comparison).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from src.common.constants import N_FEATURES_PER_FRAME, ROTATION_CLASS_NAMES
from src.rotation.models import create_model
from src.rotation.postprocess import extract_events, RotationPostProcessor
from src.rotation.prepare_dataset import (
    build_feature_vector,
    compute_engineered_features,
    compute_velocities,
    create_windows,
    normalize_keypoints,
)


@dataclass
class RotationEvent:
    """A detected rotation event mapped to video frames."""

    label: int
    label_name: str
    start_frame: int
    end_frame: int


@dataclass
class RotationResult:
    """Result of single-video rotation inference.

    Attributes:
        per_frame_labels: Integer array (total_frames,) with the current rotation
            class per frame (0=NORMAL), for overlay.
        events: Cleaned, post-processed rotation events in frame coordinates.
        n_windows: Number of feature windows evaluated.
    """

    per_frame_labels: np.ndarray
    events: list[RotationEvent] = field(default_factory=list)
    n_windows: int = 0


def load_rotation_model(
    cfg: dict,
    weights_path: Path,
    device: str,
) -> torch.nn.Module:
    """Instantiate the rotation classifier and load trained weights.

    Args:
        cfg: Loaded demo config (uses ``rotation_model`` and ``dataset.classes``).
        weights_path: Path to the trained state_dict checkpoint.
        device: Torch device string.

    Returns:
        The model in eval mode on the requested device.
    """
    n_classes = len(cfg["dataset"]["classes"])
    model = create_model(cfg["rotation_model"], N_FEATURES_PER_FRAME, n_classes)
    state = torch.load(str(weights_path), map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def infer_rotation(
    cfg: dict,
    model: torch.nn.Module,
    keypoints: np.ndarray,
    confidences: np.ndarray,
    bboxes: np.ndarray,
    has_pose: np.ndarray,
    total_frames: int,
    device: str,
    start_frame: int = 0,
    end_frame: int | None = None,
) -> RotationResult:
    """Run rotation inference for a single video from accumulated pose data.

    Args:
        cfg: Loaded demo config.
        model: Loaded rotation classifier (see :func:`load_rotation_model`).
        keypoints: (N, 17, 2) raw keypoints in full-frame coordinates.
        confidences: (N, 17) keypoint confidences.
        bboxes: (N, 4) skydiver bounding boxes (xyxy).
        has_pose: (N,) boolean mask of frames with a valid pose.
        total_frames: Number of frames in the video.
        device: Torch device string.
        start_frame: First frame of the window search (default 0). The demo passes
            the detected exit frame so rotation is only sought during freefall.
        end_frame: Last frame of the window search (default ``total_frames``). The
            demo passes the detected canopy frame.

    Returns:
        A :class:`RotationResult` with a per-frame label track and event list.
    """
    ds = cfg["dataset"]
    stride = int(ds["stride"])
    window_size = int(ds["window_size"])
    per_frame = np.zeros(total_frames, dtype=np.int64)
    if end_frame is None:
        end_frame = total_frames

    if not has_pose.any():
        return RotationResult(per_frame_labels=per_frame, events=[], n_windows=0)

    # Build 57-dim per-frame feature vectors (same pipeline as Experiment 2).
    kp_norm = normalize_keypoints(keypoints, bboxes, has_pose)
    velocities = compute_velocities(kp_norm, has_pose)
    engineered = compute_engineered_features(keypoints, confidences, bboxes, has_pose)
    features = build_feature_vector(kp_norm, confidences, velocities, engineered)

    # Sliding windows bounded by [start_frame, end_frame] (the detected exit ->
    # canopy span in the demo). No GT is used, so this is production-realistic.
    dummy_labels = np.zeros(len(features), dtype=np.int64)
    windows, _, window_frames = create_windows(
        features,
        dummy_labels,
        has_pose,
        window_size,
        stride,
        start_frame=int(start_frame),
        end_frame=int(end_frame),
        min_pose_rate_per_window=float(ds.get("min_pose_rate_per_window", 0.5)),
    )

    if not windows:
        return RotationResult(per_frame_labels=per_frame, events=[], n_windows=0)

    X = torch.FloatTensor(np.array(windows, dtype=np.float32)).to(device)
    with torch.no_grad():
        preds = model(X).argmax(1).cpu().numpy().astype(np.int64)

    # Post-process the window sequence (5-stage cleanup), then extract events.
    cleaned = RotationPostProcessor(cfg).process(preds)
    centers = np.asarray(window_frames, dtype=np.int64)

    events: list[RotationEvent] = []
    for ev in extract_events(cleaned):
        events.append(
            RotationEvent(
                label=ev.label,
                label_name=ROTATION_CLASS_NAMES.get(ev.label, "UNKNOWN"),
                start_frame=int(centers[ev.start]),
                end_frame=int(centers[min(ev.end, len(centers) - 1)]),
            )
        )

    # Per-frame label track: each frame takes the cleaned label of its nearest window
    # center, limited to the covered span (outside stays NORMAL).
    frame_idx = np.arange(total_frames)
    right = np.clip(np.searchsorted(centers, frame_idx), 0, len(centers) - 1)
    left = np.clip(right - 1, 0, len(centers) - 1)
    pick_right = np.abs(centers[right] - frame_idx) <= np.abs(frame_idx - centers[left])
    nearest = np.where(pick_right, right, left)
    per_frame = cleaned[nearest]
    half = window_size // 2
    span_lo = centers[0] - half
    span_hi = centers[-1] + half
    per_frame[(frame_idx < span_lo) | (frame_idx > span_hi)] = 0

    return RotationResult(
        per_frame_labels=per_frame.astype(np.int64),
        events=events,
        n_windows=len(windows),
    )
