"""
Experiment 2 - Stage 2: Dataset Preparation.

Loads extracted features + ground truth, creates labeled sliding windows,
and splits into train/val/test sets.

Labels per frame:
  0 = NORMAL (before first rotation or after stop)
  1 = LEFT
  2 = RIGHT
  3 = BACK
"""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.common.config import load_config, resolve_path
from src.common.constants import N_FEATURES_PER_FRAME, RotationClass
from src.rotation.extract_features import load_ground_truth


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def get_rotation_sequence(row: pd.Series) -> tuple[list[tuple[int, int]], int | None]:
    """Build the 6-maneuver sequence from a ground truth row.

    Sequence rules:
      Position 1: L or R (whichever has lower frame = first)
      Position 2: opposite of 1
      Position 3: BACK (always)
      Position 4: L or R (whichever _2 has lower frame)
      Position 5: opposite of 4
      Position 6: BACK (always)

    Args:
        row: A single ground truth DataFrame row.

    Returns:
        A tuple of (maneuvers, stop_frame) where maneuvers is a list of
        (frame, label) pairs sorted by frame, and stop_frame is the
        maneuver stop frame or None.
    """
    maneuvers = []

    # First set: _1 columns
    l1 = row.get("left_rotation_1_frame")
    r1 = row.get("right_rotation_1_frame")
    b1 = row.get("back_rotation_1_frame")

    if pd.notna(l1):
        maneuvers.append((int(l1), RotationClass.LEFT))
    if pd.notna(r1):
        maneuvers.append((int(r1), RotationClass.RIGHT))
    if pd.notna(b1):
        maneuvers.append((int(b1), RotationClass.BACK))

    # Second set: _2 columns
    l2 = row.get("left_rotation_2_frame")
    r2 = row.get("right_rotation_2_frame")
    b2 = row.get("back_rotation_2_frame")

    if pd.notna(l2):
        maneuvers.append((int(l2), RotationClass.LEFT))
    if pd.notna(r2):
        maneuvers.append((int(r2), RotationClass.RIGHT))
    if pd.notna(b2):
        maneuvers.append((int(b2), RotationClass.BACK))

    # Sort by frame
    maneuvers.sort(key=lambda x: x[0])

    stop = row.get("maneuver_stop_frame")
    stop = int(stop) if pd.notna(stop) else None

    return maneuvers, stop


def create_frame_labels(
    total_frames: int,
    maneuvers: list[tuple[int, int]],
    stop_frame: int | None,
    exit_frame: int | None = None,
) -> np.ndarray:
    """Create per-frame label array.

    Between consecutive maneuver start frames, the label is the maneuver type.
    Before first maneuver and after stop: NORMAL (0).

    Args:
        total_frames: Total number of frames in the video.
        maneuvers: List of (frame, label) pairs sorted by frame.
        stop_frame: Frame index where all maneuvers stop.
        exit_frame: Optional frame index of skydiver exit (unused in labeling).

    Returns:
        Integer array of shape (total_frames,) with per-frame class labels.
    """
    labels = np.zeros(total_frames, dtype=np.int64)  # default NORMAL

    if not maneuvers:
        return labels

    # Each maneuver runs from its start frame until the next maneuver starts
    for i, (frame, label) in enumerate(maneuvers):
        if frame >= total_frames:
            continue
        # End is either next maneuver start or stop frame
        if i + 1 < len(maneuvers):
            end = min(maneuvers[i + 1][0], total_frames)
        elif stop_frame is not None:
            end = min(stop_frame, total_frames)
        else:
            end = total_frames
        labels[frame:end] = label

    return labels


def normalize_keypoints(
    keypoints: np.ndarray,
    bboxes: np.ndarray,
    has_pose: np.ndarray,
) -> np.ndarray:
    """Normalize keypoints relative to bounding box.

    Args:
        keypoints: Array of shape (N, 17, 2) with raw keypoint coordinates.
        bboxes: Array of shape (N, 4) with bounding boxes in xyxy format.
        has_pose: Boolean array of shape (N,) indicating valid pose frames.

    Returns:
        Array of shape (N, 17, 2) with values ~[0, 1] relative to bbox.
    """
    normalized = np.zeros_like(keypoints)
    for i in range(len(keypoints)):
        if not has_pose[i]:
            continue
        x1, y1, x2, y2 = bboxes[i]
        w = max(x2 - x1, 1)
        h = max(y2 - y1, 1)
        normalized[i, :, 0] = (keypoints[i, :, 0] - x1) / w
        normalized[i, :, 1] = (keypoints[i, :, 1] - y1) / h
    return normalized


def compute_velocities(keypoints: np.ndarray, has_pose: np.ndarray) -> np.ndarray:
    """Compute per-frame mean keypoint velocity.

    Args:
        keypoints: Array of shape (N, 17, 2) with keypoint coordinates.
        has_pose: Boolean array of shape (N,) indicating valid pose frames.

    Returns:
        Float32 array of shape (N,) with mean keypoint displacement per frame.
    """
    N = len(keypoints)
    velocities = np.zeros(N, dtype=np.float32)
    for i in range(1, N):
        if has_pose[i] and has_pose[i - 1]:
            diff = keypoints[i] - keypoints[i - 1]
            dists = np.sqrt((diff ** 2).sum(axis=1))
            velocities[i] = dists.mean()
    return velocities


def normalize_angle(angle: float) -> float:
    """Normalize angle to the range [-180, 180].

    Args:
        angle: Angle in degrees.

    Returns:
        Normalized angle in degrees within [-180, 180].
    """
    while angle > 180:
        angle -= 360
    while angle < -180:
        angle += 360
    return angle


def compute_engineered_features(
    keypoints: np.ndarray,
    confidences: np.ndarray,
    bboxes: np.ndarray,
    has_pose: np.ndarray,
) -> np.ndarray:
    """Compute domain-specific features per frame.

    Features computed per frame:
      - shoulder_angle: L/R rotation indicator
      - body_tilt: Back rotation indicator
      - shoulder_angle_velocity: Rate of change of shoulder angle
      - body_tilt_velocity: Rate of change of body tilt
      - head_hip_distance: Normalized vertical head-to-hip distance

    Args:
        keypoints: Array of shape (N, 17, 2) with raw keypoint coordinates.
        confidences: Array of shape (N, 17) with per-keypoint confidence scores.
        bboxes: Array of shape (N, 4) with bounding boxes in xyxy format.
        has_pose: Boolean array of shape (N,) indicating valid pose frames.

    Returns:
        Float32 array of shape (N, 5) with engineered features.
    """
    L_SHOULDER, R_SHOULDER = 5, 6
    L_HIP, R_HIP = 11, 12
    NOSE = 0
    MIN_CONF = 0.3

    N = len(keypoints)
    feats = np.zeros((N, 5), dtype=np.float32)

    prev_shoulder = None
    prev_tilt = None

    for i in range(N):
        if not has_pose[i]:
            prev_shoulder = None
            prev_tilt = None
            continue

        kp = keypoints[i]
        conf = confidences[i]

        # Shoulder angle (0 deg = horizontal)
        shoulder_angle = None
        if conf[L_SHOULDER] >= MIN_CONF and conf[R_SHOULDER] >= MIN_CONF:
            dx = kp[R_SHOULDER][0] - kp[L_SHOULDER][0]
            dy = kp[R_SHOULDER][1] - kp[L_SHOULDER][1]
            shoulder_angle = normalize_angle(np.degrees(np.arctan2(dy, dx)))
            feats[i, 0] = shoulder_angle / 180.0  # normalize to [-1, 1]

        # Body tilt
        body_tilt = None
        required = [L_SHOULDER, R_SHOULDER, L_HIP, R_HIP]
        if all(conf[j] >= MIN_CONF for j in required):
            shoulder_mid = (kp[L_SHOULDER] + kp[R_SHOULDER]) / 2
            hip_mid = (kp[L_HIP] + kp[R_HIP]) / 2
            dx = hip_mid[0] - shoulder_mid[0]
            dy = hip_mid[1] - shoulder_mid[1]
            body_tilt = normalize_angle(np.degrees(np.arctan2(dy, dx)))
            feats[i, 1] = body_tilt / 180.0  # normalize to [-1, 1]

        # Shoulder angle velocity
        if shoulder_angle is not None and prev_shoulder is not None:
            delta = abs(normalize_angle(shoulder_angle - prev_shoulder))
            feats[i, 2] = min(delta / 30.0, 1.0)  # 30 deg/frame = 1.0

        # Body tilt velocity
        if body_tilt is not None and prev_tilt is not None:
            delta = abs(normalize_angle(body_tilt - prev_tilt))
            feats[i, 3] = min(delta / 30.0, 1.0)

        # Head-hip distance (normalized by bbox height)
        if conf[NOSE] >= MIN_CONF and conf[L_HIP] >= MIN_CONF and conf[R_HIP] >= MIN_CONF:
            hip_mid_y = (kp[L_HIP][1] + kp[R_HIP][1]) / 2
            dist = kp[NOSE][1] - hip_mid_y
            bbox_h = max(bboxes[i][3] - bboxes[i][1], 1)
            feats[i, 4] = dist / bbox_h

        prev_shoulder = shoulder_angle
        prev_tilt = body_tilt

    return feats


def build_feature_vector(
    keypoints_norm: np.ndarray,
    confidences: np.ndarray,
    velocities: np.ndarray,
    engineered: np.ndarray,
) -> np.ndarray:
    """Build per-frame feature vector.

    Concatenates: 17 kp x 2 (x,y) + 17 conf + 1 velocity + 5 engineered
    = N_FEATURES_PER_FRAME (57) features per frame.

    Args:
        keypoints_norm: Array of shape (N, 17, 2) with normalized keypoints.
        confidences: Array of shape (N, 17) with keypoint confidence scores.
        velocities: Array of shape (N,) with per-frame mean keypoint velocity.
        engineered: Array of shape (N, 5) with engineered features.

    Returns:
        Float32 array of shape (N, N_FEATURES_PER_FRAME).
    """
    N = len(keypoints_norm)
    kp_flat = keypoints_norm.reshape(N, -1)  # (N, 34)
    vel = velocities.reshape(N, 1)           # (N, 1)
    return np.concatenate([kp_flat, confidences, vel, engineered], axis=1)  # (N, 57)


def create_windows(
    features: np.ndarray,
    labels: np.ndarray,
    has_pose: np.ndarray,
    window_size: int,
    stride: int,
    start_frame: int,
    end_frame: int,
    min_pose_rate_per_window: float = 0.5,
) -> tuple[list[np.ndarray], list[int], list[int]]:
    """Create sliding windows with center-frame labels.

    Args:
        features: Array of shape (N, n_features) with per-frame features.
        labels: Integer array of shape (N,) with per-frame class labels.
        has_pose: Boolean array of shape (N,) indicating valid pose frames.
        window_size: Number of frames per window.
        stride: Step size between consecutive window centers.
        start_frame: First valid center frame index.
        end_frame: Last valid center frame index (exclusive).
        min_pose_rate_per_window: Minimum fraction of frames with valid pose.

    Returns:
        Tuple of (windows, window_labels, window_frames) where windows is a
        list of (window_size, n_features) arrays, window_labels is a list of
        center-frame class labels, and window_frames is a list of center frame
        indices.
    """
    windows = []
    window_labels = []
    window_frames = []  # center frame index (for timing evaluation)
    half = window_size // 2

    for center in range(
        max(start_frame, half),
        min(end_frame, len(features) - half),
        stride,
    ):
        w_start = center - half
        w_end = center + half
        window = features[w_start:w_end]

        # Skip windows with too few pose detections
        pose_rate = has_pose[w_start:w_end].mean()
        if pose_rate < min_pose_rate_per_window:
            continue

        windows.append(window)
        window_labels.append(labels[center])
        window_frames.append(center)

    return windows, window_labels, window_frames


# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

def run_preparation(cfg: dict, pose_name: str) -> None:
    """Run dataset preparation for a given pose model.

    Loads extracted .npz features and ground truth, builds labeled sliding
    windows, splits by video into train/val/test sets, and saves a pickle
    dataset file.

    Args:
        cfg: Loaded experiment config dict (from load_config).
        pose_name: Pose model name, e.g. 'pose_n' or 'pose_x'.
    """
    ds_cfg = cfg["dataset"]
    feat_dir = resolve_path(cfg, "paths", "features_dir") / pose_name
    out_dir = resolve_path(cfg, "paths", "output_dir") / "datasets"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print(" DATASET PREPARATION - Experiment 2")
    print("=" * 70)
    print(f"  Pose model:    {pose_name}")
    print(f"  Features dir:  {feat_dir}")
    print(f"  Window size:   {ds_cfg['window_size']}")
    print(f"  Stride:        {ds_cfg['stride']}")
    print(f"  Min pose rate: {ds_cfg.get('min_pose_rate_per_window', 0.5)}")

    # Resolve source paths and load ground truth
    sources = []
    for i, src in enumerate(cfg["paths"]["sources"]):
        sources.append({
            "name": src["name"],
            "ground_truth": str(resolve_path(cfg, "paths", "sources", i, "ground_truth")),
            "video_dir": str(resolve_path(cfg, "paths", "sources", i, "video_dir")),
        })

    gt = load_ground_truth(sources)
    rotation_cols = [
        "left_rotation_1_frame",
        "right_rotation_1_frame",
        "back_rotation_1_frame",
        "maneuver_stop_frame",
    ]
    gt_valid = gt.dropna(subset=rotation_cols)
    print(f"  GT videos:     {len(gt_valid)}")

    # Process each video
    all_windows: list[np.ndarray] = []
    all_labels: list[int] = []
    all_frames: list[int] = []
    all_video_ids: list[int] = []
    video_names: list[str] = []
    video_gt_data: dict[str, dict] = {}  # for evaluation: video_name -> {maneuvers, stop, exit}

    skipped = 0
    for _, row in gt_valid.iterrows():
        vname = str(row["video_name"]).strip()
        npz_path = feat_dir / f"{vname}.npz"

        if not npz_path.exists():
            skipped += 1
            continue

        data = np.load(npz_path)
        kp = data["keypoints"]
        conf = data["confidences"]
        bboxes = data["bboxes"]
        has_pose = data["has_pose"]
        total = int(data["total_frames"])

        # Get rotation sequence from GT
        maneuvers, stop = get_rotation_sequence(row)
        if not maneuvers or stop is None:
            skipped += 1
            continue

        exit_frame = int(row["skydiver_frame"]) if pd.notna(row.get("skydiver_frame")) else None

        # Create frame labels
        labels = create_frame_labels(total, maneuvers, stop, exit_frame)

        # Normalize + compute features
        kp_norm = normalize_keypoints(kp, bboxes, has_pose)
        velocities = compute_velocities(kp_norm, has_pose)
        engineered = compute_engineered_features(kp, conf, bboxes, has_pose)
        features = build_feature_vector(kp_norm, conf, velocities, engineered)

        # Define extraction range: exit (or first rotation - buffer) to stop + buffer
        first_rot = maneuvers[0][0]
        range_start = max(0, (exit_frame if exit_frame else first_rot) - ds_cfg["buffer_before"])
        range_end = min(total, stop + ds_cfg["buffer_after"])

        # Create windows
        windows, w_labels, w_frames = create_windows(
            features, labels, has_pose,
            ds_cfg["window_size"], ds_cfg["stride"],
            range_start, range_end,
            ds_cfg.get("min_pose_rate_per_window", 0.5),
        )

        if not windows:
            skipped += 1
            continue

        vid_idx = len(video_names)
        video_names.append(vname)
        video_gt_data[vname] = {
            "maneuvers": maneuvers,
            "stop_frame": stop,
            "exit_frame": exit_frame,
            "total_frames": total,
            "labels": labels,
        }

        all_windows.extend(windows)
        all_labels.extend(w_labels)
        all_frames.extend(w_frames)
        all_video_ids.extend([vid_idx] * len(windows))

    print(f"  Processed:     {len(video_names)} videos ({skipped} skipped)")
    print(f"  Total windows: {len(all_windows)}")

    # Convert to arrays
    X = np.array(all_windows, dtype=np.float32)    # (N, window_size, N_FEATURES_PER_FRAME)
    y = np.array(all_labels, dtype=np.int64)        # (N,)
    frames = np.array(all_frames, dtype=np.int64)   # (N,)
    video_ids = np.array(all_video_ids, dtype=np.int64)

    # Class distribution
    for i, cls_name in enumerate(ds_cfg["classes"]):
        count = (y == i).sum()
        print(f"    {cls_name}: {count} ({100 * count / len(y):.1f}%)")

    # Split by video (not by window!) to avoid data leakage
    unique_vids = np.unique(video_ids)
    train_vids, temp_vids = train_test_split(
        unique_vids,
        test_size=0.30,
        random_state=cfg["experiment"]["seed"],
    )
    val_vids, test_vids = train_test_split(
        temp_vids,
        test_size=0.50,
        random_state=cfg["experiment"]["seed"],
    )

    train_mask = np.isin(video_ids, train_vids)
    val_mask = np.isin(video_ids, val_vids)
    test_mask = np.isin(video_ids, test_vids)

    print(f"\n  Split (by video):")
    print(f"    Train: {len(train_vids)} videos, {train_mask.sum()} windows")
    print(f"    Val:   {len(val_vids)} videos, {val_mask.sum()} windows")
    print(f"    Test:  {len(test_vids)} videos, {test_mask.sum()} windows")

    # Save dataset
    dataset = {
        "X_train": X[train_mask], "y_train": y[train_mask],
        "X_val": X[val_mask], "y_val": y[val_mask],
        "X_test": X[test_mask], "y_test": y[test_mask],
        "frames_test": frames[test_mask],
        "video_ids_test": video_ids[test_mask],
        "video_names": video_names,
        "video_gt_data": video_gt_data,
        "train_vids": train_vids, "val_vids": val_vids, "test_vids": test_vids,
        "config": cfg,
        "feature_dim": X.shape[2],
        "n_classes": len(ds_cfg["classes"]),
        "class_names": ds_cfg["classes"],
        "pose_model": pose_name,
    }

    out_path = out_dir / f"dataset_{pose_name}.pkl"
    with open(out_path, "wb") as f:
        pickle.dump(dataset, f)

    print(f"\n  Saved: {out_path}")
    print(f"  Shape: X={X.shape}, features={X.shape[2]}")
    print("=" * 70)
