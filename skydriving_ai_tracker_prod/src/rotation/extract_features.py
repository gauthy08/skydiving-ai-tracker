"""
Experiment 2 — Stage 1: Feature Extraction.

Extracts pose keypoints from all videos using:
  1. Trained YOLOv8 → skydiver bounding box
  2. Crop with padding
  3. YOLO11-Pose → 17 keypoints + confidences

Saves per-video .npz files for downstream training/evaluation.
"""

import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

from src.common.config import load_config, resolve_path


# ============================================================================
# BBOX FALLBACK TRACKER
# ============================================================================

class BBoxFallbackTracker:
    """Simple fallback tracker that bridges short YOLO detection gaps.

    Uses linear motion prediction from recent detections to estimate
    bounding boxes when YOLO misses a frame. Configurable via YAML.
    """

    def __init__(self, cfg: dict | None = None) -> None:
        cfg = cfg or {}
        self.enabled: bool = bool(cfg.get("enabled", False))
        self.max_gap_frames: int = int(cfg.get("max_gap_frames", 0))
        self.use_linear_motion: bool = bool(cfg.get("use_linear_motion", True))
        self.max_center_shift_per_frame: float = float(cfg.get("max_center_shift_per_frame", 80.0))
        self.max_scale_change: float = float(cfg.get("max_scale_change", 0.15))
        self.min_seed_detections: int = int(cfg.get("min_seed_detections", 2))
        self.history: list[np.ndarray] = []
        self.gap_len: int = 0

    def update(self, bbox: np.ndarray) -> None:
        """Register a real detection."""
        bbox = np.asarray(bbox, dtype=np.float32)
        self.history.append(bbox.copy())
        max_history = max(2, self.min_seed_detections + 1)
        if len(self.history) > max_history:
            self.history = self.history[-max_history:]
        self.gap_len = 0

    def predict(self) -> np.ndarray | None:
        """Predict next bbox from motion history. Returns None if unavailable."""
        if not self.enabled or self.max_gap_frames <= 0:
            return None
        if len(self.history) < self.min_seed_detections:
            return None
        if self.gap_len >= self.max_gap_frames:
            return None

        last = self.history[-1].copy()
        pred = last.copy()

        if self.use_linear_motion and len(self.history) >= 2:
            prev = self.history[-2]
            prev_center = np.array([(prev[0] + prev[2]) / 2.0, (prev[1] + prev[3]) / 2.0])
            last_center = np.array([(last[0] + last[2]) / 2.0, (last[1] + last[3]) / 2.0])
            delta = last_center - prev_center
            shift = np.linalg.norm(delta)
            if shift > self.max_center_shift_per_frame:
                delta = delta * (self.max_center_shift_per_frame / max(shift, 1e-6))
            pred[[0, 2]] += delta[0]
            pred[[1, 3]] += delta[1]

        # Validate predicted box dimensions
        width = pred[2] - pred[0]
        height = pred[3] - pred[1]
        if width <= 0 or height <= 0:
            return None

        prev_width = self.history[-1][2] - self.history[-1][0]
        prev_height = self.history[-1][3] - self.history[-1][1]
        if prev_width <= 0 or prev_height <= 0:
            return None
        if abs(width - prev_width) / prev_width > self.max_scale_change:
            return None
        if abs(height - prev_height) / prev_height > self.max_scale_change:
            return None

        self.gap_len += 1
        return pred


# ============================================================================
# GROUND TRUTH LOADING
# ============================================================================

def load_ground_truth(sources: list[dict]) -> pd.DataFrame:
    """Load and merge ground truth CSVs, prefixing video names with source.

    Args:
        sources: List of source dicts with 'name' and 'ground_truth' keys.

    Returns:
        Merged DataFrame with prefixed video_name and source column.
    """
    dfs = []
    for src in sources:
        path = Path(src["ground_truth"])
        name = src["name"]
        if not path.exists():
            print(f"  WARNING: GT not found: {path}")
            continue

        # Auto-detect separator
        with open(path, "r", encoding="utf-8-sig") as f:
            first_line = f.readline()
        sep = ";" if ";" in first_line else ","

        df = pd.read_csv(path, sep=sep, encoding="utf-8-sig")
        df["video_name"] = df["video_name"].astype(str).str.strip()
        df["video_name"] = name + "_" + df["video_name"]
        df["source"] = name
        print(f"    {name}: {len(df)} videos (sep='{sep}')")
        dfs.append(df)

    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()


def find_videos(sources: list[dict], gt_names: set[str]) -> dict[str, Path]:
    """Map prefixed video_name → video file path.

    Args:
        sources: List of source dicts with 'name' and 'video_dir' keys.
        gt_names: Set of expected prefixed video names from ground truth.

    Returns:
        Dict mapping prefixed video name to file path.
    """
    video_map: dict[str, Path] = {}
    extensions = {".mp4", ".avi", ".mov", ".mkv", ".MP4", ".AVI", ".MOV"}

    for src in sources:
        vdir = Path(src["video_dir"])
        name = src["name"]
        if not vdir.exists():
            print(f"  WARNING: Video dir not found: {vdir}")
            continue

        count = 0
        for f in vdir.iterdir():
            if f.suffix in extensions:
                prefixed = f"{name}_{f.stem}"
                if prefixed in gt_names:
                    video_map[prefixed] = f
                    count += 1
        print(f"    {name}: {count} videos matched")

    return video_map


# ============================================================================
# FRAME-LEVEL HELPERS
# ============================================================================

def find_skydiver_box(
    results: list,
    class_id: int = 2,
    min_conf: float = 0.5,
) -> np.ndarray | None:
    """Find best skydiver bounding box from YOLO results."""
    if results[0].boxes is None or len(results[0].boxes) == 0:
        return None
    boxes = results[0].boxes.xyxy.cpu().numpy()
    classes = results[0].boxes.cls.cpu().numpy().astype(int)
    confs = results[0].boxes.conf.cpu().numpy()

    mask = (classes == class_id) & (confs >= min_conf)
    if not mask.any():
        return None

    best = np.where(mask)[0][np.argmax(confs[mask])]
    return boxes[best]


def crop_with_padding(
    frame: np.ndarray,
    bbox: np.ndarray,
    padding: float = 0.3,
) -> tuple[np.ndarray, tuple[int, int]]:
    """Crop frame around bbox with padding, return crop + offset."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = map(int, bbox)
    pad_x = int((x2 - x1) * padding)
    pad_y = int((y2 - y1) * padding)
    cx1 = max(0, x1 - pad_x)
    cy1 = max(0, y1 - pad_y)
    cx2 = min(w, x2 + pad_x)
    cy2 = min(h, y2 + pad_y)
    return frame[cy1:cy2, cx1:cx2], (cx1, cy1)


def extract_keypoints(
    pose_model: YOLO,
    crop: np.ndarray,
    offset: tuple[int, int],
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Run pose model on crop, return keypoints in original frame coords."""
    if crop.size == 0:
        return None, None
    results = pose_model(crop, verbose=False)
    if results[0].keypoints is None or len(results[0].keypoints) == 0:
        return None, None
    kp_data = results[0].keypoints[0]
    if kp_data.xy is None or len(kp_data.xy) == 0:
        return None, None

    keypoints = kp_data.xy[0].cpu().numpy()  # (17, 2)
    confs = kp_data.conf[0].cpu().numpy() if kp_data.conf is not None else np.ones(17)
    keypoints = keypoints + np.array(offset)
    return keypoints, confs


# ============================================================================
# VIDEO PROCESSING
# ============================================================================

def process_video(
    video_path: Path,
    det_model: YOLO,
    pose_model: YOLO,
    cfg: dict,
) -> dict | None:
    """Extract per-frame features from a single video.

    Args:
        video_path: Path to video file.
        det_model: Loaded YOLOv8 detection model.
        pose_model: Loaded YOLO11-Pose model.
        cfg: Full experiment config dict.

    Returns:
        Dict with arrays (keypoints, confidences, bboxes, etc.) or None on failure.
    """
    ext = cfg["extraction"]
    fallback_tracker = BBoxFallbackTracker(ext.get("fallback", {}))

    det_kwargs: dict = {
        "verbose": False,
        "conf": float(ext["min_detection_conf"]),
        "iou": float(ext.get("detection_iou", 0.7)),
        "augment": bool(ext.get("detection_tta", False)),
    }
    imgsz = int(ext.get("detection_imgsz", 0) or 0)
    if imgsz > 0:
        det_kwargs["imgsz"] = imgsz

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    # Pre-allocate arrays
    all_keypoints = np.zeros((total, 17, 2), dtype=np.float32)
    all_confidences = np.zeros((total, 17), dtype=np.float32)
    all_bboxes = np.zeros((total, 4), dtype=np.float32)
    has_detection = np.zeros(total, dtype=bool)
    has_pose = np.zeros(total, dtype=bool)
    box_source = np.zeros(total, dtype=np.uint8)
    fallback_gap_len = np.zeros(total, dtype=np.int16)

    frame_id = 0
    while True:
        ret, frame = cap.read()
        if not ret or frame_id >= total:
            break

        # 1. Detect skydiver
        det_results = det_model(frame, **det_kwargs)
        bbox = find_skydiver_box(
            det_results, ext["skydiver_class_id"], ext["min_detection_conf"]
        )

        if bbox is not None:
            has_detection[frame_id] = True
            fallback_tracker.update(bbox)
            box_source[frame_id] = 1  # real detection
        else:
            bbox = fallback_tracker.predict()
            if bbox is not None:
                box_source[frame_id] = 2  # fallback
                fallback_gap_len[frame_id] = fallback_tracker.gap_len

        if bbox is not None:
            all_bboxes[frame_id] = bbox

            # 2. Crop + Pose
            crop, offset = crop_with_padding(frame, bbox, ext["crop_padding"])
            kp, conf = extract_keypoints(pose_model, crop, offset)

            if kp is not None:
                has_pose[frame_id] = True
                all_keypoints[frame_id] = kp
                all_confidences[frame_id] = conf

        frame_id += 1

    cap.release()

    return {
        "keypoints": all_keypoints[:frame_id],
        "confidences": all_confidences[:frame_id],
        "bboxes": all_bboxes[:frame_id],
        "has_detection": has_detection[:frame_id],
        "has_pose": has_pose[:frame_id],
        "box_source": box_source[:frame_id],
        "fallback_gap_len": fallback_gap_len[:frame_id],
        "fps": fps,
        "total_frames": frame_id,
    }


# ============================================================================
# MAIN
# ============================================================================

def run_extraction(cfg: dict, pose_name: str) -> None:
    """Run feature extraction for a given pose model.

    Args:
        cfg: Loaded experiment config dict.
        pose_name: Pose model name ('pose_n' or 'pose_x').
    """
    pose_cfg = next(p for p in cfg["pose_models"] if p["name"] == pose_name)

    out_dir = resolve_path(cfg, "paths", "features_dir") / pose_name
    out_dir.mkdir(parents=True, exist_ok=True)

    # Resolve source paths
    sources = []
    for i, src in enumerate(cfg["paths"]["sources"]):
        sources.append({
            "name": src["name"],
            "ground_truth": str(resolve_path(cfg, "paths", "sources", i, "ground_truth")),
            "video_dir": str(resolve_path(cfg, "paths", "sources", i, "video_dir")),
        })

    print("=" * 70)
    print(" FEATURE EXTRACTION — Experiment 2")
    print("=" * 70)

    det_model_path = resolve_path(cfg, "detection_model")
    pose_model_path = resolve_path(cfg, "pose_models", cfg["pose_models"].index(pose_cfg), "path")

    print(f"  Detection model: {det_model_path}")
    print(f"  Pose model:      {pose_cfg['name']} ({pose_model_path})")
    print(f"  Output:          {out_dir}")

    fb_cfg = cfg.get("extraction", {}).get("fallback", {})
    if bool(fb_cfg.get("enabled", False)):
        print(f"  Fallback:        enabled (max_gap={fb_cfg.get('max_gap_frames', 0)})")
    else:
        print("  Fallback:        disabled")

    # Load ground truth
    gt = load_ground_truth(sources)
    print(f"  Ground truth:    {len(gt)} videos")

    rotation_cols = [
        "left_rotation_1_frame",
        "right_rotation_1_frame",
        "back_rotation_1_frame",
        "maneuver_stop_frame",
    ]
    gt_valid = gt.dropna(subset=rotation_cols)
    print(f"  With rotations:  {len(gt_valid)} videos")

    video_map = find_videos(sources, set(gt_valid["video_name"]))
    print(f"  Videos found:    {len(video_map)}")

    # Load models
    print("\n  Loading models...")
    det_model = YOLO(str(det_model_path))
    pose_model = YOLO(str(pose_model_path))
    print("  Models loaded.\n")

    # Process videos
    t_start = time.time()
    processed = 0
    skipped = 0

    for i, (vname, vpath) in enumerate(sorted(video_map.items())):
        out_path = out_dir / f"{vname}.npz"
        if out_path.exists():
            skipped += 1
            continue

        t0 = time.time()
        data = process_video(vpath, det_model, pose_model, cfg)

        if data is None:
            print(f"  [{i + 1}/{len(video_map)}] SKIP {vname} (could not open)")
            continue

        np.savez_compressed(
            out_path,
            keypoints=data["keypoints"],
            confidences=data["confidences"],
            bboxes=data["bboxes"],
            has_detection=data["has_detection"],
            has_pose=data["has_pose"],
            box_source=data["box_source"],
            fallback_gap_len=data["fallback_gap_len"],
            fps=data["fps"],
            total_frames=data["total_frames"],
        )

        dt = time.time() - t0
        det_rate = data["has_detection"].sum() / data["total_frames"] * 100
        pose_rate = data["has_pose"].sum() / data["total_frames"] * 100
        fallback_rate = (data["box_source"] == 2).sum() / data["total_frames"] * 100
        processed += 1

        print(
            f"  [{i + 1}/{len(video_map)}] {vname}: "
            f"{data['total_frames']} frames, "
            f"det={det_rate:.0f}%, pose={pose_rate:.0f}%, fb={fallback_rate:.0f}%, "
            f"{dt:.1f}s"
        )

    elapsed = time.time() - t_start
    print(f"\n{'=' * 70}")
    print(f"  Done: {processed} processed, {skipped} skipped")
    print(f"  Time: {elapsed / 60:.1f} min")
    print(f"  Output: {out_dir}")
    print(f"{'=' * 70}")
