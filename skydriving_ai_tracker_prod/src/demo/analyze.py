"""Pass 1 — analysis for the demo pipeline.

For each frame two detection passes run:

  * The selected model set's ``.track()`` pass (Experiment 1) feeds the displayed
    boxes and the track-based event detector (exit / canopy).
  * A fixed ``yolo_detection_n`` ``predict()`` pass (Experiment 2) supplies the
    skydiver crop for the pose model, so the rotation feature pipeline is
    identical to Experiment 2 regardless of the chosen model set.

Pose keypoints serve both the overlay and the rotation feature extraction, so the
pose model runs only once per frame. After the pass, rotation inference and the
ground-truth comparison are computed. See docs/demo_pipeline_spec.md §7.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from src.common.config import resolve_path
from src.common.constants import DETECTION_CLASS_NAMES
from src.detection.event_detection import EventDetector, FrameDetections
from src.demo.ground_truth import GroundTruth, lookup_ground_truth
from src.demo.rotation_infer import (
    infer_rotation,
    load_rotation_model,
    RotationResult,
)
from src.rotation.extract_features import (
    BBoxFallbackTracker,
    crop_with_padding,
    extract_keypoints,
    find_skydiver_box,
)


@dataclass
class EventInfo:
    """Predicted event with optional ground-truth comparison."""

    name: str
    pred_frame: int | None
    gt_frame: int | None
    error_frames: int | None
    error_seconds: float | None


@dataclass
class DemoAnalysis:
    """All per-frame annotations and summary results for one video."""

    width: int
    height: int
    fps: float
    total_frames: int
    model_set: str
    frame_boxes: list[np.ndarray]
    frame_classes: list[np.ndarray]
    frame_confs: list[np.ndarray]
    keypoints: np.ndarray
    kp_conf: np.ndarray
    has_pose: np.ndarray
    bboxes: np.ndarray
    rotation: RotationResult
    exit: EventInfo
    canopy: EventInfo
    gt: GroundTruth | None = field(default=None)


def _event_info(
    name: str,
    pred_frame: int | None,
    gt_frame: int | None,
    fps: float,
) -> EventInfo:
    """Build an EventInfo, computing absolute error vs. GT when both are present."""
    error_frames = None
    error_seconds = None
    if pred_frame is not None and gt_frame is not None:
        error_frames = abs(pred_frame - gt_frame)
        error_seconds = error_frames / fps if fps > 0 else None
    return EventInfo(name, pred_frame, gt_frame, error_frames, error_seconds)


def analyze_video(
    cfg: dict,
    video_path: Path,
    model_set: str = "x",
    display_threshold: float = 0.7,
    gt_csv: Path | None = None,
    max_frames: int | None = None,
    do_pose: bool = True,
    do_rotation: bool = True,
) -> DemoAnalysis:
    """Run the full analysis pass over a video.

    Args:
        cfg: Loaded demo config.
        video_path: Input video path.
        model_set: ``"x"`` (best) or ``"n"`` (fast) model set.
        display_threshold: Per-class confidence threshold for displayed boxes
            (also gates the event detector input).
        gt_csv: Optional explicit GT CSV; otherwise auto-lookup by video name.
        max_frames: Optional cap on processed frames (for quick tests).
        do_pose: Whether to run pose extraction (needed for pose overlay + rotation).
        do_rotation: Whether to run rotation inference.

    Returns:
        A populated :class:`DemoAnalysis`.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    mcfg = cfg["models"][model_set]
    ext = cfg["extraction"]
    det = cfg["detection"]
    skydiver_id = int(ext["skydiver_class_id"])
    min_det_conf = float(ext["min_detection_conf"])

    det_model = YOLO(str(resolve_path(cfg, "models", model_set, "detection")))
    pose_model = YOLO(str(resolve_path(cfg, "models", model_set, "pose"))) if do_pose else None

    # Fixed crop detector for the rotation pose pipeline (mirrors experiment2.yaml):
    # always yolo_detection_n via predict(), independent of the display model set.
    crop_det_model = None
    crop_det_kwargs: dict = {}
    if do_pose:
        crop_det_model = YOLO(str(resolve_path(cfg, "extraction", "detection_model")))
        crop_det_kwargs = {
            "verbose": False,
            "conf": float(ext["min_detection_conf"]),
            "iou": float(ext.get("detection_iou", 0.7)),
            "augment": bool(ext.get("detection_tta", False)),
        }
        crop_imgsz = int(ext.get("detection_imgsz", 0) or 0)
        if crop_imgsz > 0:
            crop_det_kwargs["imgsz"] = crop_imgsz

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if max_frames is not None:
        total = min(total, max_frames)

    detector = EventDetector(min_track_age=int(cfg["event_detection"]["min_track_age"]))
    fallback = BBoxFallbackTracker(ext.get("fallback", {}))

    frame_boxes: list[np.ndarray] = []
    frame_classes: list[np.ndarray] = []
    frame_confs: list[np.ndarray] = []
    keypoints = np.zeros((total, 17, 2), dtype=np.float32)
    kp_conf = np.zeros((total, 17), dtype=np.float32)
    has_pose = np.zeros(total, dtype=bool)
    bboxes = np.zeros((total, 4), dtype=np.float32)

    frame_id = 0
    while frame_id < total:
        ret, frame = cap.read()
        if not ret:
            break

        results = det_model.track(
            source=frame,
            tracker=f"{det['tracker']}.yaml",
            conf=float(det["conf"]),
            iou=float(det["iou"]),
            imgsz=int(det["imgsz"]),
            persist=True,
            verbose=False,
        )

        # Display detections + event detection (filtered by display threshold)
        boxes = np.zeros((0, 4), dtype=np.float32)
        classes = np.zeros((0,), dtype=int)
        confs = np.zeros((0,), dtype=np.float32)
        r0 = results[0]
        if r0.boxes is not None and len(r0.boxes) > 0:
            all_boxes = r0.boxes.xyxy.cpu().numpy()
            all_cls = r0.boxes.cls.cpu().numpy().astype(int)
            all_conf = r0.boxes.conf.cpu().numpy()
            keep = all_conf >= display_threshold
            boxes, classes, confs = all_boxes[keep], all_cls[keep], all_conf[keep]

            fd = FrameDetections.from_yolo_results(frame_id, r0)
            if fd is not None:
                # Gate the event detector with the display threshold too.
                mask = fd.confidences >= display_threshold
                if mask.any():
                    detector.process_frame(
                        FrameDetections(
                            frame_id=frame_id,
                            boxes=fd.boxes[mask],
                            track_ids=fd.track_ids[mask],
                            confidences=fd.confidences[mask],
                            class_ids=fd.class_ids[mask],
                        )
                    )

        frame_boxes.append(boxes)
        frame_classes.append(classes)
        frame_confs.append(confs)

        # Pose on best skydiver crop (low conf, for continuity), feeds rotation too.
        # The crop comes from the fixed detection_n predict() pass so the rotation
        # features match Experiment 2 exactly, not from the display .track() pass.
        if do_pose and pose_model is not None:
            crop_results = crop_det_model(frame, **crop_det_kwargs)
            bbox = find_skydiver_box(crop_results, skydiver_id, min_det_conf)
            if bbox is not None:
                fallback.update(bbox)
            else:
                bbox = fallback.predict()
            if bbox is not None:
                bboxes[frame_id] = bbox
                crop, offset = crop_with_padding(frame, bbox, float(ext["crop_padding"]))
                kp, conf = extract_keypoints(pose_model, crop, offset)
                if kp is not None:
                    has_pose[frame_id] = True
                    keypoints[frame_id] = kp
                    kp_conf[frame_id] = conf

        frame_id += 1

    cap.release()
    n = frame_id

    # Trim arrays to processed length
    keypoints = keypoints[:n]
    kp_conf = kp_conf[:n]
    has_pose = has_pose[:n]
    bboxes = bboxes[:n]

    # Event predictions first — they bound the rotation inference window below.
    exit_event = detector.get_exit_event()
    canopy_event = detector.get_canopy_event()
    exit_pred = exit_event.frame if exit_event else None
    canopy_pred = canopy_event.frame if canopy_event else None

    # Rotation inference. Maneuvers happen during freefall, so the window search is
    # bounded by the detected exit -> canopy span (production-realistic; no GT
    # leakage). Missing events fall back to the full-video extent.
    rot_start = int(exit_pred) if exit_pred is not None else 0
    rot_end = int(canopy_pred) if canopy_pred is not None else n
    if do_rotation and do_pose:
        rot_model = load_rotation_model(
            cfg, resolve_path(cfg, "models", model_set, "rotation"), device
        )
        rotation = infer_rotation(
            cfg, rot_model, keypoints, kp_conf, bboxes, has_pose, n, device,
            start_frame=rot_start, end_frame=rot_end,
        )
    else:
        rotation = RotationResult(per_frame_labels=np.zeros(n, dtype=np.int64))

    # Ground truth + event comparison
    gt = lookup_ground_truth(cfg, video_path, gt_csv)
    exit_info = _event_info("exit", exit_pred, gt.exit_frame if gt else None, fps)
    canopy_info = _event_info("canopy", canopy_pred, gt.canopy_frame if gt else None, fps)

    return DemoAnalysis(
        width=width,
        height=height,
        fps=fps,
        total_frames=n,
        model_set=model_set,
        frame_boxes=frame_boxes,
        frame_classes=frame_classes,
        frame_confs=frame_confs,
        keypoints=keypoints,
        kp_conf=kp_conf,
        has_pose=has_pose,
        bboxes=bboxes,
        rotation=rotation,
        exit=exit_info,
        canopy=canopy_info,
        gt=gt,
    )


def class_name(class_id: int) -> str:
    """Human-readable detection class name."""
    return DETECTION_CLASS_NAMES.get(class_id, f"class_{class_id}")
