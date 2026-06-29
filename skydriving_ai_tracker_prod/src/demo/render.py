"""Pass 2 — rendering for the demo pipeline.

Re-reads the video and draws the collected annotations, writing an annotated MP4.
Two layouts are supported and rendered independently for comparison:

  - ``overlay``: everything drawn directly on the frame.
  - ``panel``:   frame on the left, an info panel on the right.

All on-screen text is English (per spec).
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.demo.analyze import class_name, DemoAnalysis

# COCO 17-keypoint skeleton edges.
SKELETON: list[tuple[int, int]] = [
    (5, 7), (7, 9), (6, 8), (8, 10),
    (11, 13), (13, 15), (12, 14), (14, 16),
    (5, 6), (11, 12), (5, 11), (6, 12),
    (0, 1), (0, 2), (1, 3), (2, 4), (0, 5), (0, 6),
]

FONT = cv2.FONT_HERSHEY_SIMPLEX


def _color(cfg_colors: dict, key: str, default=(200, 200, 200)) -> tuple[int, int, int]:
    c = cfg_colors.get(key, default)
    return int(c[0]), int(c[1]), int(c[2])


def _put_text(
    img: np.ndarray,
    text: str,
    org: tuple[int, int],
    scale: float,
    color: tuple[int, int, int],
    thickness: int = 1,
    bg: tuple[int, int, int] | None = (0, 0, 0),
) -> None:
    """Draw text with an optional filled background for readability."""
    x, y = org
    (tw, th), base = cv2.getTextSize(text, FONT, scale, thickness)
    if bg is not None:
        cv2.rectangle(img, (x - 2, y - th - 4), (x + tw + 2, y + base), bg, -1)
    cv2.putText(img, text, (x, y), FONT, scale, color, thickness, cv2.LINE_AA)


def _draw_detections(frame: np.ndarray, analysis: DemoAnalysis, f: int, viz: dict) -> None:
    boxes = analysis.frame_boxes[f]
    classes = analysis.frame_classes[f]
    confs = analysis.frame_confs[f]
    colors = viz["class_colors"]
    thick = int(viz["box_thickness"])
    scale = float(viz["font_scale"])
    for box, cid, conf in zip(boxes, classes, confs):
        name = class_name(int(cid))
        color = _color(colors, name)
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thick)
        _put_text(frame, f"{name} {conf:.2f}", (x1, max(y1 - 6, 14)), scale, (255, 255, 255))


def _draw_pose(frame: np.ndarray, analysis: DemoAnalysis, f: int, viz: dict, min_conf: float) -> None:
    if not analysis.has_pose[f]:
        return
    kp = analysis.keypoints[f]
    conf = analysis.kp_conf[f]
    sk_color = _color(viz, "skeleton_color", (255, 255, 0))
    kp_color = _color(viz, "keypoint_color", (0, 255, 255))
    radius = int(viz["keypoint_radius"])
    for a, b in SKELETON:
        if conf[a] >= min_conf and conf[b] >= min_conf:
            pa = (int(kp[a][0]), int(kp[a][1]))
            pb = (int(kp[b][0]), int(kp[b][1]))
            cv2.line(frame, pa, pb, sk_color, 2, cv2.LINE_AA)
    for i in range(len(kp)):
        if conf[i] >= min_conf:
            cv2.circle(frame, (int(kp[i][0]), int(kp[i][1])), radius, kp_color, -1)


def _active_event_banner(analysis: DemoAnalysis, f: int, banner_frames: int) -> list[str]:
    """Return banner lines for events active at frame f."""
    lines: list[str] = []
    for ev in (analysis.exit, analysis.canopy):
        if ev.pred_frame is None:
            continue
        if ev.pred_frame <= f < ev.pred_frame + banner_frames:
            label = "EXIT" if ev.name == "exit" else "CANOPY"
            if ev.error_frames is not None:
                gt_part = f"GT {ev.gt_frame} | err {ev.error_frames}f / {ev.error_seconds:.2f}s"
            else:
                gt_part = "GT: N/A"
            lines.append(f"{label} DETECTED @ {ev.pred_frame}   ({gt_part})")
    return lines


def _rotation_label(analysis: DemoAnalysis, f: int) -> str:
    from src.common.constants import ROTATION_CLASS_NAMES

    lbl = int(analysis.rotation.per_frame_labels[f]) if f < len(analysis.rotation.per_frame_labels) else 0
    return ROTATION_CLASS_NAMES.get(lbl, "NORMAL")


def _draw_overlay(frame: np.ndarray, analysis: DemoAnalysis, f: int, cfg: dict, banner_frames: int) -> np.ndarray:
    viz = cfg["visualization"]
    min_kp = float(cfg["extraction"]["min_keypoint_conf"])
    _draw_detections(frame, analysis, f, viz)
    _draw_pose(frame, analysis, f, viz, min_kp)

    # Current rotation label (top-left)
    rot = _rotation_label(analysis, f)
    rot_color = _color(viz["rotation_colors"], rot, (200, 200, 200))
    _put_text(frame, f"ROTATION: {rot}", (10, 28), 0.8, rot_color)

    # Event banners (center-top)
    banners = _active_event_banner(analysis, f, banner_frames)
    for i, line in enumerate(banners):
        (tw, th), _ = cv2.getTextSize(line, FONT, 0.7, 2)
        x = max((frame.shape[1] - tw) // 2, 10)
        y = 70 + i * 36
        _put_text(frame, line, (x, y), 0.7, (0, 255, 255), 2)
    return frame


def _draw_rotation_table(
    panel: np.ndarray,
    analysis: DemoAnalysis,
    x: int,
    y: int,
    dy: int,
    viz: dict,
) -> int:
    """Draw the pred-vs-GT maneuver comparison as a vertical table.

    Each maneuver is one row with ``pred`` and ``GT`` in fixed columns, so long
    sequences are no longer truncated by the panel width. Cells are colored by
    rotation type, making per-position mismatches obvious. Returns the new y.
    """
    from src.common.constants import ROTATION_CLASS_NAMES

    def fmt(frm: int, lbl: int) -> str:
        return f"{ROTATION_CLASS_NAMES.get(lbl, '?')[0]}@{frm}"

    pred = [(e.start_frame, e.label) for e in analysis.rotation.events]
    gt = analysis.gt.maneuvers if analysis.gt is not None else None

    col_idx, col_pred, col_gt = x, x + 26, x + 160
    header = "GT" if gt is not None else "GT (N/A)"
    _put_text(panel, "#", (col_idx, y), 0.5, (255, 220, 120), 1, bg=None)
    _put_text(panel, "pred", (col_pred, y), 0.5, (255, 220, 120), 1, bg=None)
    _put_text(panel, header, (col_gt, y), 0.5, (255, 220, 120), 1, bg=None)
    y += dy

    n_rows = max(len(pred), len(gt) if gt is not None else 0)
    if n_rows == 0:
        _put_text(panel, "(none)", (col_pred, y), 0.5, (150, 150, 150), 1, bg=None)
        return y + dy

    for i in range(n_rows):
        _put_text(panel, str(i + 1), (col_idx, y), 0.5, (170, 170, 170), 1, bg=None)
        if i < len(pred):
            frm, lbl = pred[i]
            c = _color(viz["rotation_colors"], ROTATION_CLASS_NAMES.get(lbl, ""), (210, 210, 210))
            _put_text(panel, fmt(frm, lbl), (col_pred, y), 0.5, c, 1, bg=None)
        if gt is not None and i < len(gt):
            frm, lbl = gt[i]
            c = _color(viz["rotation_colors"], ROTATION_CLASS_NAMES.get(lbl, ""), (180, 230, 180))
            _put_text(panel, fmt(frm, lbl), (col_gt, y), 0.5, c, 1, bg=None)
        y += dy
    return y


def _draw_panel(frame: np.ndarray, analysis: DemoAnalysis, f: int, cfg: dict) -> np.ndarray:
    viz = cfg["visualization"]
    min_kp = float(cfg["extraction"]["min_keypoint_conf"])
    _draw_detections(frame, analysis, f, viz)
    _draw_pose(frame, analysis, f, viz, min_kp)

    pw = int(viz["panel_width"])
    h = frame.shape[0]
    panel = np.full((h, pw, 3), 28, dtype=np.uint8)
    x = 14
    y = 30
    dy = 26

    def line(txt: str, color=(230, 230, 230), scale=0.55) -> None:
        nonlocal y
        _put_text(panel, txt, (x, y), scale, color, 1, bg=None)
        y += dy

    t = f / analysis.fps if analysis.fps else 0
    line(f"Frame {f}/{analysis.total_frames}   t={t:5.2f}s", (255, 255, 255), 0.6)
    line(f"Models: {analysis.model_set}", (160, 160, 160))
    y += 6

    line("Detections:", (255, 220, 120), 0.6)
    classes = analysis.frame_classes[f]
    confs = analysis.frame_confs[f]
    if len(classes):
        seen: dict[str, float] = {}
        for cid, conf in zip(classes, confs):
            nm = class_name(int(cid))
            seen[nm] = max(seen.get(nm, 0.0), float(conf))
        for nm, c in seen.items():
            line(f"  {nm}: {c:.2f}", _color(viz["class_colors"], nm))
    else:
        line("  (none)", (150, 150, 150))
    y += 6

    line("Events:", (255, 220, 120), 0.6)
    for ev in (analysis.exit, analysis.canopy):
        label = "Exit" if ev.name == "exit" else "Canopy"
        if ev.pred_frame is None:
            line(f"  {label}: pending", (150, 150, 150))
        elif ev.error_frames is not None:
            line(f"  {label}: {ev.pred_frame} (GT {ev.gt_frame}, "
                 f"err {ev.error_frames}f/{ev.error_seconds:.2f}s)", (180, 230, 180))
        else:
            line(f"  {label}: {ev.pred_frame} (GT N/A)", (200, 200, 200))
    y += 6

    line("Rotation:", (255, 220, 120), 0.6)
    rot = _rotation_label(analysis, f)
    n_events = len(analysis.rotation.events)
    line(f"  current: {rot}", _color(viz["rotation_colors"], rot, (200, 200, 200)))
    line(f"  events detected: {n_events}", (200, 200, 200))
    y += 4
    y = _draw_rotation_table(panel, analysis, x + 6, y, dy, viz)

    return cv2.hconcat([frame, panel])


def render_video(
    analysis: DemoAnalysis,
    video_path: Path,
    out_path: Path,
    layout: str,
    cfg: dict,
) -> Path:
    """Render one annotated MP4 for the given layout.

    Args:
        analysis: Result of :func:`src.demo.analyze.analyze_video`.
        video_path: Source video to re-read frames from.
        out_path: Output MP4 path.
        layout: ``"overlay"`` or ``"panel"``.
        cfg: Loaded demo config.

    Returns:
        The output path written.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    banner_frames = int(float(cfg["visualization"]["banner_seconds"]) * analysis.fps)

    out_w = analysis.width + (int(cfg["visualization"]["panel_width"]) if layout == "panel" else 0)
    out_h = analysis.height
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, analysis.fps, (out_w, out_h))

    cap = cv2.VideoCapture(str(video_path))
    f = 0
    while f < analysis.total_frames:
        ret, frame = cap.read()
        if not ret:
            break
        if layout == "panel":
            out_frame = _draw_panel(frame, analysis, f, cfg)
        else:
            out_frame = _draw_overlay(frame, analysis, f, cfg, banner_frames)
        writer.write(out_frame)
        f += 1

    cap.release()
    writer.release()
    return out_path
