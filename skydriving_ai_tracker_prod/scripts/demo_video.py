"""Demo / presentation video pipeline — CLI entry point.

Runs the best detection + event + pose + rotation models on a single video and
renders annotated MP4(s). See docs/demo_pipeline_spec.md.

Usage:
    python scripts/demo_video.py --video <path>
    python scripts/demo_video.py --video <path> --det-threshold 0.6 --layout overlay
    python scripts/demo_video.py --video <path> --models n --max-frames 300
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.common.config import load_config
from src.demo.analyze import analyze_video, DemoAnalysis
from src.demo.render import render_video


def _output_stem(video_path: Path) -> str:
    """Output base name, prefixed with the source folder to avoid collisions.

    Several sources contain identically-named videos (e.g. ``1_1.mp4`` in
    ravenna, katar and china), so the parent folder is prepended unless the
    stem already carries that prefix.
    """
    stem = video_path.stem
    parent = video_path.parent.name
    if parent and stem != parent and not stem.startswith(f"{parent}_"):
        return f"{parent}_{stem}"
    return stem


def _build_report(analysis: DemoAnalysis, video_path: Path, args: argparse.Namespace) -> dict:
    def event_dict(ev) -> dict:
        return {
            "pred_frame": ev.pred_frame,
            "gt_frame": ev.gt_frame,
            "error_frames": ev.error_frames,
            "error_seconds": round(ev.error_seconds, 3) if ev.error_seconds is not None else None,
        }

    return {
        "video": str(video_path),
        "models": analysis.model_set,
        "display_threshold": args.det_threshold,
        "fps": round(analysis.fps, 3),
        "total_frames": analysis.total_frames,
        "ground_truth_available": analysis.gt is not None,
        "events": {
            "exit": event_dict(analysis.exit),
            "canopy": event_dict(analysis.canopy),
        },
        "rotation": {
            "n_events": len(analysis.rotation.events),
            "events": [
                {
                    "label": e.label_name,
                    "start_frame": e.start_frame,
                    "end_frame": e.end_frame,
                }
                for e in analysis.rotation.events
            ],
            "gt_maneuvers": (
                [{"frame": frm, "label": lbl} for frm, lbl in analysis.gt.maneuvers]
                if analysis.gt is not None
                else None
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Demo video pipeline")
    parser.add_argument("--video", required=True, help="Path to input video")
    parser.add_argument("--config", default="configs/demo.yaml", help="Path to demo.yaml")
    parser.add_argument("--output", default=None, help="Output MP4 path (default: results/demo/...)")
    parser.add_argument("--det-threshold", type=float, default=None, help="Display confidence threshold")
    parser.add_argument("--models", default="x", choices=["x", "n"], help="Model set (x=best, n=fast)")
    parser.add_argument("--layout", default="both", choices=["overlay", "panel", "both"])
    parser.add_argument("--ground-truth", default=None, help="Explicit GT CSV path")
    parser.add_argument("--max-frames", type=int, default=None, help="Cap processed frames")
    parser.add_argument("--no-pose", action="store_true", help="Disable pose overlay")
    parser.add_argument("--no-rotation", action="store_true", help="Disable rotation inference")
    args = parser.parse_args()

    video_path = Path(args.video)
    if not video_path.exists():
        parser.error(f"Video not found: {video_path}")

    cfg = load_config(args.config)
    if args.det_threshold is None:
        args.det_threshold = float(cfg.get("display_threshold", 0.7))
    gt_csv = Path(args.ground_truth) if args.ground_truth else None

    print("=" * 70)
    print(" DEMO VIDEO PIPELINE")
    print("=" * 70)
    print(f"  Video:            {video_path}")
    print(f"  Models:           {args.models}")
    print(f"  Display threshold: {args.det_threshold}")
    print(f"  Layout:           {args.layout}")

    t0 = time.time()
    print("\n  [Pass 1] Analyzing video...")
    analysis = analyze_video(
        cfg,
        video_path,
        model_set=args.models,
        display_threshold=args.det_threshold,
        gt_csv=gt_csv,
        max_frames=args.max_frames,
        do_pose=not args.no_pose,
        do_rotation=not args.no_rotation,
    )
    print(f"    Frames analyzed: {analysis.total_frames}")
    print(f"    GT available:    {analysis.gt is not None}")
    print(f"    Exit:   pred={analysis.exit.pred_frame}  gt={analysis.exit.gt_frame}  "
          f"err={analysis.exit.error_frames}")
    print(f"    Canopy: pred={analysis.canopy.pred_frame}  gt={analysis.canopy.gt_frame}  "
          f"err={analysis.canopy.error_frames}")
    print(f"    Rotation events: {len(analysis.rotation.events)}")

    out_dir = (cfg["_base_dir"] / cfg["paths"]["output_dir"])
    out_stem = _output_stem(video_path)
    layouts = ["overlay", "panel"] if args.layout == "both" else [args.layout]

    print("\n  [Pass 2] Rendering...")
    written: list[Path] = []
    for layout in layouts:
        if args.output and len(layouts) == 1:
            out_path = Path(args.output)
        else:
            out_path = out_dir / f"{out_stem}__{layout}.mp4"
        render_video(analysis, video_path, out_path, layout, cfg)
        written.append(out_path)
        print(f"    {layout}: {out_path}")

    report = _build_report(analysis, video_path, args)
    report_path = out_dir / f"{out_stem}__report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(f"    report: {report_path}")

    print(f"\n  Done in {time.time() - t0:.1f}s")
    print("=" * 70)


if __name__ == "__main__":
    main()
