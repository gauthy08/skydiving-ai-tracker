"""End-to-end mini smoke test: 1 video through Exp 1 and Exp 2 pipelines.

Verifies that:
  1. Experiment 1: VideoProcessor (YOLO + ByteTrack + EventDetector) runs on 1 video
  2. Experiment 2: process_video (YOLO detect + YOLO11-Pose) runs on 1 video
  3. Dashboard: Streamlit launches without crashing

Designed for ~5 min runtime. Uses Ravenna source (shorter videos than Katar).

Usage::

    .venv\\Scripts\\python.exe scripts\\e2e_smoke.py
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
import time
from pathlib import Path

PROD_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROD_ROOT))

from src.common.config import load_config  # noqa: E402

errors: list[str] = []


def _hdr(title: str) -> None:
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def _pick_sample_video(video_dir: Path) -> Path:
    mp4s = sorted(video_dir.glob("*.mp4"))
    if not mp4s:
        raise FileNotFoundError(f"No .mp4 files in {video_dir}")
    return mp4s[0]


def test_exp1() -> None:
    _hdr("EXPERIMENT 1: 1 video -> YOLO + ByteTrack + EventDetector")

    from ultralytics import YOLO
    from src.detection.tracking_validation import VideoProcessor, load_ground_truth

    cfg = load_config(str(PROD_ROOT / "configs" / "experiment1.yaml"))
    base = Path(cfg["paths"]["base_dir"])

    video_dir = base / "data" / "videos" / "ravenna"
    sample = _pick_sample_video(video_dir)
    print(f"Sample video : {sample.name}")

    gt_csv = base / "data" / "ground_truth" / "ravenna.csv"
    gt = load_ground_truth(gt_csv)
    print(f"GT entries   : {len(gt)} videos")
    if sample.stem not in gt:
        print(f"  [WARN] {sample.stem} not in GT, will still process video")

    model_path = base / "skydriving_ai_tracker_prod" / "models" / "yolo_detection_n.pt"
    print(f"Model        : {model_path.name}")
    model = YOLO(str(model_path))

    th = cfg["thresholds"]["optimal"]
    proc = VideoProcessor(
        model=model,
        conf_threshold=cfg["detection"]["conf"],
        min_track_age=cfg["event_detection"]["min_track_age"],
        imgsz=cfg["detection"]["imgsz"],
        conf_skydiver=th["skydiver"],
        conf_canopy=th["canopy"],
    )

    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="e2e_exp1_") as td:
        result = proc.process(sample, Path(td), gt)
    elapsed = time.time() - t0

    if result is None:
        print("  [FAIL] VideoProcessor returned None")
        errors.append("Exp1: VideoProcessor returned None")
        return

    print(f"  [OK]  processed in {elapsed:.1f}s")
    keys_of_interest = [
        "predicted_skydiver_frame", "predicted_canopy_frame",
        "gt_skydiver_frame", "gt_canopy_frame",
    ]
    for k in keys_of_interest:
        if k in result:
            print(f"        {k:30s} = {result[k]}")


def test_exp2() -> None:
    _hdr("EXPERIMENT 2: 1 video -> YOLO detect + YOLO11-Pose features")

    from ultralytics import YOLO
    from src.rotation.extract_features import process_video

    cfg = load_config(str(PROD_ROOT / "configs" / "experiment2.yaml"))
    base = Path(cfg["paths"]["base_dir"])

    video_dir = base / "data" / "videos" / "ravenna"
    sample = _pick_sample_video(video_dir)
    print(f"Sample video : {sample.name}")

    det_path = base / "skydriving_ai_tracker_prod" / "models" / "yolo_detection_n.pt"
    pose_path = base / "skydriving_ai_tracker_prod" / "models" / "yolo11n-pose.pt"
    print(f"Det model    : {det_path.name}")
    print(f"Pose model   : {pose_path.name}")
    det_model = YOLO(str(det_path))
    pose_model = YOLO(str(pose_path))

    t0 = time.time()
    result = process_video(sample, det_model, pose_model, cfg)
    elapsed = time.time() - t0

    if result is None:
        print("  [FAIL] process_video returned None")
        errors.append("Exp2: process_video returned None")
        return

    print(f"  [OK]  features extracted in {elapsed:.1f}s")
    if "keypoints" in result:
        print(f"        keypoints shape    = {result['keypoints'].shape}")
    if "has_detection" in result:
        det = result["has_detection"]
        print(f"        detected frames    = {int(det.sum())}/{len(det)} ({100*det.mean():.1f}%)")
    if "has_pose" in result:
        ps = result["has_pose"]
        print(f"        pose frames        = {int(ps.sum())}/{len(ps)} ({100*ps.mean():.1f}%)")


def test_dashboard() -> None:
    _hdr("DASHBOARD: streamlit run dashboard.py (15s smoke check)")

    dashboard = PROD_ROOT / "scripts" / "dashboard.py"
    # Use the venv's streamlit; fall back to python -m streamlit
    streamlit_exe = Path(sys.executable).parent / "streamlit.exe"
    if streamlit_exe.exists():
        cmd = [str(streamlit_exe), "run", str(dashboard),
               "--server.headless=true", "--server.port=8765",
               "--browser.gatherUsageStats=false"]
    else:
        cmd = [sys.executable, "-m", "streamlit", "run", str(dashboard),
               "--server.headless=true", "--server.port=8765",
               "--browser.gatherUsageStats=false"]
    print(f"Launching    : {Path(cmd[0]).name} run {dashboard.name}")

    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, cwd=str(PROD_ROOT),
    )
    try:
        deadline = time.time() + 15.0
        ready = False
        while time.time() < deadline:
            if proc.poll() is not None:
                print("  [FAIL] streamlit exited unexpectedly")
                errors.append("Dashboard: streamlit crashed")
                return
            line = proc.stdout.readline()
            if not line:
                time.sleep(0.2)
                continue
            stripped = line.rstrip()
            if stripped:
                print(f"  | {stripped[:100]}")
            if "Local URL" in stripped or "You can now view" in stripped:
                ready = True
                break
        if ready:
            print("  [OK]  Streamlit started cleanly")
        else:
            print("  [FAIL] Streamlit did not signal ready within 15s")
            errors.append("Dashboard: Streamlit did not signal ready")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def main() -> int:
    test_exp1()
    test_exp2()
    test_dashboard()
    print("\n" + "=" * 72)
    if errors:
        print(f"E2E SMOKE: FAIL ({len(errors)} issue(s))")
        for e in errors:
            print(f"  - {e}")
        return 1
    print("E2E SMOKE: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
