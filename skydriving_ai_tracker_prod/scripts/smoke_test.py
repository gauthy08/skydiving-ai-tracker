"""Smoke test: verify all paths from configs exist, all models load, sample videos readable.

Run with the project venv:
    .venv\\Scripts\\python.exe scripts\\smoke_test.py

Exits with code 0 (PASS) or 1 (FAIL).
"""
from __future__ import annotations

import sys
from pathlib import Path

PROD_ROOT = Path(__file__).resolve().parent.parent
CONFIGS = [
    PROD_ROOT / "configs" / "experiment1.yaml",
    PROD_ROOT / "configs" / "experiment2.yaml",
]

errors: list[str] = []


def check(label: str, path: Path) -> None:
    if path.exists():
        print(f"  [OK]   {label}: {path}")
    else:
        print(f"  [FAIL] {label}: {path} -- NOT FOUND")
        errors.append(f"{label}: {path}")


# ---------------------------------------------------------------- 1. paths
print("=" * 72)
print("1. PATHS REFERENCED IN CONFIGS")
print("=" * 72)

import yaml  # noqa: E402

with open(CONFIGS[0]) as f:
    base = Path(yaml.safe_load(f)["paths"]["base_dir"])

for cfg_path in CONFIGS:
    print(f"\n--- {cfg_path.name} ---")
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    check("base_dir", Path(cfg["paths"]["base_dir"]))

    for src in cfg["paths"]["sources"]:
        check(f"source[{src['name']}].ground_truth", base / src["ground_truth"])
        check(f"source[{src['name']}].video_dir", base / src["video_dir"])

    if "dataset_dir" in cfg["paths"]:
        check("dataset_dir", base / cfg["paths"]["dataset_dir"])

    if "models" in cfg:
        for m in cfg["models"]:
            check(f"model[{m['name']}].weights", base / m["weights"])
            if "base" in m:
                check(f"model[{m['name']}].base", base / m["base"])
    if "detection_model" in cfg:
        check("detection_model", base / cfg["detection_model"])
    if "pose_models" in cfg:
        for pm in cfg["pose_models"]:
            check(f"pose_model[{pm['name']}]", base / pm["path"])


# ---------------------------------------------------------------- 2. models
print("\n" + "=" * 72)
print("2. MODEL LOADING (Ultralytics YOLO)")
print("=" * 72)
try:
    from ultralytics import YOLO  # noqa: E402

    # Collect model paths from configs (deduplicated)
    model_files: list[Path] = []
    seen: set[Path] = set()
    for cfg_path in CONFIGS:
        with open(cfg_path) as f:
            cfg = yaml.safe_load(f)
        for m in cfg.get("models", []):
            p = base / m["weights"]
            if p not in seen:
                model_files.append(p)
                seen.add(p)
        if "detection_model" in cfg:
            p = base / cfg["detection_model"]
            if p not in seen:
                model_files.append(p)
                seen.add(p)
        for pm in cfg.get("pose_models", []):
            p = base / pm["path"]
            if p not in seen:
                model_files.append(p)
                seen.add(p)

    for mp in model_files:
        if not mp.exists():
            print(f"  [SKIP] {mp.name}: file missing")
            continue
        try:
            m = YOLO(str(mp))
            print(f"  [OK]   {mp.name}: task={m.task}, classes={len(m.names)}")
        except Exception as e:  # noqa: BLE001
            print(f"  [FAIL] {mp.name}: {type(e).__name__}: {e}")
            errors.append(f"YOLO load: {mp.name}")
except ImportError as e:
    print(f"  [SKIP] ultralytics not installed: {e}")
    errors.append("ultralytics missing")


# ---------------------------------------------------------------- 3. videos
print("\n" + "=" * 72)
print("3. VIDEO READABILITY (1 sample per source)")
print("=" * 72)
try:
    import cv2  # noqa: E402

    for src_name in ["china", "ravenna", "katar"]:
        vdir = base / "data" / "videos" / src_name
        mp4s = sorted(vdir.glob("*.mp4")) if vdir.exists() else []
        if not mp4s:
            print(f"  [FAIL] {src_name}: no .mp4 files in {vdir}")
            errors.append(f"no videos in {src_name}")
            continue
        sample = mp4s[0]
        cap = cv2.VideoCapture(str(sample))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        ok_read, _ = cap.read()
        cap.release()
        if ok_read and n > 0:
            print(f"  [OK]   {src_name}/{sample.name}: {n} frames, {w}x{h}")
        else:
            print(f"  [FAIL] {src_name}/{sample.name}: cannot read")
            errors.append(f"video read: {sample.name}")
except ImportError as e:
    print(f"  [SKIP] cv2 not installed: {e}")
    errors.append("opencv missing")


# ---------------------------------------------------------------- 4. data.yaml
print("\n" + "=" * 72)
print("4. YOLO data.yaml VALIDITY")
print("=" * 72)
data_yaml = base / "data" / "yolo_training" / "data.yaml"
if not data_yaml.exists():
    print(f"  [FAIL] {data_yaml} missing")
    errors.append("data.yaml missing")
else:
    with open(data_yaml) as f:
        dy = yaml.safe_load(f)
    print(f"  path  = {dy.get('path')}")
    print(f"  train = {dy.get('train')}")
    print(f"  val   = {dy.get('val')}")
    print(f"  names = {dy.get('names')}")
    ds_root = Path(dy["path"])
    for key in ("train", "val"):
        sub = ds_root / dy[key]
        n = sum(1 for _ in sub.glob("*.jpg")) + sum(1 for _ in sub.glob("*.png")) if sub.exists() else 0
        status = "OK" if n > 0 else "FAIL"
        print(f"  [{status}] {key}: {n} images in {sub}")
        if n == 0:
            errors.append(f"data.yaml {key} empty")


# ---------------------------------------------------------------- 5. GT CSVs
print("\n" + "=" * 72)
print("5. GROUND TRUTH CSV STRUCTURE")
print("=" * 72)
expected = {"video_name", "skydiver_frame", "parachute_frame",
            "left_rotation_1_frame", "left_rotation_2_frame",
            "back_rotation_1_frame", "back_rotation_2_frame",
            "right_rotation_1_frame", "right_rotation_2_frame",
            "maneuver_stop_frame", "annotated_at"}
for name in ["katar.csv", "ravenna.csv"]:
    p = base / "data" / "ground_truth" / name
    if not p.exists():
        print(f"  [FAIL] {name}: missing")
        errors.append(f"GT missing: {name}")
        continue
    with open(p, encoding="utf-8-sig") as f:  # -sig strips optional BOM
        header = f.readline().strip()
        rows = sum(1 for _ in f)
    sep = ";" if ";" in header else ","
    cols = set(header.split(sep))
    diff = expected.symmetric_difference(cols)
    if diff:
        print(f"  [FAIL] {name} (sep='{sep}', {rows} rows): column diff = {diff}")
        errors.append(f"GT cols mismatch: {name}")
    else:
        print(f"  [OK]   {name} (sep='{sep}', {rows} rows, cols match)")


# ---------------------------------------------------------------- summary
print("\n" + "=" * 72)
if errors:
    print(f"RESULT: FAIL -- {len(errors)} issue(s)")
    for e in errors:
        print(f"  - {e}")
    sys.exit(1)
else:
    print("RESULT: PASS -- all paths, models, videos, and GT data verified.")
    sys.exit(0)
