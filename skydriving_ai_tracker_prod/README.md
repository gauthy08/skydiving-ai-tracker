# Skydiving AI — Autonomous Camera System for Parachuting Competitions

Master's thesis project by Thomas Gaube (ai24m003), FH Technikum Wien.

Two experiments share the same code base:

- **Experiment 1 — Detection & Events:** YOLOv8 → ByteTrack → EventDetector → exit/canopy frame predictions.
- **Experiment 2 — Rotation Detection:** YOLOv8 detect → crop → YOLO11-Pose → 57-d features → AlgorithmicDetector / CNN1D / GRU → 5-stage post-processing.

For project context, conventions, and design decisions, see [`CLAUDE.md`](CLAUDE.md).

---

## Quickstart

Run all commands from this folder (`skydriving_ai_tracker_prod/`) with the venv activated.

```powershell
.venv\Scripts\activate
python scripts\smoke_test.py        # Verify everything is wired up (30 sec)
python scripts\e2e_smoke.py         # Run 1 video through full pipeline (~5 min)
```

If both pass, the environment is healthy.

---

## Command reference

| Command | What it does | When to use it |
|---|---|---|
| `python scripts\smoke_test.py` | Checks paths, models load, GT CSVs readable, sample videos openable. | After cloning, after moving data, after any path/config change. |
| `python scripts\e2e_smoke.py` | Runs 1 video end-to-end through Exp 1 + Exp 2 + launches dashboard briefly. | After dependency changes, before claiming "pipeline still works". |
| `python scripts\run_experiment1.py --config configs\experiment1.yaml` | Full Exp 1 pipeline: YOLO training (skip if models exist) → validation → threshold optimization. | Top-level orchestration for Experiment 1. |
| `python scripts\run_experiment2.py --config configs\experiment2.yaml` | Full Exp 2 pipeline: feature extraction → dataset prep → train/evaluate → HTML report. | Top-level orchestration for Experiment 2. |
| `python scripts\generate_figures.py --config configs\experiment2.yaml` | Exports publication-ready PNG/PDF figures to `thesis/figures/`. | When updating thesis chapters with current results. |
| `streamlit run scripts\dashboard.py` | Interactive results browser: runs, metrics, notes, HTML reports. | Day-to-day result review. |

### Stage filtering

`run_experiment1.py` and `run_experiment2.py` accept `--stage` to skip ahead. Useful when iterating without re-running expensive steps.

**Experiment 1 stages:** `train | validate | threshold | all`
**Experiment 2 stages:** `extract | prepare | train | visualize | all`

```powershell
# Exp 1 — just validate fold 1 with the small model
python scripts\run_experiment1.py --config configs\experiment1.yaml --stage validate --model final_n --fold fold1_ravenna

# Exp 2 — only extract features for pose_x (the expensive step)
python scripts\run_experiment2.py --config configs\experiment2.yaml --stage extract --pose pose_x

# Exp 2 — train only the GRU classifier
python scripts\run_experiment2.py --config configs\experiment2.yaml --stage train --method GRU
```

---

## Where things live

```
C:\Users\gauth\FH\Master Arbeit\          ← base_dir (set in configs/*.yaml)
│
├── skydriving_ai_tracker_prod\           ← THIS folder (code, in git)
│   ├── configs\         experiment1.yaml, experiment2.yaml
│   ├── src\             pipeline modules (common, detection, rotation)
│   ├── scripts\         entry points (see table above)
│   ├── models\          YOLO weights (gitignored, 255 MB)
│   │   ├── yolo_detection_n.pt, yolo_detection_x.pt
│   │   ├── yolo11n-pose.pt, yolo11x-pose.pt
│   │   └── base\        Ultralytics base weights for retraining
│   ├── thesis\          figures/, tables/ (exported plots)
│   └── docs\            internal technical notes
│
├── data\                                 ← All input data (gitignored, 79 GB)
│   ├── ground_truth\    katar.csv (248 videos), ravenna.csv (205 videos)
│   ├── videos\          china/, ravenna/, katar/ (664 videos total)
│   ├── yolo_training\   Ready-to-train: data.yaml + 50k frames + labels
│   ├── yolo_annotations_raw\  CVAT raw exports (for re-annotation)
│   └── yolo_training_reports\ Past training curves + confusion matrices
│
└── results\                              ← Pipeline outputs (gitignored)
    ├── detection_events\runs\<timestamp>\
    └── rotation_detection\
        ├── features\    Shared across runs (.npz, expensive to recompute)
        └── runs\<timestamp>\
```

**Outputs are timestamped, nothing gets overwritten.** Each run writes a `run_info.yaml` with the full config snapshot. The `run_log.yaml` index has editable `notes:` fields.

---

## Setup (first-time clone)

```powershell
# 1. Create venv with Python 3.12
python -m venv .venv
.venv\Scripts\activate

# 2. Install PyTorch with the right CUDA version (12.8 on this machine)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# 3. Install the rest
pip install -r requirements.txt

# 4. Verify wiring
python scripts\smoke_test.py
```

The `BASE_DIR` env var is **optional** — `paths.base_dir` in the YAML configs takes precedence and is already set to `C:\Users\gauth\FH\Master Arbeit`.

---

## Troubleshooting

| Problem | Likely cause | Fix |
|---|---|---|
| `ModuleNotFoundError: No module named 'src'` | CWD is not the project root | `cd` to `skydriving_ai_tracker_prod\` before running scripts |
| Smoke test fails on model load | Model files moved or deleted | Check `models/*.pt` exist; YOLO base weights download automatically from Ultralytics |
| `cv2` can't open a video | Video path wrong or file missing | Check `data\videos\<source>\` and the `video_dir` in the YAML config |
| GT CSV column mismatch | Wrong separator (Katar uses `,`, Ravenna uses `;`) | Pandas with `sep=None, engine='python'` auto-detects |
| CUDA out of memory during training | YOLOv8x too large for 8 GB | Use `final_n` (n-size) or reduce `imgsz`/`batch` in config |

---

## Pipeline overview

### Experiment 1 — Detection & Events

```
Video → YOLOv8 (n or x) → ByteTrack → EventDetector → exit/canopy frames
                                                     ↓
                                          Compare to ground_truth
                                                     ↓
                                          P/R/F1 + MAE per fold
```

- Two-stage thresholding: YOLO at `conf=0.1`, then per-class filtering.
- LOCO evaluation: fold1 = Ravenna (intra-type), fold2 = Qatar (inter-type).

### Experiment 2 — Rotation Detection

```
Video → YOLOv8n detect → crop → YOLO11-Pose → 57-d features per frame
                                                     ↓
                                          Sliding windows (size=30, stride=5)
                                                     ↓
                                  ┌──────────────┬───────────┬──────┐
                                  Algorithmic   CNN1D       GRU
                                  └──────────────┴───────────┴──────┘
                                                     ↓
                                          5-stage post-processing
                                                     ↓
                                              ≤ 6 rotation events
```

- 2 × 3 matrix: 2 pose models × 3 classifiers.
- Best result: GRU + pose_x ≈ 88% event classification.

---

## License

This work is part of an academic master's thesis. Code is provided as-is.
