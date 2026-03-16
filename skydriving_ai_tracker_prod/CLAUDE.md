# CLAUDE.md – Skydiving AI Pipeline

## Project Overview

Master's thesis project: "Autonomous AI Camera System for Parachuting Competitions"
by Thomas Gaube (ai24m003), FH Technikum Wien. Deadline: May 1, 2026.

The project builds an AI pipeline for skydiving competition video analysis with two experiments:

- **Experiment 1 (Detection & Events):** YOLOv8 + ByteTrack → detect skydiver exit and canopy deployment
- **Experiment 2 (Rotation Detection):** YOLO-Pose → keypoint features → classify rotation maneuvers (LEFT/RIGHT/BACK)

## Repository Structure

```
skydiving-ai/
├── CLAUDE.md                     # This file
├── README.md
├── requirements.txt
├── .gitignore
├── configs/
│   ├── experiment1.yaml          # Detection + Event Detection config
│   └── experiment2.yaml          # Rotation Detection config
├── src/
│   ├── __init__.py
│   ├── common/
│   │   ├── __init__.py
│   │   ├── config.py             # YAML loader, path resolution (BASE_DIR env var)
│   │   └── constants.py          # Class IDs, class names, shared constants
│   ├── detection/                # Experiment 1
│   │   ├── __init__.py
│   │   ├── train_yolo.py         # YOLOv8 fine-tuning with W&B logging
│   │   ├── event_detection.py    # Track-based exit/canopy event logic
│   │   ├── tracking_validation.py # Full validation pipeline (YOLO+ByteTrack+Events)
│   │   ├── threshold_optimizer.py # Post-hoc confidence threshold sweep
│   │   └── validation_metrics.py  # P/R/F1, MAE, error statistics, visualizations
│   ├── rotation/                 # Experiment 2
│   │   ├── __init__.py
│   │   ├── extract_features.py   # YOLO detect → crop → YOLO-Pose → 57-dim features
│   │   ├── prepare_dataset.py    # Ground truth + features → labeled sliding windows
│   │   ├── models.py             # AlgorithmicDetector, CNN1D, GRU
│   │   ├── train_evaluate.py     # Train + evaluate + post-processing comparison
│   │   ├── postprocess.py        # 5-stage event cleanup (median→gap→minlen→merge→domain)
│   │   └── visualize_predictions.py # Interactive HTML timeline report
│   └── tools/                    # Standalone utilities
│       └── annotate_ground_truth.py  # CV2 annotation tool for event frames
├── scripts/
│   ├── run_experiment1.py        # End-to-end Experiment 1
│   ├── run_experiment2.py        # End-to-end Experiment 2
│   └── generate_figures.py       # Export thesis-quality plots
├── results/                      # Pipeline outputs (gitignored)
├── thesis/
│   ├── figures/                  # Exported plots for thesis
│   ├── 02_Thesis_Draft.md        # Living thesis draft
│   └── 03_Technical_Documentation.md
└── docs/
    ├── rotation_detection_learnings.md
    └── 01_Projektplan.md
```

## Environment

- **OS:** Windows 11, PowerShell
- **Python:** 3.12 (venv, NOT conda)
- **GPU:** NVIDIA GeForce RTX 5070 Laptop (8 GB VRAM)
- **CUDA:** 12.8, Driver 577.05
- **IDE:** VS Code

## Key Dependencies

- ultralytics (YOLOv8 + YOLO11-Pose)
- torch + torchvision (CUDA 12.8)
- opencv-python
- numpy, pandas, scipy, scikit-learn
- matplotlib
- pyyaml
- wandb (optional, for training logging)

## Coding Conventions

- Language: English for code, comments, and docstrings. German for thesis text and documentation.
- Python style: Type hints, docstrings (Google style), f-strings.
- Config: All parameters in YAML. No hardcoded paths or thresholds in code.
- Paths: Use `pathlib.Path`. Base directory via `BASE_DIR` environment variable or YAML `paths.base_dir`.
- Imports: Relative within `src/` package (e.g., `from src.common.config import load_config`).
- Error handling: Fail early with clear messages. No silent fallbacks.
- Reproducibility: Seed everything (seed=42). Log all config to results.

## Dataset

- **453 videos** from 6 competitions across 2 aircraft types (airplane + helicopter)
- **Sources:** Qatar (248 helicopter videos, degraded quality), Ravenna (205 airplane videos)
- **Training:** Prostějov, Klatovy, CHN (airplane) + Szolnok (helicopter)
- **Naming:** Videos prefixed with source to avoid collisions: `katar_1_1`, `ravenna_1_1`
- **Ground Truth:** CSV files with annotated event frames (exit, canopy, 6 rotations, stop)
- **YOLO Training:** 27 annotated videos, 50,508 frames, CVAT export in YOLO 1.1 format

## Experiment 1: Detection & Events

**Pipeline:** Video → YOLOv8 (n or x) → ByteTrack → EventDetector → exit/canopy frames

**Key design decisions:**
- Two-stage threshold: Run YOLO at conf=0.1, then filter per-class before event detection
- Per-class optimal thresholds: skydiver=0.70, canopy varies (0.45–0.70)
- Universal deployment threshold: 0.70/0.70 (cross-domain compromise)
- LOCO evaluation: Fold 1 = Ravenna (intra-type), Fold 2 = Qatar (inter-type)

**Known issues:**
- Helicopter-canopy confusion: helicopter silhouette ≈ deployed canopy → false early detections
- Aircraft misclassification: tail fin/antenna classified as skydiver in ~5–10 videos
- Training data imbalance: ~5 helicopter videos vs. hundreds of airplane videos

**Models:** `runs/final_n/weights/best.pt` (YOLOv8n), `runs/final_x/weights/best.pt` (YOLOv8x)

## Experiment 2: Rotation Detection

**Pipeline:** Video → YOLOv8n detect → crop → YOLO11-Pose (n or x) → 57-dim features → CNN1D/GRU/Algorithmic → postprocess

**Feature vector (57 dims per frame):**
17 normalized keypoint positions (34d) + 17 confidence scores + 1 mean velocity + 5 engineered (shoulder angle, body tilt, shoulder angle velocity, body tilt velocity, head-hip distance)

**Sliding windows:** size=30 frames, stride=5

**2×3 experiment matrix:** 2 pose models (pose_n, pose_x) × 3 classifiers (Algorithmic, CNN1D, GRU)

**Post-processing (5 stages):**
1. Median filter (kernel=5)
2. Gap filling (min_gap=3)
3. Minimum duration (min_duration=3)
4. Same-type merge (merge_distance=5)
5. Domain constraints (max 6 events, positions 3+6 = BACK)

**Best results:** GRU_pose_x → ~88% event classification, 59/68 test videos with exactly 6 events

**Detection fallback:** BBoxFallbackTracker bridges short YOLO detection gaps (max 10 frames) for pose extraction continuity. Configurable via YAML, can be disabled.

**Known issues:**
- Algorithmic detector has threshold bug (velocity values in normalized feature space)
- NORMAL class ~50% of windows → inflates accuracy; use rotation-only F1 as primary metric
- Fragmentation: models predict 8–12 events pre-postprocessing (expected: 6)

## Run Tracking

Every pipeline run is saved under `results/{experiment}/runs/{timestamp}/` — nothing gets overwritten.

**Structure:**
```
results/rotation_detection/
  features/                          # Shared across runs (GPU-expensive)
    pose_n/*.npz
    pose_x/*.npz
  runs/
    run_log.yaml                     # Index of all runs (editable notes per run)
    2026-03-17_14-30-22/
      run_info.yaml                  # Full config snapshot + metadata
      datasets/
      models/
      comparison_report.txt
      comparison_results.json

results/detection_events/
  runs/
    run_log.yaml
    2026-03-17_15-00-00/
      run_info.yaml
      final_n/fold1_ravenna/...
      threshold_optimization/
```

**`run_log.yaml`** — central index, editable `notes` field per run:
```yaml
runs:
  - run_id: "2026-03-17_14-30-22"
    experiment: "rotation_detection"
    stage: "all"
    status: "completed"
    duration_seconds: 1842.5
    notes: ""                        # ← add comments here
    metrics: {}
```

**`run_info.yaml`** — per run, includes full config snapshot and CLI args.

**Implementation:** `src/common/run_tracker.py` patches `cfg["paths"]["output_dir"]` to point to `runs/{run_id}/` after `load_config()`. All library modules write into the run directory without code changes. Feature extraction (.npz) is unaffected (uses separate `features_dir` key).

## Working Patterns

- Thomas works iteratively: runs pipeline, posts output, discusses results, then proceeds
- Prefers concise, direct answers. No over-engineering.
- After each pipeline step, update corresponding thesis sections
- Use numbered .md files for documentation
- All post-processing params are in window units (stride=5 frames/window)

## Current Phase

Refactoring old code into this clean project structure. Goals:
1. Reproducible end-to-end pipeline for both experiments
2. Clean, thesis-quality figures and metrics
3. Parallel thesis writing with real results
4. Ability to re-run pipeline on new competition data

## Commands

```bash
# Activate venv
.venv\Scripts\activate          # Windows PowerShell

# Experiment 2 full pipeline
python scripts/run_experiment2.py --config configs/experiment2.yaml

# Experiment 2 specific stage
python scripts/run_experiment2.py --config configs/experiment2.yaml --stage extract --pose pose_x
python scripts/run_experiment2.py --config configs/experiment2.yaml --stage train --method GRU

# Experiment 1 validation
python scripts/run_experiment1.py --config configs/experiment1.yaml --model final_n --fold 1

# Generate thesis figures
python scripts/generate_figures.py --config configs/experiment2.yaml --output thesis/figures/
```

## Do NOT

- Do not modify ground truth CSV files
- Do not change YOLO training configs after models are trained (document, don't retrain)
- Do not introduce new model architectures (thesis scope is frozen)
- Do not use conda (project uses venv)
- Do not hardcode Windows paths — use config YAML + BASE_DIR
