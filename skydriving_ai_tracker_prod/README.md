# Skydiving AI – Autonomous Camera System for Parachuting Competitions

Master's thesis project by Thomas Gaube (ai24m003), FH Technikum Wien.

## Overview

AI pipeline for skydiving competition video analysis:

- **Experiment 1:** Object detection (YOLOv8) + tracking (ByteTrack) + event detection (exit, canopy deployment)
- **Experiment 2:** Pose-based rotation/maneuver classification (CNN1D, GRU) with post-processing

## Setup

```powershell
# Create virtual environment
python -m venv .venv
.venv\Scripts\activate

# Install dependencies (CUDA 12.8)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

# Set base directory for data
$env:BASE_DIR = "C:\Users\gauth\FH\Master Arbeit"
```

## Usage

```powershell
# Run Experiment 2 end-to-end
python scripts/run_experiment2.py --config configs/experiment2.yaml

# Run Experiment 1 validation
python scripts/run_experiment1.py --config configs/experiment1.yaml --model final_n --fold 1
```

## Project Structure

See [CLAUDE.md](CLAUDE.md) for detailed project context and conventions.
