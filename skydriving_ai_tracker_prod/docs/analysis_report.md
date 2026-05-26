# Analysis Report — Experiment 1 Event Detection

## Overview

The analysis report is an interactive HTML tool for visually inspecting
Experiment 1 (Detection & Event Detection) validation results. It shows
the worst predictions, per-video timelines, and event images in a single
self-contained HTML file.

## Quick Start

```bash
python scripts/run_analysis.py <results_dir>
```

**Example:**

```bash
python scripts/run_analysis.py "results/detection_events/runs/2026-03-18_23-24-54/final_n/fold1_ravenna/ravenna"
```

The report opens automatically in the browser.

## What It Shows

### Summary Statistics
- **Total Videos**: Number of videos with ground truth
- **Detection Rate**: Percentage of events successfully detected
- **MAE**: Mean Absolute Error in frames
- **Median Error**: Median absolute error in frames
- **Max Error**: Worst single prediction error
- **False Negatives**: Events with ground truth but no detection

### Sortable Results Table
All videos listed with GT frame, predicted frame, signed error, absolute
error, confidence, and status badge. Click a row to jump to the
corresponding video card.

### Per-Video Cards (expandable)
Each card contains:
1. **Timeline SVG**: Visual representation of the video duration with
   green marker (Ground Truth) and red/orange marker (Predicted).
   The error span between them is color-coded by severity.
2. **Event Image**: The annotated frame from validation (bounding boxes,
   track IDs, confidence scores). Click to view full-size.
3. **Detail Table**: GT frame, predicted frame, error, confidence,
   total frames, duration.

### Controls
- **Exit / Canopy Toggle**: Switch between event types (both are
  embedded in the same HTML)
- **Sort**: By error (worst first), by video name, by confidence
- **Show top N**: Limit visible cards to worst N predictions
- **Min error**: Only show videos with absolute error >= threshold
- **Expand / Collapse All**: Bulk toggle cards

## Color Coding

| Absolute Error | Color  | Status |
|----------------|--------|--------|
| <= 15 frames   | Green  | OK     |
| <= 30 frames   | Yellow | OK     |
| <= 60 frames   | Orange | WARN   |
| > 60 frames    | Red    | BAD    |
| Not detected   | Dark Red | MISS (FN) |

## Input Data

The report reads from a fold results directory:

```
results/detection_events/runs/{run_id}/{model}/{fold}/{source}/
  csv_data/
    detailed_results.csv    # GT vs predicted frames and errors
    raw_results.csv         # Metadata: fps, confidence, track IDs
  event_images/
    {video}_{skydiver|canopy}_frame{N}.jpg   # Annotated event frames
```

## Output

The HTML report is saved as `analysis_report.html` inside the fold
results directory.

## CLI Options

```
python scripts/run_analysis.py <results_dir> [--worst-n N] [--no-open]

Arguments:
  results_dir    Path to fold results directory
  --worst-n N    Initial filter: show top N worst predictions (default: 20)
  --no-open      Do not open the browser automatically
```

## Programmatic Usage

```python
from pathlib import Path
from src.detection.analysis_report import run_analysis

html_path = run_analysis(
    results_dir=Path("results/detection_events/runs/.../ravenna"),
    worst_n=30,
)
```
