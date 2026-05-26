"""Generate an interactive HTML analysis report for Experiment 1 results.

Opens the generated report in the default browser.

Usage::

    python scripts/run_analysis.py <results_dir> [--worst-n 20]

Examples::

    # Analyze fold1_ravenna results for final_n
    python scripts/run_analysis.py "results/detection_events/runs/2026-03-18_23-24-54/final_n/fold1_ravenna/ravenna"

    # Show only top 10 worst predictions
    python scripts/run_analysis.py "results/detection_events/runs/2026-03-18_23-24-54/final_n/fold1_ravenna/ravenna" --worst-n 10
"""

import argparse
import sys
import webbrowser
from pathlib import Path

# Ensure project root is on sys.path so "src" is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.detection.analysis_report import run_analysis


def main() -> None:
    """CLI entry point for the analysis report generator."""
    parser = argparse.ArgumentParser(
        description="Generate interactive HTML analysis for Experiment 1 fold results",
    )
    parser.add_argument(
        "results_dir",
        type=Path,
        help="Path to fold results directory (contains csv_data/, event_images/)",
    )
    parser.add_argument(
        "--worst-n",
        type=int,
        default=20,
        help="Number of worst predictions shown by default (default: 20)",
    )
    parser.add_argument(
        "--exit-threshold",
        type=float,
        default=0.70,
        help="Confidence threshold for exit/skydiver detection (default: 0.70)",
    )
    parser.add_argument(
        "--canopy-threshold",
        type=float,
        default=0.45,
        help="Confidence threshold for canopy detection (default: 0.45)",
    )
    parser.add_argument(
        "--no-open",
        action="store_true",
        help="Do not open the report in the browser automatically",
    )
    args = parser.parse_args()

    output = run_analysis(
        results_dir=args.results_dir,
        worst_n=args.worst_n,
        exit_threshold=args.exit_threshold,
        canopy_threshold=args.canopy_threshold,
    )

    if not args.no_open:
        webbrowser.open(output.as_uri())


if __name__ == "__main__":
    main()
