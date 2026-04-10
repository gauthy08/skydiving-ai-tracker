"""Streamlit Dashboard — Skydiving AI Experiment Tracker.

A standalone dashboard for browsing experiment runs, viewing key metrics,
editing run notes, linking to HTML reports, and generating thesis results.

Does NOT import from src/ — reads YAML/CSV files directly to stay decoupled.

Usage::

    streamlit run scripts/dashboard.py

"""

from __future__ import annotations

import csv
import json
import os
import shutil
import statistics
import subprocess
import sys
import webbrowser
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import yaml

# ---------------------------------------------------------------------------
# Path resolution
# ---------------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent

# Resolve BASE_DIR with the following precedence:
#   1. SKYDIVING_BASE_DIR environment variable (preferred — works across
#      worktrees and keeps results outside the repo)
#   2. paths.base_dir from configs/experiment1.yaml (fallback, repo-local)
#   3. PROJECT_DIR (last-resort fallback)
_env_base_dir = os.environ.get("SKYDIVING_BASE_DIR")
if _env_base_dir:
    BASE_DIR = Path(_env_base_dir)
else:
    _exp1_cfg_path = PROJECT_DIR / "configs" / "experiment1.yaml"
    if _exp1_cfg_path.exists():
        with open(_exp1_cfg_path, encoding="utf-8") as f:
            _exp1_cfg = yaml.safe_load(f)
        BASE_DIR = Path(_exp1_cfg.get("paths", {}).get("base_dir", str(PROJECT_DIR)))
    else:
        BASE_DIR = PROJECT_DIR

RESULTS_DIRS: dict[str, Path] = {
    "Detection & Events": BASE_DIR / "results" / "detection_events" / "runs",
    "Rotation Detection": BASE_DIR / "results" / "rotation_detection" / "runs",
}

THESIS_FIGURES_DIR = PROJECT_DIR / "thesis" / "figures"
THESIS_TABLES_DIR = PROJECT_DIR / "thesis" / "tables"

# Training run paths (hardcoded — these are the actual training outputs)
TRAINING_RUNS: dict[str, Path] = {
    "final_n": BASE_DIR / "results" / "detection_events" / "runs" / "2026-03-17_01-06-20" / "runs" / "final_n",
    "final_x": BASE_DIR / "results" / "detection_events" / "runs" / "2026-03-17_21-48-33" / "runs" / "final_x",
}

THRESHOLD_OPT_DIR = BASE_DIR / "results" / "detection_events" / "runs" / "2026-03-19_10-38-43" / "threshold_optimization"

# Final validation run (both models, both folds, optimized thresholds)
VALIDATION_RUN_DIR = BASE_DIR / "results" / "detection_events" / "runs" / "2026-03-19_22-41-40"


# ---------------------------------------------------------------------------
# Helper functions (shared)
# ---------------------------------------------------------------------------


def format_duration(seconds: float | None) -> str:
    """Format seconds into human-readable duration."""
    if seconds is None or seconds <= 0:
        return "—"
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    if hours > 0:
        return f"{hours}h {minutes}m"
    if minutes > 0:
        return f"{minutes}m {int(seconds % 60)}s"
    return f"{seconds:.1f}s"


def status_badge(status: str) -> str:
    """Return emoji badge for run status."""
    return {"completed": "✅", "failed": "❌", "running": "🔄"}.get(status, "❓")


def load_run_log(runs_dir: Path) -> list[dict]:
    """Read run_log.yaml from a runs directory."""
    log_path = runs_dir / "run_log.yaml"
    if not log_path.exists():
        return []
    with open(log_path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data.get("runs", [])


def load_run_info(runs_dir: Path, run_id: str) -> dict:
    """Read run_info.yaml for a specific run."""
    info_path = runs_dir / run_id / "run_info.yaml"
    if not info_path.exists():
        return {}
    with open(info_path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def find_html_reports(run_dir: Path) -> list[Path]:
    """Find all HTML reports in a run directory."""
    if not run_dir.exists():
        return []
    return sorted(run_dir.glob("**/*.html"))


def find_key_metrics(run_dir: Path, experiment: str) -> dict:
    """Try to extract key metrics from CSV files in the run directory."""
    metrics: dict = {}
    if experiment == "Detection & Events":
        csvs = list(run_dir.glob("**/csv_data/detailed_results.csv"))
        for csv_path in csvs:
            try:
                df = pd.read_csv(csv_path)
                parts = csv_path.relative_to(run_dir).parts
                label = "/".join(parts[:2]) if len(parts) >= 2 else parts[0]
                for event, col_prefix in [("exit", "skydiver"), ("canopy", "canopy")]:
                    abs_err_col = f"{col_prefix}_abs_error"
                    if abs_err_col in df.columns:
                        errors = df[abs_err_col].dropna()
                        if len(errors) > 0:
                            metrics[f"{label}/{event}_MAE"] = f"{errors.mean():.1f}f"
                            metrics[f"{label}/{event}_detected"] = f"{len(errors)}/{len(df)}"
            except Exception:
                continue
    return metrics


def extract_thresholds(run_info: dict) -> str:
    """Extract threshold info from config snapshot."""
    cfg = run_info.get("config_snapshot", {})
    thresholds = cfg.get("thresholds", {}).get("optimal", {})
    if thresholds:
        sky = thresholds.get("skydiver", "?")
        can = thresholds.get("canopy", "?")
        return f"sky={sky}, can={can}"
    return "—"


def extract_model(run_entry: dict) -> str:
    """Extract model info from run parameters."""
    params = run_entry.get("parameters", {})
    model = params.get("model")
    pose = params.get("pose")
    method = params.get("method")
    parts = []
    if model:
        parts.append(str(model))
    if pose:
        parts.append(str(pose))
    if method:
        parts.append(str(method))
    return ", ".join(parts) if parts else "all"


def save_notes(runs_dir: Path, run_id: str, notes: str) -> None:
    """Write notes back to run_log.yaml and run_info.yaml."""
    log_path = runs_dir / "run_log.yaml"
    if log_path.exists():
        with open(log_path, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        for entry in data.get("runs", []):
            if entry.get("run_id") == run_id:
                entry["notes"] = notes
                break
        with open(log_path, "w", encoding="utf-8") as f:
            yaml.dump(data, f, default_flow_style=False, allow_unicode=True,
                      sort_keys=False, width=120)
    info_path = runs_dir / run_id / "run_info.yaml"
    if info_path.exists():
        with open(info_path, encoding="utf-8") as f:
            info = yaml.safe_load(f) or {}
        info["notes"] = notes
        with open(info_path, "w", encoding="utf-8") as f:
            yaml.dump(info, f, default_flow_style=False, allow_unicode=True,
                      sort_keys=False, width=120)


# ---------------------------------------------------------------------------
# Data loading (cached)
# ---------------------------------------------------------------------------


@st.cache_data(ttl=30)
def load_all_runs() -> pd.DataFrame:
    """Load all runs from both experiments into a DataFrame."""
    rows: list[dict] = []
    for experiment_name, runs_dir in RESULTS_DIRS.items():
        if not runs_dir.exists():
            continue
        entries = load_run_log(runs_dir)
        for entry in entries:
            run_id = entry.get("run_id", "")
            run_dir = runs_dir / run_id
            run_info = load_run_info(runs_dir, run_id)
            rows.append({
                "experiment": experiment_name,
                "run_id": run_id,
                "date": entry.get("timestamp", "")[:16].replace("T", " "),
                "stage": entry.get("stage", "?"),
                "model": extract_model(entry),
                "thresholds": extract_thresholds(run_info),
                "status": entry.get("status", "?"),
                "status_icon": status_badge(entry.get("status", "?")),
                "duration": format_duration(entry.get("duration_seconds")),
                "duration_seconds": entry.get("duration_seconds", 0),
                "notes": entry.get("notes", ""),
                "run_dir": str(run_dir),
                "runs_dir": str(runs_dir),
                "n_reports": len(find_html_reports(run_dir)),
            })
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df = df.sort_values("run_id", ascending=False).reset_index(drop=True)
    return df


@st.cache_data(ttl=60)
def load_training_results(model_name: str) -> pd.DataFrame | None:
    """Load training results.csv for a model."""
    run_dir = TRAINING_RUNS.get(model_name)
    if run_dir is None or not (run_dir / "results.csv").exists():
        return None
    df = pd.read_csv(run_dir / "results.csv", skipinitialspace=True)
    return df


# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Skydiving AI — Dashboard",
    page_icon="🪂",
    layout="wide",
)

# Navigation
page = st.sidebar.radio(
    "Navigation",
    ["📊 Run Overview", "📝 Thesis Results", "📝 Thesis Results — Exp 2"],
    index=0,
)


# ═══════════════════════════════════════════════════════════════════════════
# PAGE 1: Run Overview
# ═══════════════════════════════════════════════════════════════════════════

def page_run_overview() -> None:
    """Render the run overview page."""
    st.title("🪂 Skydiving AI — Run Overview")

    st.sidebar.header("Filters")
    df_all = load_all_runs()

    if df_all.empty:
        st.warning("No runs found. Run an experiment first.")
        return

    experiments = st.sidebar.multiselect(
        "Experiment",
        options=df_all["experiment"].unique().tolist(),
        default=df_all["experiment"].unique().tolist(),
    )
    statuses = st.sidebar.multiselect(
        "Status",
        options=df_all["status"].unique().tolist(),
        default=df_all["status"].unique().tolist(),
    )
    stages = st.sidebar.multiselect(
        "Stage",
        options=df_all["stage"].unique().tolist(),
        default=df_all["stage"].unique().tolist(),
    )

    if st.sidebar.button("🔄 Refresh"):
        st.cache_data.clear()
        st.rerun()

    df = df_all[
        (df_all["experiment"].isin(experiments))
        & (df_all["status"].isin(statuses))
        & (df_all["stage"].isin(stages))
    ].reset_index(drop=True)

    # Summary metrics
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Total Runs", len(df))
    col2.metric("✅ Completed", len(df[df["status"] == "completed"]))
    col3.metric("❌ Failed", len(df[df["status"] == "failed"]))
    col4.metric("🔄 Running", len(df[df["status"] == "running"]))
    total_hours = df["duration_seconds"].sum() / 3600
    col5.metric("Total Time", f"{total_hours:.1f}h")

    st.divider()

    # Runs table
    st.subheader("Runs")
    display_cols = ["status_icon", "date", "experiment", "stage", "model",
                    "thresholds", "duration", "n_reports", "notes"]
    display_names = {
        "status_icon": "⚡", "date": "Date", "experiment": "Experiment",
        "stage": "Stage", "model": "Model", "thresholds": "Thresholds",
        "duration": "Duration", "n_reports": "Reports", "notes": "Notes",
    }
    st.dataframe(
        df[display_cols].rename(columns=display_names),
        use_container_width=True, hide_index=True,
        height=min(400, 40 + 35 * len(df)),
    )

    # Detail panel
    st.divider()
    st.subheader("Run Details")

    run_options = [
        f"{r['status_icon']} {r['run_id']} — {r['stage']} ({r['model']})"
        for _, r in df.iterrows()
    ]
    if not run_options:
        st.info("No runs match the current filters.")
        return

    selected_idx = st.selectbox(
        "Select a run:", range(len(run_options)),
        format_func=lambda i: run_options[i],
    )
    selected_run = df.iloc[selected_idx]
    run_dir = Path(selected_run["run_dir"])
    runs_dir = Path(selected_run["runs_dir"])
    run_id = selected_run["run_id"]

    info_col1, info_col2 = st.columns(2)
    with info_col1:
        st.markdown(f"**Run ID:** `{run_id}`")
        st.markdown(f"**Experiment:** {selected_run['experiment']}")
        st.markdown(f"**Stage:** {selected_run['stage']}")
        st.markdown(f"**Model:** {selected_run['model']}")
        st.markdown(f"**Status:** {selected_run['status_icon']} {selected_run['status']}")
        st.markdown(f"**Duration:** {selected_run['duration']}")
        st.markdown(f"**Thresholds:** {selected_run['thresholds']}")

    with info_col2:
        st.markdown("**Results path:**")
        st.code(str(run_dir), language=None)
        if st.button("📂 Open folder in Explorer"):
            if sys.platform == "win32":
                os.startfile(str(run_dir))
            else:
                subprocess.Popen(["xdg-open", str(run_dir)])

    # Notes editing
    st.markdown("**Notes:**")
    current_notes = selected_run["notes"] or ""
    new_notes = st.text_area(
        "Edit notes for this run", value=current_notes,
        key=f"notes_{run_id}", label_visibility="collapsed",
    )
    if new_notes != current_notes:
        if st.button("💾 Save notes"):
            save_notes(runs_dir, run_id, new_notes)
            st.cache_data.clear()
            st.success(f"Notes saved for {run_id}")
            st.rerun()

    # HTML Reports
    reports = find_html_reports(run_dir)
    if reports:
        st.markdown("**HTML Reports:**")
        for report_path in reports:
            rel_path = report_path.relative_to(run_dir)
            col_a, col_b = st.columns([3, 1])
            col_a.markdown(f"`{rel_path}`")
            if col_b.button("🌐 Open", key=f"open_{report_path}"):
                webbrowser.open(report_path.as_uri())
    else:
        st.info("No HTML reports found for this run.")

    # Key Metrics
    key_metrics = find_key_metrics(run_dir, selected_run["experiment"])
    if key_metrics:
        st.markdown("**Key Metrics:**")
        metrics_df = pd.DataFrame(
            [{"Metric": k, "Value": v} for k, v in key_metrics.items()]
        )
        st.dataframe(metrics_df, use_container_width=True, hide_index=True)

    # Config snapshot
    run_info = load_run_info(runs_dir, run_id)
    if run_info:
        with st.expander("📋 Full config snapshot"):
            config_snap = run_info.get("config_snapshot", {})
            st.code(yaml.dump(config_snap, default_flow_style=False, sort_keys=False), language="yaml")
        with st.expander("🖥️ CLI arguments"):
            cli_args = run_info.get("cli_args", {})
            st.code(yaml.dump(cli_args, default_flow_style=False, sort_keys=False), language="yaml")


# ═══════════════════════════════════════════════════════════════════════════
# PAGE 2: Thesis Results
# ═══════════════════════════════════════════════════════════════════════════

# Per-class AP data (from model.val() on validation set, 7,427 frames)
# Source: YOLO val on best.pt for each model
PERCLASS_AP: dict[str, dict[str, dict[str, float]]] = {
    "final_n": {
        "aircraft_helicopter": {"AP50": 0.9950, "AP50-95": 0.6876},
        "aircraft_plane":      {"AP50": 0.9901, "AP50-95": 0.7980},
        "skydiver":            {"AP50": 0.8058, "AP50-95": 0.4044},
        "parachute_opening":   {"AP50": 0.9465, "AP50-95": 0.5069},
    },
    "final_x": {
        "aircraft_helicopter": {"AP50": 0.9950, "AP50-95": 0.6888},
        "aircraft_plane":      {"AP50": 0.9831, "AP50-95": 0.8247},
        "skydiver":            {"AP50": 0.8818, "AP50-95": 0.4418},
        "parachute_opening":   {"AP50": 0.9599, "AP50-95": 0.4755},
    },
}

OVERALL_MAP: dict[str, dict[str, float]] = {
    "final_n": {"mAP50": 0.9343, "mAP50-95": 0.5992, "Precision": 0.914, "Recall": 0.920},
    "final_x": {"mAP50": 0.9549, "mAP50-95": 0.6077, "Precision": 0.937, "Recall": 0.943},
}

CLASS_DISPLAY_NAMES: dict[str, str] = {
    "aircraft_helicopter": "Helicopter",
    "aircraft_plane": "Airplane",
    "skydiver": "Skydiver",
    "parachute_opening": "Parachute/Canopy",
}


def export_dataframe(df: pd.DataFrame, name: str) -> None:
    """Export a DataFrame as CSV to thesis/tables/ and show download button."""
    THESIS_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = THESIS_TABLES_DIR / f"{name}.csv"
    df.to_csv(csv_path, index=False)
    st.caption(f"Saved to `{csv_path.relative_to(PROJECT_DIR)}`")


def export_figure(fig: plt.Figure, name: str) -> None:
    """Export a matplotlib figure as PNG+SVG to thesis/figures/."""
    THESIS_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    png_path = THESIS_FIGURES_DIR / f"{name}.png"
    svg_path = THESIS_FIGURES_DIR / f"{name}.svg"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(svg_path, bbox_inches="tight")
    st.caption(f"Saved to `{png_path.relative_to(PROJECT_DIR)}` + `.svg`")


def copy_existing_figure(src: Path, name: str) -> None:
    """Copy an existing image to thesis/figures/."""
    if not src.exists():
        return
    THESIS_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    dst = THESIS_FIGURES_DIR / f"{name}{src.suffix}"
    shutil.copy2(src, dst)
    st.caption(f"Copied to `{dst.relative_to(PROJECT_DIR)}`")


def page_thesis_results() -> None:
    """Render the thesis results page."""
    st.title("📝 Thesis Results — Experiment 1")

    section = st.sidebar.radio(
        "Section",
        ["4.1 Object Detection (mAP)", "4.2 Threshold Sensitivity",
         "4.3 Event Detection", "4.4 Computational Cost",
         "4.5 Tracking Stability", "4.6 Training Plots",
         "4.7 Confusion Matrices"],
        index=0,
    )

    if st.sidebar.button("🔄 Refresh"):
        st.cache_data.clear()
        st.rerun()

    if section == "4.1 Object Detection (mAP)":
        render_map_results()
    elif section == "4.2 Threshold Sensitivity":
        render_threshold_analysis()
    elif section == "4.3 Event Detection":
        render_event_detection()
    elif section == "4.4 Computational Cost":
        render_computational_cost()
    elif section == "4.5 Tracking Stability":
        render_tracking_stability()
    elif section == "4.6 Training Plots":
        render_training_plots()
    elif section == "4.7 Confusion Matrices":
        render_confusion_matrices()


def render_map_results() -> None:
    """Render mAP results tables and charts."""
    st.header("4.1 Object Detection Performance")

    st.markdown("""
    **Source:** YOLO validation on `best.pt` weights, evaluated on 4 videos (7,427 frames).
    Training runs: `2026-03-17_01-06-20` (final_n), `2026-03-17_21-48-33` (final_x).
    """)

    # --- Table 1: Overall mAP comparison ---
    st.subheader("Table: Overall Detection Performance")

    overall_rows = []
    for model, metrics in OVERALL_MAP.items():
        display_name = "YOLOv8n" if model == "final_n" else "YOLOv8x"
        overall_rows.append({
            "Model": display_name,
            "Precision": f"{metrics['Precision']:.3f}",
            "Recall": f"{metrics['Recall']:.3f}",
            "mAP@50": f"{metrics['mAP50']:.4f}",
            "mAP@50-95": f"{metrics['mAP50-95']:.4f}",
        })
    df_overall = pd.DataFrame(overall_rows)
    st.dataframe(df_overall, use_container_width=True, hide_index=True)

    if st.button("💾 Export overall mAP table", key="export_overall"):
        export_dataframe(df_overall, "exp1_overall_map")

    # --- Table 2: Per-class AP ---
    st.subheader("Table: Per-Class Average Precision")

    perclass_rows = []
    for model in ["final_n", "final_x"]:
        display_name = "YOLOv8n" if model == "final_n" else "YOLOv8x"
        for cls_key, cls_data in PERCLASS_AP[model].items():
            perclass_rows.append({
                "Model": display_name,
                "Class": CLASS_DISPLAY_NAMES[cls_key],
                "AP@50": f"{cls_data['AP50']:.4f}",
                "AP@50-95": f"{cls_data['AP50-95']:.4f}",
            })
    df_perclass = pd.DataFrame(perclass_rows)
    st.dataframe(df_perclass, use_container_width=True, hide_index=True)

    if st.button("💾 Export per-class AP table", key="export_perclass"):
        export_dataframe(df_perclass, "exp1_perclass_ap")

    # --- Chart: Per-class AP comparison ---
    st.subheader("Chart: Per-Class AP@50 Comparison")

    fig, ax = plt.subplots(figsize=(10, 5))
    classes = list(CLASS_DISPLAY_NAMES.values())
    x = np.arange(len(classes))
    width = 0.35

    ap50_n = [PERCLASS_AP["final_n"][k]["AP50"] for k in CLASS_DISPLAY_NAMES]
    ap50_x = [PERCLASS_AP["final_x"][k]["AP50"] for k in CLASS_DISPLAY_NAMES]

    bars1 = ax.bar(x - width / 2, ap50_n, width, label="YOLOv8n", color="#42A5F5", edgecolor="white")
    bars2 = ax.bar(x + width / 2, ap50_x, width, label="YOLOv8x", color="#EF5350", edgecolor="white")

    ax.set_ylabel("AP@50")
    ax.set_title("Per-Class AP@50: YOLOv8n vs YOLOv8x")
    ax.set_xticks(x)
    ax.set_xticklabels(classes, rotation=15, ha="right")
    ax.set_ylim(0.75, 1.02)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    # Value labels on bars
    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=8)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    st.pyplot(fig)

    if st.button("💾 Export AP@50 chart", key="export_ap50_chart"):
        export_figure(fig, "exp1_perclass_ap50_comparison")

    # --- Chart: Per-class AP@50-95 comparison ---
    st.subheader("Chart: Per-Class AP@50-95 Comparison")

    fig2, ax2 = plt.subplots(figsize=(10, 5))
    ap_n = [PERCLASS_AP["final_n"][k]["AP50-95"] for k in CLASS_DISPLAY_NAMES]
    ap_x = [PERCLASS_AP["final_x"][k]["AP50-95"] for k in CLASS_DISPLAY_NAMES]

    bars1 = ax2.bar(x - width / 2, ap_n, width, label="YOLOv8n", color="#42A5F5", edgecolor="white")
    bars2 = ax2.bar(x + width / 2, ap_x, width, label="YOLOv8x", color="#EF5350", edgecolor="white")

    ax2.set_ylabel("AP@50-95")
    ax2.set_title("Per-Class AP@50-95: YOLOv8n vs YOLOv8x")
    ax2.set_xticks(x)
    ax2.set_xticklabels(classes, rotation=15, ha="right")
    ax2.set_ylim(0.3, 0.9)
    ax2.legend()
    ax2.grid(axis="y", alpha=0.3)

    for bar in bars1:
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                 f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=8)
    for bar in bars2:
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                 f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    st.pyplot(fig2)

    if st.button("💾 Export AP@50-95 chart", key="export_ap95_chart"):
        export_figure(fig2, "exp1_perclass_ap50_95_comparison")

    # --- Interpretation ---
    st.divider()
    st.subheader("Key Observations")
    st.markdown("""
    - **Skydiver** has the lowest AP for both models (0.806 / 0.882 AP@50) — small, variable appearance
    - **Helicopter and Airplane** are near-perfect (>0.98 AP@50) — large, consistent objects
    - **YOLOv8x improves Skydiver detection** most (+7.6% AP@50), suggesting the larger model
      captures more fine-grained features for the hardest class
    - **Parachute/Canopy AP@50-95 drops for YOLOv8x** (0.507 → 0.476) — tighter box fitting
      may actually hurt for this deformable object class
    - **Overall mAP@50 difference is modest** (0.934 → 0.955), questioning whether the 6× larger
      model justifies the computational cost for deployment
    """)


def render_threshold_analysis() -> None:
    """Render threshold sensitivity analysis."""
    st.header("4.2 Threshold Sensitivity Analysis")

    st.markdown(f"""
    **Source:** Threshold optimization run `2026-03-19_10-38-43` on Fold 1 (Ravenna, 205 videos)
    using MOT data from validation run `2026-03-18_23-24-54` (final_n).
    Thresholds swept from 0.10 to 0.90 in steps of 0.05 (17 candidates).
    Tolerance: ±30 frames. Min track age: 3 frames.
    """)

    # Load sweep data
    sky_csv = THRESHOLD_OPT_DIR / "skydiver_sweep.csv"
    can_csv = THRESHOLD_OPT_DIR / "canopy_sweep.csv"
    opt_csv = THRESHOLD_OPT_DIR / "optimal_thresholds.csv"

    if not sky_csv.exists() or not can_csv.exists():
        st.error(f"Sweep CSVs not found in {THRESHOLD_OPT_DIR}")
        return

    df_sky = pd.read_csv(sky_csv)
    df_can = pd.read_csv(can_csv)
    df_opt = pd.read_csv(opt_csv)

    # --- Table: Optimal thresholds ---
    st.subheader("Table: Optimal Thresholds")
    st.dataframe(df_opt, use_container_width=True, hide_index=True)

    if st.button("💾 Export optimal thresholds", key="export_opt_thresh"):
        export_dataframe(df_opt, "exp1_optimal_thresholds")

    # --- Chart: F1 vs Threshold (both events) ---
    st.subheader("Chart: F1-Score vs Confidence Threshold")

    fig, ax = plt.subplots(figsize=(10, 5))

    # Filter out thresholds where everything is 0 (no detections)
    sky_valid = df_sky[df_sky["f1"] > 0]
    can_valid = df_can[df_can["f1"] > 0]

    ax.plot(sky_valid["threshold"], sky_valid["f1"], "o-", color="#42A5F5",
            linewidth=2, markersize=6, label="Exit (Skydiver)")
    ax.plot(can_valid["threshold"], can_valid["f1"], "s-", color="#EF5350",
            linewidth=2, markersize=6, label="Canopy")

    # Mark optimal points
    sky_opt = df_opt[df_opt["event"] == "Skydiver"]
    can_opt = df_opt[df_opt["event"] == "Canopy"]

    for _, row in sky_opt[sky_opt["metric"] == "F1"].iterrows():
        ax.axvline(x=row["optimal_threshold"], color="#42A5F5", linestyle="--", alpha=0.5)
        ax.annotate(f"opt={row['optimal_threshold']:.2f}\nF1={row['value']:.3f}",
                    xy=(row["optimal_threshold"], row["value"]),
                    xytext=(row["optimal_threshold"] - 0.12, row["value"] - 0.08),
                    fontsize=9, color="#42A5F5",
                    arrowprops=dict(arrowstyle="->", color="#42A5F5"))

    for _, row in can_opt[can_opt["metric"] == "F1"].iterrows():
        ax.axvline(x=row["optimal_threshold"], color="#EF5350", linestyle="--", alpha=0.5)
        ax.annotate(f"opt={row['optimal_threshold']:.2f}\nF1={row['value']:.3f}",
                    xy=(row["optimal_threshold"], row["value"]),
                    xytext=(row["optimal_threshold"] + 0.05, row["value"] - 0.08),
                    fontsize=9, color="#EF5350",
                    arrowprops=dict(arrowstyle="->", color="#EF5350"))

    ax.set_xlabel("Confidence Threshold")
    ax.set_ylabel("F1-Score @ ±30 frames")
    ax.set_title("Event Detection F1 vs Confidence Threshold (Fold 1, YOLOv8n)")
    ax.set_xlim(0.05, 0.95)
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig)

    if st.button("💾 Export F1 vs threshold chart", key="export_f1_thresh"):
        export_figure(fig, "exp1_f1_vs_threshold")

    # --- Chart: MAE vs Threshold ---
    st.subheader("Chart: MAE vs Confidence Threshold")

    fig2, ax2 = plt.subplots(figsize=(10, 5))

    sky_mae_valid = df_sky[df_sky["mae"].notna() & (df_sky["n_valid"] > 0)]
    can_mae_valid = df_can[df_can["mae"].notna() & (df_can["n_valid"] > 0)]

    ax2.plot(sky_mae_valid["threshold"], sky_mae_valid["mae"], "o-", color="#42A5F5",
             linewidth=2, markersize=6, label="Exit (Skydiver)")
    ax2.plot(can_mae_valid["threshold"], can_mae_valid["mae"], "s-", color="#EF5350",
             linewidth=2, markersize=6, label="Canopy")

    # Mark optimal MAE points
    for _, row in sky_opt[sky_opt["metric"] == "MAE"].iterrows():
        ax2.axvline(x=row["optimal_threshold"], color="#42A5F5", linestyle="--", alpha=0.5)
        ax2.annotate(f"opt={row['optimal_threshold']:.2f}\nMAE={row['value']:.1f}",
                     xy=(row["optimal_threshold"], row["value"]),
                     xytext=(row["optimal_threshold"] - 0.15, row["value"] + 50),
                     fontsize=9, color="#42A5F5",
                     arrowprops=dict(arrowstyle="->", color="#42A5F5"))

    for _, row in can_opt[can_opt["metric"] == "MAE"].iterrows():
        ax2.axvline(x=row["optimal_threshold"], color="#EF5350", linestyle="--", alpha=0.5)
        ax2.annotate(f"opt={row['optimal_threshold']:.2f}\nMAE={row['value']:.1f}",
                     xy=(row["optimal_threshold"], row["value"]),
                     xytext=(row["optimal_threshold"] + 0.05, row["value"] + 50),
                     fontsize=9, color="#EF5350",
                     arrowprops=dict(arrowstyle="->", color="#EF5350"))

    ax2.set_xlabel("Confidence Threshold")
    ax2.set_ylabel("MAE (frames)")
    ax2.set_title("Event Detection MAE vs Confidence Threshold (Fold 1, YOLOv8n)")
    ax2.set_xlim(0.05, 0.95)
    ax2.legend()
    ax2.grid(alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig2)

    if st.button("💾 Export MAE vs threshold chart", key="export_mae_thresh"):
        export_figure(fig2, "exp1_mae_vs_threshold")

    # --- Chart: Precision / Recall vs Threshold ---
    st.subheader("Chart: Precision & Recall vs Threshold")

    fig3, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(14, 5))

    for ax, df_event, title in [
        (ax3a, df_sky, "Exit (Skydiver)"),
        (ax3b, df_can, "Canopy"),
    ]:
        valid = df_event[df_event["f1"] > 0]
        ax.plot(valid["threshold"], valid["precision"], "o-", color="#66BB6A",
                linewidth=2, markersize=5, label="Precision")
        ax.plot(valid["threshold"], valid["recall"], "s-", color="#FFA726",
                linewidth=2, markersize=5, label="Recall")
        ax.plot(valid["threshold"], valid["f1"], "^-", color="#AB47BC",
                linewidth=2, markersize=5, label="F1")
        ax.set_xlabel("Confidence Threshold")
        ax.set_ylabel("Score")
        ax.set_title(title)
        ax.set_xlim(0.05, 0.85)
        ax.set_ylim(0, 1.05)
        ax.legend()
        ax.grid(alpha=0.3)

    plt.tight_layout()
    st.pyplot(fig3)

    if st.button("💾 Export P/R/F1 chart", key="export_prf1"):
        export_figure(fig3, "exp1_precision_recall_vs_threshold")

    # --- Full sweep tables ---
    st.subheader("Full Sweep Data")

    with st.expander("Skydiver (Exit) sweep"):
        st.dataframe(df_sky, use_container_width=True, hide_index=True)
        if st.button("💾 Export skydiver sweep", key="export_sky_sweep"):
            export_dataframe(df_sky, "exp1_skydiver_threshold_sweep")

    with st.expander("Canopy sweep"):
        st.dataframe(df_can, use_container_width=True, hide_index=True)
        if st.button("💾 Export canopy sweep", key="export_can_sweep"):
            export_dataframe(df_can, "exp1_canopy_threshold_sweep")

    # --- Existing plots ---
    st.subheader("Existing Threshold Plots")
    for plot_name in ["threshold_optimization.png", "threshold_skydiver.png", "threshold_canopy.png"]:
        img_path = THRESHOLD_OPT_DIR / plot_name
        if img_path.exists():
            st.markdown(f"**{plot_name}**")
            st.image(str(img_path), use_container_width=True)
            if st.button(f"💾 Export {plot_name}", key=f"export_{plot_name}"):
                copy_existing_figure(img_path, f"exp1_{plot_name.replace('.png', '')}")

    # --- Key observations ---
    st.divider()
    st.subheader("Key Observations")
    st.markdown("""
    - **Exit detection is robust**: F1 stays above 0.90 for thresholds 0.55–0.75, with a clear
      optimum at **0.70** (F1=0.980, MAE=24.0 frames). Recall is 1.0 across the entire range
      below 0.80 — every exit is detected.
    - **Canopy detection is more sensitive**: F1 peaks at **0.60** (F1=0.846) but drops to 0.623
      at 0.70. The MAE-optimal threshold is 0.70 (MAE=58.7 frames) but at the cost of much lower F1.
      Precision drops from 0.734 to 0.452 — many false positives at lower thresholds, poor detection
      rate at higher thresholds.
    - **The threshold gap**: Exit optimal = 0.70, Canopy F1-optimal = 0.60 but MAE-optimal = 0.70.
      Using a universal threshold of 0.70 for both minimizes MAE for both events but sacrifices
      ~26% canopy F1 (0.846 → 0.623) compared to the F1-optimal setting.
    - **False positives dominate at low thresholds**: At conf=0.10, there are 87 FP exits and
      117 FP canopy events — caused by helicopter silhouettes and brief aircraft misclassifications.
    """)


@st.cache_data(ttl=60)
def load_event_detection_data() -> pd.DataFrame:
    """Load event detection results from Run 5 (final validation run).

    Reads detailed_results.csv and raw_results.csv for all 4 combinations
    (2 models × 2 folds) and computes MAE in frames and seconds.
    Returns a DataFrame with one row per model/fold/event combination.
    """
    combos = [
        ("final_n", "fold1_ravenna/ravenna", "Ravenna (Fold 1)", "intra-type"),
        ("final_n", "fold2_katar/katar", "Qatar (Fold 2)", "inter-type"),
        ("final_x", "fold1_ravenna/ravenna", "Ravenna (Fold 1)", "intra-type"),
        ("final_x", "fold2_katar/katar", "Qatar (Fold 2)", "inter-type"),
    ]
    results: list[dict] = []

    for model, foldpath, fold_label, fold_type in combos:
        base = VALIDATION_RUN_DIR / model / foldpath
        raw_path = base / "csv_data" / "raw_results.csv"
        det_path = base / "csv_data" / "detailed_results.csv"

        if not raw_path.exists() or not det_path.exists():
            continue

        # Read per-video FPS from raw_results
        fps_map: dict[str, float] = {}
        with open(raw_path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                fps_map[row["video_name"]] = float(row["fps"])

        # Read errors from detailed_results
        with open(det_path, encoding="utf-8") as f:
            det_rows = list(csv.DictReader(f))

        total_videos = len(det_rows)

        for event in ["skydiver", "canopy"]:
            # Read tolerance metrics for F1/P/R at various tolerances
            tol_path = base / "csv_data" / f"{event}_tolerance_metrics.csv"
            tol_data: dict[int, dict] = {}
            if tol_path.exists():
                with open(tol_path, encoding="utf-8") as f:
                    for row in csv.DictReader(f):
                        tol_data[int(row["tolerance"])] = row

            # Compute frame and seconds errors
            frame_errors: list[float] = []
            sec_errors: list[float] = []
            n_pred = 0
            n_gt = 0
            for row in det_rows:
                p = row.get(f"{event}_predicted", "").strip()
                g = row.get(f"{event}_gt", "").strip()
                e = row.get(f"{event}_abs_error", "").strip()
                if p:
                    n_pred += 1
                if g:
                    n_gt += 1
                if p and g and e:
                    err_f = float(e)
                    fps = fps_map.get(row["video_name"], 60.0)
                    frame_errors.append(err_f)
                    sec_errors.append(err_f / fps)

            mae_f = statistics.mean(frame_errors) if frame_errors else float("nan")
            mae_s = statistics.mean(sec_errors) if sec_errors else float("nan")
            med_f = statistics.median(frame_errors) if frame_errors else float("nan")
            med_s = statistics.median(sec_errors) if sec_errors else float("nan")

            # Get tolerance metrics
            t30 = tol_data.get(30, {})
            display_model = "YOLOv8n" if model == "final_n" else "YOLOv8x"
            event_label = "Exit" if event == "skydiver" else "Canopy"

            results.append({
                "Model": display_model,
                "model_key": model,
                "Fold": fold_label,
                "fold_type": fold_type,
                "Event": event_label,
                "event_key": event,
                "n_videos": total_videos,
                "n_gt": n_gt,
                "n_pred": n_pred,
                "n_matched": len(frame_errors),
                "MAE (frames)": round(mae_f, 1),
                "MAE (s)": round(mae_s, 2),
                "Median (frames)": round(med_f, 1),
                "Median (s)": round(med_s, 2),
                "F1@10": round(float(tol_data.get(10, {}).get("f1_score", 0)), 3),
                "F1@15": round(float(tol_data.get(15, {}).get("f1_score", 0)), 3),
                "F1@30": round(float(tol_data.get(30, {}).get("f1_score", 0)), 3),
                "F1@60": round(float(tol_data.get(60, {}).get("f1_score", 0)), 3),
                "P@30": round(float(t30.get("precision", 0)), 3),
                "R@30": round(float(t30.get("recall", 0)), 3),
                "TP@30": int(t30.get("TP", 0)),
                "FP@30": int(t30.get("FP", 0)),
                "FN@30": int(t30.get("FN", 0)),
            })

    return pd.DataFrame(results)


def render_event_detection() -> None:
    """Render event detection performance (Section 4.3)."""
    st.header("4.3 Event Detection Performance")

    st.markdown("""
    **Source:** Validation run `2026-03-19_22-41-40` — both models (YOLOv8n, YOLOv8x),
    both LOCO folds (Ravenna intra-type, Qatar inter-type), optimized thresholds
    (skydiver = 0.70, canopy = 0.70). ~40h runtime on 453 annotated videos.
    MAE in seconds uses per-video FPS (Ravenna: 30–120 fps, Qatar: 60 fps).
    """)

    df = load_event_detection_data()
    if df.empty:
        st.error(f"No validation data found in {VALIDATION_RUN_DIR}")
        return

    # ── Table 1: Main results table (compact, thesis-style) ──────────────
    st.subheader("Table: Event Detection Results (All Conditions)")

    display_cols = ["Model", "Fold", "Event", "n_matched", "MAE (s)",
                    "Median (s)", "F1@30", "P@30", "R@30"]
    df_display = df[display_cols].copy()
    df_display = df_display.rename(columns={"n_matched": "n"})
    st.dataframe(df_display, use_container_width=True, hide_index=True)

    if st.button("💾 Export main results table", key="export_evt_main"):
        export_dataframe(df_display, "exp1_event_detection_results")

    # ── Table 2: Pivot table (thesis-format) ─────────────────────────────
    st.subheader("Table: Thesis-Format Summary")

    # Build the 2×2 pivot format
    pivot_rows = []
    for event in ["Exit", "Canopy"]:
        for metric_name, metric_col in [("F1@30", "F1@30"), ("MAE (s)", "MAE (s)"),
                                         ("Recall", "R@30")]:
            row: dict = {"Event": event, "Metric": metric_name}
            for fold in ["Ravenna (Fold 1)", "Qatar (Fold 2)"]:
                for model_disp in ["YOLOv8n", "YOLOv8x"]:
                    mask = (df["Event"] == event) & (df["Fold"] == fold) & (df["Model"] == model_disp)
                    val = df.loc[mask, metric_col].values
                    col_name = f"{fold.split(' ')[0]} — {model_disp}"
                    row[col_name] = val[0] if len(val) > 0 else "—"
            pivot_rows.append(row)

    df_pivot = pd.DataFrame(pivot_rows)
    st.dataframe(df_pivot, use_container_width=True, hide_index=True)

    if st.button("💾 Export thesis pivot table", key="export_evt_pivot"):
        export_dataframe(df_pivot, "exp1_event_detection_pivot")

    # ── Chart 1: F1@30 grouped bar chart ─────────────────────────────────
    st.subheader("Chart: F1@30 by Model, Fold, and Event")

    fig, ax = plt.subplots(figsize=(12, 5))

    conditions = []
    for fold in ["Ravenna (Fold 1)", "Qatar (Fold 2)"]:
        for event in ["Exit", "Canopy"]:
            conditions.append(f"{fold.split(' ')[0]}\n{event}")

    x = np.arange(len(conditions))
    width = 0.35

    f1_n = []
    f1_x = []
    for fold in ["Ravenna (Fold 1)", "Qatar (Fold 2)"]:
        for event in ["Exit", "Canopy"]:
            mask_n = (df["Event"] == event) & (df["Fold"] == fold) & (df["Model"] == "YOLOv8n")
            mask_x = (df["Event"] == event) & (df["Fold"] == fold) & (df["Model"] == "YOLOv8x")
            f1_n.append(df.loc[mask_n, "F1@30"].values[0] if mask_n.any() else 0)
            f1_x.append(df.loc[mask_x, "F1@30"].values[0] if mask_x.any() else 0)

    bars1 = ax.bar(x - width / 2, f1_n, width, label="YOLOv8n", color="#42A5F5", edgecolor="white")
    bars2 = ax.bar(x + width / 2, f1_x, width, label="YOLOv8x", color="#EF5350", edgecolor="white")

    for bars in [bars1, bars2]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01,
                    f"{h:.3f}", ha="center", va="bottom", fontsize=9)

    ax.set_ylabel("F1-Score @ ±30 frames")
    ax.set_title("Event Detection F1 — LOCO Cross-Validation")
    ax.set_xticks(x)
    ax.set_xticklabels(conditions)
    ax.set_ylim(0, 1.1)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    ax.axhline(y=0.8, color="gray", linestyle=":", alpha=0.5, label="_80% baseline")
    plt.tight_layout()
    st.pyplot(fig)

    if st.button("💾 Export F1 bar chart", key="export_f1_bar"):
        export_figure(fig, "exp1_event_detection_f1_comparison")

    # ── Chart 2: MAE (seconds) comparison ────────────────────────────────
    st.subheader("Chart: MAE (seconds) by Condition")

    fig2, ax2 = plt.subplots(figsize=(12, 5))

    mae_n = []
    mae_x = []
    for fold in ["Ravenna (Fold 1)", "Qatar (Fold 2)"]:
        for event in ["Exit", "Canopy"]:
            mask_n = (df["Event"] == event) & (df["Fold"] == fold) & (df["Model"] == "YOLOv8n")
            mask_x = (df["Event"] == event) & (df["Fold"] == fold) & (df["Model"] == "YOLOv8x")
            mae_n.append(df.loc[mask_n, "MAE (s)"].values[0] if mask_n.any() else 0)
            mae_x.append(df.loc[mask_x, "MAE (s)"].values[0] if mask_x.any() else 0)

    bars1 = ax2.bar(x - width / 2, mae_n, width, label="YOLOv8n", color="#42A5F5", edgecolor="white")
    bars2 = ax2.bar(x + width / 2, mae_x, width, label="YOLOv8x", color="#EF5350", edgecolor="white")

    for bars in [bars1, bars2]:
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.05,
                     f"{h:.2f}s", ha="center", va="bottom", fontsize=9)

    ax2.set_ylabel("MAE (seconds)")
    ax2.set_title("Event Detection MAE — LOCO Cross-Validation")
    ax2.set_xticks(x)
    ax2.set_xticklabels(conditions)
    ax2.legend()
    ax2.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig2)

    if st.button("💾 Export MAE bar chart", key="export_mae_bar"):
        export_figure(fig2, "exp1_event_detection_mae_comparison")

    # ── Chart 3: F1 across tolerances ────────────────────────────────────
    st.subheader("Chart: F1-Score Across Tolerance Levels")

    fig3, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(14, 5))
    tolerances = [10, 15, 30, 60]

    for ax, event, title in [(ax3a, "Exit", "Exit Detection"),
                              (ax3b, "Canopy", "Canopy Detection")]:
        for model_disp, color, marker in [("YOLOv8n", "#42A5F5", "o"),
                                           ("YOLOv8x", "#EF5350", "s")]:
            for fold, ls in [("Ravenna (Fold 1)", "-"), ("Qatar (Fold 2)", "--")]:
                mask = (df["Event"] == event) & (df["Fold"] == fold) & (df["Model"] == model_disp)
                row = df.loc[mask]
                if row.empty:
                    continue
                f1_vals = [row[f"F1@{t}"].values[0] for t in tolerances]
                fold_short = fold.split(" ")[0]
                ax.plot(tolerances, f1_vals, f"{marker}{ls}", color=color,
                        linewidth=2, markersize=6, label=f"{model_disp} — {fold_short}")
        ax.set_xlabel("Tolerance (frames)")
        ax.set_ylabel("F1-Score")
        ax.set_title(title)
        ax.set_xticks(tolerances)
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    st.pyplot(fig3)

    if st.button("💾 Export F1 tolerance chart", key="export_f1_tol"):
        export_figure(fig3, "exp1_f1_across_tolerances")

    # ── Existing visualizations from Run 5 ───────────────────────────────
    st.subheader("Error Distributions & Cumulative Accuracy")

    viz_tabs = st.tabs(["YOLOv8n — Ravenna", "YOLOv8n — Qatar",
                        "YOLOv8x — Ravenna", "YOLOv8x — Qatar"])

    viz_combos = [
        ("final_n", "fold1_ravenna/ravenna"),
        ("final_n", "fold2_katar/katar"),
        ("final_x", "fold1_ravenna/ravenna"),
        ("final_x", "fold2_katar/katar"),
    ]

    for tab, (model, foldpath) in zip(viz_tabs, viz_combos):
        with tab:
            viz_dir = VALIDATION_RUN_DIR / model / foldpath / "visualizations"
            if not viz_dir.exists():
                st.warning(f"No visualizations found at {viz_dir}")
                continue

            for img_name, img_title in [
                ("combined_error_histograms.png", "Error Histograms"),
                ("cumulative_accuracy_skydiver_exit.png", "Cumulative Accuracy — Exit"),
                ("cumulative_accuracy_canopy_opening.png", "Cumulative Accuracy — Canopy"),
                ("precision_recall_tolerance_skydiver_exit.png", "P/R/F1 vs Tolerance — Exit"),
                ("precision_recall_tolerance_canopy_opening.png", "P/R/F1 vs Tolerance — Canopy"),
            ]:
                img_path = viz_dir / img_name
                if img_path.exists():
                    st.markdown(f"**{img_title}**")
                    st.image(str(img_path), use_container_width=True)
                    export_key = f"export_{model}_{foldpath.replace('/', '_')}_{img_name}"
                    if st.button(f"💾 Export", key=export_key):
                        fig_name = f"exp1_{model}_{foldpath.split('/')[0]}_{img_name.replace('.png', '')}"
                        copy_existing_figure(img_path, fig_name)

    # ── Key Observations ─────────────────────────────────────────────────
    st.divider()
    st.subheader("Key Observations")
    st.markdown("""
    - **Exit detection on Fold 1 (Ravenna)** is near-perfect: F1 ≈ 0.98, MAE ≈ 0.1–0.3 s,
      Recall = 1.000 for both models. Every exit is detected within 30 frames.
    - **Canopy detection is harder**: F1 drops to 0.70–0.76 on Fold 1 due to low precision
      (many false positives from helicopter/aircraft shapes).
    - **Qatar (Fold 2) shows the cross-domain gap**: Exit MAE jumps to 2–3 s, Canopy MAE
      to 1.7–4.2 s. This is driven by the 3:1 airplane-to-helicopter training data imbalance.
    - **YOLOv8x has mixed effects on Fold 2**: improves canopy detection (+27% F1) but slightly
      degrades exit detection (−3% F1), suggesting overfitting to airplane exit patterns.
    - **Median ≪ Mean** across all conditions, indicating heavy-tailed error distributions —
      most predictions are accurate, but a few outlier videos inflate the mean.
    - **Practical accuracy**: At ±60 frame tolerance (~1 s), F1 exceeds 0.80 for all conditions
      except Qatar canopy with YOLOv8n (0.73).
    """)


# Computational cost data — verified via model.info() and benchmark on CPU
# Benchmark: 20 timed runs per model, imgsz=1280 and 640, dummy input tensors
# Hardware: CPU-only (no CUDA in benchmark environment)
COMPUTATIONAL_COST: dict[str, dict[str, object]] = {
    "final_n": {
        "display_name": "YOLOv8n",
        "parameters_m": 3.0,
        "gflops": 8.2,
        "layers": 130,
        "model_size_mb": 5.9,
        "inference_cpu_1280_ms": 104,
        "inference_cpu_640_ms": 47,
        "training_hours": 4.4,
    },
    "final_x": {
        "display_name": "YOLOv8x",
        "parameters_m": 68.2,
        "gflops": 258.1,
        "layers": 210,
        "model_size_mb": 130.4,
        "inference_cpu_1280_ms": 1660,
        "inference_cpu_640_ms": 515,
        "training_hours": 23.6,
    },
}


def render_computational_cost() -> None:
    """Render computational cost comparison (Section 4.4)."""
    st.header("4.4 Computational Cost")

    st.markdown("""
    **Source:** Model architecture from `model.info()` (Ultralytics). Inference
    benchmarks: 20 timed runs per model on CPU with synthetic input tensors
    (imgsz = 1280, the resolution used in the pipeline). Model sizes from
    `best.pt` file sizes. Training times from `run_info.yaml`.
    """)

    # --- Table: Architecture comparison ---
    st.subheader("Table: Model Architecture & Inference Cost")

    cost_rows = []
    for model_key in ["final_n", "final_x"]:
        d = COMPUTATIONAL_COST[model_key]
        cost_rows.append({
            "Model": d["display_name"],
            "Parameters": f"{d['parameters_m']:.1f} M",
            "GFLOPs": f"{d['gflops']:.1f}",
            "Layers": d["layers"],
            "Size (MB)": f"{d['model_size_mb']:.1f}",
            "Inference 1280px (ms)": d["inference_cpu_1280_ms"],
            "Inference 640px (ms)": d["inference_cpu_640_ms"],
            "Training (h)": d["training_hours"],
        })

    # Add ratio row
    n = COMPUTATIONAL_COST["final_n"]
    x = COMPUTATIONAL_COST["final_x"]
    cost_rows.append({
        "Model": "Ratio (x / n)",
        "Parameters": f"{x['parameters_m'] / n['parameters_m']:.1f}×",
        "GFLOPs": f"{x['gflops'] / n['gflops']:.1f}×",
        "Layers": f"{x['layers'] / n['layers']:.1f}×",
        "Size (MB)": f"{x['model_size_mb'] / n['model_size_mb']:.1f}×",
        "Inference 1280px (ms)": f"{x['inference_cpu_1280_ms'] / n['inference_cpu_1280_ms']:.1f}×",
        "Inference 640px (ms)": f"{x['inference_cpu_640_ms'] / n['inference_cpu_640_ms']:.1f}×",
        "Training (h)": f"{x['training_hours'] / n['training_hours']:.1f}×",
    })

    df_cost = pd.DataFrame(cost_rows)
    st.dataframe(df_cost, use_container_width=True, hide_index=True)

    if st.button("💾 Export cost table", key="export_cost_table"):
        export_dataframe(df_cost, "exp1_computational_cost")

    # --- Chart: Cost vs Accuracy trade-off ---
    st.subheader("Chart: Accuracy vs Computational Cost")

    # Collect F1 values from event detection data
    df_events = load_event_detection_data()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: Parameters vs F1
    ax1 = axes[0]
    for model_disp, color, marker in [("YOLOv8n", "#42A5F5", "o"), ("YOLOv8x", "#EF5350", "s")]:
        model_key = "final_n" if model_disp == "YOLOv8n" else "final_x"
        params = COMPUTATIONAL_COST[model_key]["parameters_m"]
        for _, row in df_events[df_events["Model"] == model_disp].iterrows():
            ax1.scatter(params, row["F1@30"], color=color, marker=marker, s=100, zorder=5)
            label_text = f"{row['Fold'].split(' ')[0][:3]}/{row['Event'][:3]}"
            ax1.annotate(label_text, (params, row["F1@30"]),
                         textcoords="offset points", xytext=(8, 0), fontsize=7)

    ax1.set_xlabel("Parameters (M)")
    ax1.set_ylabel("F1@30")
    ax1.set_title("Detection Accuracy vs Model Size")
    ax1.set_xscale("log")
    ax1.set_xlim(1, 200)
    ax1.set_ylim(0.4, 1.05)
    ax1.grid(alpha=0.3)
    # Custom legend
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#42A5F5", markersize=10, label="YOLOv8n"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor="#EF5350", markersize=10, label="YOLOv8x"),
    ]
    ax1.legend(handles=legend_elements)

    # Right: Inference time vs F1
    ax2 = axes[1]
    for model_disp, color, marker in [("YOLOv8n", "#42A5F5", "o"), ("YOLOv8x", "#EF5350", "s")]:
        model_key = "final_n" if model_disp == "YOLOv8n" else "final_x"
        inf_time = COMPUTATIONAL_COST[model_key]["inference_cpu_1280_ms"]
        for _, row in df_events[df_events["Model"] == model_disp].iterrows():
            ax2.scatter(inf_time, row["F1@30"], color=color, marker=marker, s=100, zorder=5)
            label_text = f"{row['Fold'].split(' ')[0][:3]}/{row['Event'][:3]}"
            ax2.annotate(label_text, (inf_time, row["F1@30"]),
                         textcoords="offset points", xytext=(8, 0), fontsize=7)

    ax2.set_xlabel("Inference Time (ms, CPU, 1280px)")
    ax2.set_ylabel("F1@30")
    ax2.set_title("Detection Accuracy vs Inference Speed")
    ax2.set_xscale("log")
    ax2.set_ylim(0.4, 1.05)
    ax2.grid(alpha=0.3)
    ax2.legend(handles=legend_elements)

    plt.tight_layout()
    st.pyplot(fig)

    if st.button("💾 Export cost vs accuracy chart", key="export_cost_chart"):
        export_figure(fig, "exp1_cost_vs_accuracy")

    # --- Chart: Bar chart — speedup with marginal accuracy change ---
    st.subheader("Chart: Inference Throughput (FPS)")

    fig2, ax3 = plt.subplots(figsize=(8, 4))
    models = ["YOLOv8n", "YOLOv8x"]
    fps_1280 = [1000.0 / n["inference_cpu_1280_ms"], 1000.0 / x["inference_cpu_1280_ms"]]
    fps_640 = [1000.0 / n["inference_cpu_640_ms"], 1000.0 / x["inference_cpu_640_ms"]]

    bar_x = np.arange(len(models))
    width = 0.35
    bars1 = ax3.bar(bar_x - width / 2, fps_1280, width, label="1280px", color="#42A5F5", edgecolor="white")
    bars2 = ax3.bar(bar_x + width / 2, fps_640, width, label="640px", color="#66BB6A", edgecolor="white")

    for bars in [bars1, bars2]:
        for bar in bars:
            h = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width() / 2, h + 0.2,
                     f"{h:.1f}", ha="center", va="bottom", fontsize=10)

    ax3.set_ylabel("Frames per Second (CPU)")
    ax3.set_title("Inference Throughput — YOLOv8n vs YOLOv8x")
    ax3.set_xticks(bar_x)
    ax3.set_xticklabels(models)
    ax3.legend()
    ax3.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig2)

    if st.button("💾 Export FPS chart", key="export_fps_chart"):
        export_figure(fig2, "exp1_inference_fps")

    # --- Key observations ---
    st.divider()
    st.subheader("Key Observations")
    st.markdown(f"""
    - **YOLOv8x is 22.6× larger** (68.2M vs 3.0M parameters) and **16× slower**
      at the pipeline's inference resolution of 1280px (1,660 ms vs 104 ms per frame on CPU).
    - **YOLOv8n achieves ~9.6 FPS** at 1280px on CPU — potentially sufficient for
      real-time processing on edge hardware with GPU acceleration (e.g., NVIDIA Jetson).
    - **YOLOv8x at 0.6 FPS** on CPU is impractical for real-time use; it requires dedicated
      GPU hardware or resolution reduction (at 640px: ~1.9 FPS).
    - **Accuracy gains are modest and inconsistent**: YOLOv8x improves canopy detection
      (+9% F1 on Fold 1, +27% on Fold 2) but slightly degrades exit detection on Fold 2
      (−3% F1), suggesting overfitting rather than general improvement.
    - **For edge deployment, YOLOv8n is the clear choice**: comparable or better exit detection,
      16× faster inference, 22× smaller model — the marginal canopy improvement of YOLOv8x
      does not justify the computational overhead.
    - **Training cost**: YOLOv8x required 23.6h vs 4.4h for YOLOv8n (5.4× longer),
      impacting iteration speed for hyperparameter tuning and augmentation experiments.
    """)


def _load_tracking_data() -> pd.DataFrame:
    """Load tracking details from all 4 conditions (2 models x 2 folds)."""
    rows = []
    for model in ["final_n", "final_x"]:
        for fold in ["fold1_ravenna", "fold2_katar"]:
            loc = "ravenna" if "ravenna" in fold else "katar"
            csv_path = (
                VALIDATION_RUN_DIR / model / fold / loc / "csv_data" / "raw_results.csv"
            )
            if not csv_path.exists():
                continue
            import ast as _ast

            with open(csv_path, encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    tbc = row.get("tracks_by_class", "{}")
                    try:
                        tracks = _ast.literal_eval(tbc)
                    except Exception:
                        tracks = {}

                    exit_err: float | None = None
                    canopy_err: float | None = None
                    fps = float(row.get("fps", 60))

                    pred_sky = row.get("predicted_skydiver_frame", "")
                    gt_sky = row.get("gt_skydiver_frame", "")
                    if pred_sky and gt_sky:
                        try:
                            exit_err = abs(int(float(pred_sky)) - int(float(gt_sky)))
                        except Exception:
                            pass
                    pred_can = row.get("predicted_canopy_frame", "")
                    gt_can = row.get("gt_canopy_frame", "")
                    if pred_can and gt_can:
                        try:
                            canopy_err = abs(int(float(pred_can)) - int(float(gt_can)))
                        except Exception:
                            pass

                    model_disp = "YOLOv8n" if model == "final_n" else "YOLOv8x"
                    fold_disp = "Fold 1 (Ravenna)" if "ravenna" in fold else "Fold 2 (Qatar)"

                    rows.append(
                        {
                            "Model": model_disp,
                            "Fold": fold_disp,
                            "Video": row["video_name"],
                            "FPS": fps,
                            "Skydiver Tracks": tracks.get("Skydiver", 0),
                            "Canopy Tracks": tracks.get("Canopy", 0),
                            "Aircraft Tracks": tracks.get("Aircraft", 0),
                            "Helicopter Tracks": tracks.get("Helicopter", 0),
                            "Total Tracks": int(row.get("total_tracks", 0)),
                            "Exit Error (f)": exit_err,
                            "Canopy Error (f)": canopy_err,
                        }
                    )
    return pd.DataFrame(rows)


def render_tracking_stability() -> None:
    """Render tracking stability analysis (Section 4.5)."""
    st.header("4.5 Tracking Stability")

    st.markdown("""
    **Source:** `raw_results.csv` from the final validation run (2026-03-19). Track IDs are
    assigned by ByteTrack; ideally each physical object should maintain one track ID throughout
    the video. Multiple IDs indicate track fragmentation (lost + re-acquired).
    """)

    df = _load_tracking_data()
    if df.empty:
        st.error("No tracking data found.")
        return

    # --- Table 1: Summary Statistics per Condition ---
    st.subheader("Table: Track Fragmentation Summary")

    summary_rows = []
    for model in ["YOLOv8n", "YOLOv8x"]:
        for fold in ["Fold 1 (Ravenna)", "Fold 2 (Qatar)"]:
            sub = df[(df["Model"] == model) & (df["Fold"] == fold)]
            if sub.empty:
                continue
            for cls in ["Skydiver", "Canopy", "Aircraft", "Helicopter"]:
                vals = sub[f"{cls} Tracks"]
                pct_single = (vals == 1).sum() / len(vals) * 100
                pct_zero = (vals == 0).sum() / len(vals) * 100
                summary_rows.append(
                    {
                        "Model": model,
                        "Fold": fold.split(" ")[0] + " " + fold.split(" ")[1],
                        "Class": cls,
                        "Mean Tracks": f"{vals.mean():.1f}",
                        "Median": f"{vals.median():.0f}",
                        "Max": f"{vals.max():.0f}",
                        "Single Track %": f"{pct_single:.0f}%",
                        "No Track %": f"{pct_zero:.0f}%",
                    }
                )

    df_summary = pd.DataFrame(summary_rows)
    st.dataframe(df_summary, use_container_width=True, hide_index=True)

    if st.button("Export summary table", key="export_track_summary"):
        export_dataframe(df_summary, "exp1_tracking_stability_summary")

    # --- Chart 1: Track count distribution per class ---
    st.subheader("Chart: Track ID Distribution by Class")

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    classes = ["Skydiver", "Canopy", "Aircraft", "Helicopter"]
    colors = {"YOLOv8n": "#42A5F5", "YOLOv8x": "#EF5350"}

    for idx, cls in enumerate(classes):
        ax = axes[idx // 2][idx % 2]
        for model, color in colors.items():
            vals = df[df["Model"] == model][f"{cls} Tracks"]
            ax.hist(
                vals,
                bins=range(0, int(vals.max()) + 2),
                alpha=0.5,
                color=color,
                label=model,
                edgecolor="white",
            )
        ax.set_title(f"{cls} Tracks per Video")
        ax.set_xlabel("Unique Track IDs")
        ax.set_ylabel("Number of Videos")
        ax.legend()
        ax.grid(alpha=0.3)

    plt.tight_layout()
    st.pyplot(fig)

    if st.button("Export distribution chart", key="export_track_dist"):
        export_figure(fig, "exp1_track_distribution")

    # --- Chart 2: Fragmentation vs Event Detection Error ---
    st.subheader("Chart: Track Fragmentation vs Detection Error")

    fig2, axes2 = plt.subplots(1, 2, figsize=(14, 5))

    # Exit: Skydiver tracks vs exit error
    ax_exit = axes2[0]
    for model, color, marker in [("YOLOv8n", "#42A5F5", "o"), ("YOLOv8x", "#EF5350", "s")]:
        sub = df[(df["Model"] == model) & (df["Exit Error (f)"].notna())]
        ax_exit.scatter(
            sub["Skydiver Tracks"],
            sub["Exit Error (f)"],
            alpha=0.3,
            color=color,
            marker=marker,
            s=20,
            label=model,
        )
    ax_exit.set_xlabel("Skydiver Track IDs per Video")
    ax_exit.set_ylabel("Exit Error (frames)")
    ax_exit.set_title("Skydiver Fragmentation vs Exit Error")
    ax_exit.set_ylim(0, min(500, df["Exit Error (f)"].quantile(0.98)))
    ax_exit.legend()
    ax_exit.grid(alpha=0.3)

    # Canopy: Canopy tracks vs canopy error
    ax_can = axes2[1]
    for model, color, marker in [("YOLOv8n", "#42A5F5", "o"), ("YOLOv8x", "#EF5350", "s")]:
        sub = df[(df["Model"] == model) & (df["Canopy Error (f)"].notna())]
        ax_can.scatter(
            sub["Canopy Tracks"],
            sub["Canopy Error (f)"],
            alpha=0.3,
            color=color,
            marker=marker,
            s=20,
            label=model,
        )
    ax_can.set_xlabel("Canopy Track IDs per Video")
    ax_can.set_ylabel("Canopy Error (frames)")
    ax_can.set_title("Canopy Fragmentation vs Canopy Error")
    ax_can.set_ylim(0, min(800, df["Canopy Error (f)"].quantile(0.98)))
    ax_can.legend()
    ax_can.grid(alpha=0.3)

    plt.tight_layout()
    st.pyplot(fig2)

    if st.button("Export fragmentation chart", key="export_track_frag"):
        export_figure(fig2, "exp1_fragmentation_vs_error")

    # --- Chart 3: Cross-class confusion (helicopter FPs in airplane comp & vice versa) ---
    st.subheader("Chart: Cross-Class False Positive Tracks")

    fig3, axes3 = plt.subplots(1, 2, figsize=(14, 5))

    # Ravenna: Helicopter FP tracks (should be ~0)
    ax_rav = axes3[0]
    for model, color in colors.items():
        sub = df[(df["Model"] == model) & (df["Fold"] == "Fold 1 (Ravenna)")]
        vals = sub["Helicopter Tracks"]
        ax_rav.hist(
            vals,
            bins=range(0, int(vals.max()) + 2),
            alpha=0.5,
            color=color,
            label=f"{model} (mean={vals.mean():.1f})",
            edgecolor="white",
        )
    ax_rav.set_title("Helicopter FP Tracks in Ravenna (Airplane)")
    ax_rav.set_xlabel("Helicopter Track IDs per Video")
    ax_rav.set_ylabel("Number of Videos")
    ax_rav.legend()
    ax_rav.grid(alpha=0.3)

    # Qatar: Airplane FP tracks (should be ~0)
    ax_qat = axes3[1]
    for model, color in colors.items():
        sub = df[(df["Model"] == model) & (df["Fold"] == "Fold 2 (Qatar)")]
        vals = sub["Aircraft Tracks"]
        ax_qat.hist(
            vals,
            bins=range(0, int(vals.max()) + 2),
            alpha=0.5,
            color=color,
            label=f"{model} (mean={vals.mean():.1f})",
            edgecolor="white",
        )
    ax_qat.set_title("Airplane FP Tracks in Qatar (Helicopter)")
    ax_qat.set_xlabel("Aircraft Track IDs per Video")
    ax_qat.set_ylabel("Number of Videos")
    ax_qat.legend()
    ax_qat.grid(alpha=0.3)

    plt.tight_layout()
    st.pyplot(fig3)

    if st.button("Export cross-class chart", key="export_cross_class"):
        export_figure(fig3, "exp1_cross_class_fps")

    # --- Fragmentation vs Error: Grouped Bar Chart ---
    st.subheader("Chart: MAE by Fragmentation Level")

    frag_data = []
    for model in ["YOLOv8n", "YOLOv8x"]:
        for event, track_col, err_col in [
            ("Exit", "Skydiver Tracks", "Exit Error (f)"),
            ("Canopy", "Canopy Tracks", "Canopy Error (f)"),
        ]:
            sub = df[(df["Model"] == model) & (df[err_col].notna())]
            if sub.empty:
                continue
            med = sub[track_col].median()
            low_mae = sub[sub[track_col] <= med][err_col].mean()
            high_mae = sub[sub[track_col] > med][err_col].mean()
            frag_data.append(
                {"Model": model, "Event": event, "Low Frag MAE": low_mae, "High Frag MAE": high_mae}
            )

    if frag_data:
        df_frag = pd.DataFrame(frag_data)
        fig4, ax4 = plt.subplots(figsize=(10, 5))
        x = np.arange(len(df_frag))
        width = 0.35
        bars1 = ax4.bar(x - width / 2, df_frag["Low Frag MAE"], width, label="Low Fragmentation", color="#66BB6A", edgecolor="white")
        bars2 = ax4.bar(x + width / 2, df_frag["High Frag MAE"], width, label="High Fragmentation", color="#EF5350", edgecolor="white")

        for bars in [bars1, bars2]:
            for bar in bars:
                h = bar.get_height()
                ax4.text(bar.get_x() + bar.get_width() / 2, h + 2, f"{h:.0f}", ha="center", va="bottom", fontsize=9)

        ax4.set_ylabel("MAE (frames)")
        ax4.set_title("Event Detection MAE by Track Fragmentation Level")
        labels = [f"{r['Model']}\n{r['Event']}" for _, r in df_frag.iterrows()]
        ax4.set_xticks(x)
        ax4.set_xticklabels(labels)
        ax4.legend()
        ax4.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig4)

        if st.button("Export fragmentation MAE chart", key="export_frag_mae"):
            export_figure(fig4, "exp1_fragmentation_mae")

    # --- Freefall Gap Analysis ---
    st.divider()
    st.subheader("Freefall Detection Gap Analysis")

    st.markdown("""
    **How well is the skydiver detected during freefall?** This analysis counts detection
    gaps (consecutive frames without a skydiver detection above threshold) in the freefall
    phase between GT exit and GT canopy. The pipeline uses conf=0.1 for YOLO inference,
    then applies a per-class threshold of 0.70 downstream. Both levels are shown.
    """)

    gap_csv = THESIS_TABLES_DIR / "tracking_freefall_gaps.csv"
    if gap_csv.exists():
        df_gaps = pd.read_csv(gap_csv)
    else:
        st.warning(f"Gap analysis CSV not found at {gap_csv}")
        df_gaps = pd.DataFrame()

    if not df_gaps.empty:
        # --- Table: Coverage summary per condition × threshold ---
        st.subheader("Table: Freefall Detection Coverage")

        cov_rows = []
        for model in ["final_n", "final_x"]:
            for fold in ["fold1_ravenna", "fold2_katar"]:
                for thresh in [0.0, 0.3, 0.5, 0.7]:
                    sub = df_gaps[
                        (df_gaps["model"] == model)
                        & (df_gaps["fold"] == fold)
                        & (df_gaps["threshold"] == thresh)
                    ]
                    if sub.empty:
                        continue
                    n = len(sub)
                    model_disp = "YOLOv8n" if model == "final_n" else "YOLOv8x"
                    fold_disp = "Ravenna" if "ravenna" in fold else "Qatar"
                    cov_rows.append(
                        {
                            "Model": model_disp,
                            "Fold": fold_disp,
                            "Threshold": f"{thresh:.1f}",
                            "Videos": n,
                            "Avg Coverage %": f"{sub['coverage_pct'].mean():.1f}",
                            "Avg Gaps/Video": f"{sub['num_gaps'].mean():.1f}",
                            "Avg Max Gap (f)": f"{sub['max_gap'].mean():.0f}",
                            "Worst Gap (f)": f"{sub['max_gap'].max():.0f}",
                            ">95% Coverage": f"{(sub['coverage_pct'] >= 95).sum()}/{n}",
                            "Gap >30f": f"{(sub['max_gap'] > 30).sum()}/{n}",
                        }
                    )

        df_cov = pd.DataFrame(cov_rows)
        st.dataframe(df_cov, use_container_width=True, hide_index=True)

        if st.button("Export coverage table", key="export_gap_coverage"):
            export_dataframe(df_cov, "exp1_freefall_coverage")

        # --- Chart: Coverage by threshold (4 conditions) ---
        st.subheader("Chart: Detection Coverage vs Confidence Threshold")

        fig_cov, axes_cov = plt.subplots(1, 2, figsize=(14, 5))
        thresholds = [0.0, 0.3, 0.5, 0.7]
        line_styles = {
            ("final_n", "fold1_ravenna"): ("o-", "#42A5F5", "YOLOv8n / Ravenna"),
            ("final_n", "fold2_katar"): ("s--", "#42A5F5", "YOLOv8n / Qatar"),
            ("final_x", "fold1_ravenna"): ("o-", "#EF5350", "YOLOv8x / Ravenna"),
            ("final_x", "fold2_katar"): ("s--", "#EF5350", "YOLOv8x / Qatar"),
        }

        # Left: Coverage
        ax_c = axes_cov[0]
        for (model, fold), (style, color, label) in line_styles.items():
            coverages = []
            for t in thresholds:
                sub = df_gaps[
                    (df_gaps["model"] == model)
                    & (df_gaps["fold"] == fold)
                    & (df_gaps["threshold"] == t)
                ]
                coverages.append(sub["coverage_pct"].mean() if not sub.empty else 0)
            ax_c.plot(thresholds, coverages, style, color=color, label=label, linewidth=2, markersize=8)

        ax_c.set_xlabel("Confidence Threshold")
        ax_c.set_ylabel("Freefall Coverage (%)")
        ax_c.set_title("Skydiver Detection Coverage During Freefall")
        ax_c.set_ylim(0, 105)
        ax_c.axvline(x=0.7, color="gray", linestyle=":", alpha=0.5, label="Pipeline threshold")
        ax_c.legend(fontsize=8)
        ax_c.grid(alpha=0.3)

        # Right: Avg max gap
        ax_g = axes_cov[1]
        for (model, fold), (style, color, label) in line_styles.items():
            max_gaps = []
            for t in thresholds:
                sub = df_gaps[
                    (df_gaps["model"] == model)
                    & (df_gaps["fold"] == fold)
                    & (df_gaps["threshold"] == t)
                ]
                max_gaps.append(sub["max_gap"].mean() if not sub.empty else 0)
            ax_g.plot(thresholds, max_gaps, style, color=color, label=label, linewidth=2, markersize=8)

        ax_g.set_xlabel("Confidence Threshold")
        ax_g.set_ylabel("Avg Longest Gap (frames)")
        ax_g.set_title("Longest Detection Gap During Freefall")
        ax_g.axvline(x=0.7, color="gray", linestyle=":", alpha=0.5, label="Pipeline threshold")
        ax_g.legend(fontsize=8)
        ax_g.grid(alpha=0.3)

        plt.tight_layout()
        st.pyplot(fig_cov)

        if st.button("Export coverage chart", key="export_cov_chart"):
            export_figure(fig_cov, "exp1_freefall_coverage")

        # --- Chart: Gap length distribution (thresh=0.0 vs 0.7) ---
        st.subheader("Chart: Gap Length Distribution")

        fig_hist, axes_h = plt.subplots(2, 2, figsize=(14, 10))
        conditions = [
            ("final_n", "fold1_ravenna", "YOLOv8n / Ravenna"),
            ("final_n", "fold2_katar", "YOLOv8n / Qatar"),
            ("final_x", "fold1_ravenna", "YOLOv8x / Ravenna"),
            ("final_x", "fold2_katar", "YOLOv8x / Qatar"),
        ]

        for idx, (model, fold, title) in enumerate(conditions):
            ax_h = axes_h[idx // 2][idx % 2]
            for thresh, color, lbl in [(0.0, "#42A5F5", "conf>=0.0 (all)"), (0.7, "#EF5350", "conf>=0.7 (pipeline)")]:
                sub = df_gaps[
                    (df_gaps["model"] == model)
                    & (df_gaps["fold"] == fold)
                    & (df_gaps["threshold"] == thresh)
                ]
                # Flatten max_gap per video into a histogram
                if not sub.empty:
                    vals = sub["max_gap"].clip(upper=200)
                    ax_h.hist(vals, bins=40, alpha=0.5, color=color, label=lbl, edgecolor="white")
            ax_h.set_title(title)
            ax_h.set_xlabel("Longest Gap per Video (frames, capped at 200)")
            ax_h.set_ylabel("Number of Videos")
            ax_h.legend(fontsize=8)
            ax_h.grid(alpha=0.3)

        plt.tight_layout()
        st.pyplot(fig_hist)

        if st.button("Export gap distribution", key="export_gap_dist"):
            export_figure(fig_hist, "exp1_gap_distribution")

    # --- Key Observations ---
    st.divider()
    st.subheader("Key Observations")
    st.markdown("""
    **Track Fragmentation is Pervasive:**
    - Skydivers average 3-5 unique track IDs per video instead of the ideal 1.
      This means ByteTrack loses and re-acquires the skydiver track multiple times.
    - Aircraft tracks are highly fragmented (mean 5-15 IDs), likely due to
      changing appearance as the aircraft moves across the frame.

    **Fragmentation Correlates with Detection Error:**
    - Videos with above-median canopy fragmentation show **2-4x higher MAE** than
      low-fragmentation videos across all conditions.
    - Exit detection is more robust to fragmentation, especially for YOLOv8x.

    **Cross-Class Confusion Reveals Model Differences:**
    - YOLOv8n produces helicopter false positive tracks in **72% of Ravenna videos**
      (mean 3.6 tracks/video) — airplane components are mistaken for helicopters.
    - YOLOv8x reduces this dramatically to **27% of videos** (mean 0.5 tracks/video),
      showing better class discrimination.
    - Both models produce airplane FP tracks in Qatar (helicopter competition):
      YOLOv8n mean 4.6, YOLOv8x mean 2.6 per video.

    **Freefall Detection Coverage:**
    - At the pipeline threshold (0.7), Ravenna maintains ~80% freefall coverage (YOLOv8n)
      and ~65% (YOLOv8x), while Qatar drops to only ~21% for both models.
    - **87% of all gaps are 5 frames or shorter** — harmless for the EventDetector's
      track-age-3 criterion. The remaining 13% include gaps >100 frames.
    - The Qatar coverage gap (62% at conf>=0.0 vs 95% for Ravenna) is the root cause
      of Fold 2's higher MAE — the skydiver is simply not detected during ~40% of freefall.
    - **YOLOv8x does not improve Qatar coverage** (63% vs 62%), confirming that the
      bottleneck is training data imbalance, not model capacity.

    **Implication for Event Detection:**
    - The EventDetector's minimum track age requirement (3 frames) partially mitigates
      fragmentation, but sustained false positive tracks of the wrong aircraft type
      can still interfere with event timing.
    - A lower skydiver threshold for helicopter footage (e.g., 0.3 instead of 0.7)
      would recover most detections, but at the cost of more false positives.
    - Track stability improvements (e.g., appearance-based re-identification) could
      reduce both fragmentation and cross-class confusion.
    """)


def render_training_plots() -> None:
    """Show existing YOLO training plots side by side."""
    st.header("4.6 Training Curves")

    st.markdown("**Source:** YOLO training output plots (auto-generated by Ultralytics).")

    for plot_name, title in [
        ("results.png", "Training & Validation Metrics"),
        ("BoxPR_curve.png", "Precision-Recall Curve"),
        ("BoxF1_curve.png", "F1-Confidence Curve"),
    ]:
        st.subheader(title)
        col1, col2 = st.columns(2)

        for col, (model, label) in zip([col1, col2], [("final_n", "YOLOv8n"), ("final_x", "YOLOv8x")]):
            run_dir = TRAINING_RUNS.get(model)
            if run_dir is None:
                continue
            img_path = run_dir / plot_name
            if img_path.exists():
                col.markdown(f"**{label}**")
                col.image(str(img_path), use_container_width=True)
                if col.button(f"💾 Export {label}", key=f"export_{model}_{plot_name}"):
                    copy_existing_figure(img_path, f"exp1_{model}_{plot_name.replace('.png', '')}")
            else:
                col.warning(f"{plot_name} not found for {label}")


def render_confusion_matrices() -> None:
    """Show confusion matrices side by side."""
    st.header("4.7 Confusion Matrices")

    st.markdown("**Source:** YOLO validation output (auto-generated by Ultralytics).")

    for plot_name, title in [
        ("confusion_matrix_normalized.png", "Normalized Confusion Matrix"),
        ("confusion_matrix.png", "Absolute Confusion Matrix"),
    ]:
        st.subheader(title)
        col1, col2 = st.columns(2)

        for col, (model, label) in zip([col1, col2], [("final_n", "YOLOv8n"), ("final_x", "YOLOv8x")]):
            run_dir = TRAINING_RUNS.get(model)
            if run_dir is None:
                continue
            img_path = run_dir / plot_name
            if img_path.exists():
                col.markdown(f"**{label}**")
                col.image(str(img_path), use_container_width=True)
                if col.button(f"💾 Export {label}", key=f"export_{model}_{plot_name}"):
                    copy_existing_figure(img_path, f"exp1_{model}_{plot_name.replace('.png', '')}")
            else:
                col.warning(f"{plot_name} not found for {label}")

    st.divider()
    st.subheader("Key Observations")
    st.markdown("""
    - Check for **helicopter ↔ parachute/canopy confusion** — this is a known issue
      due to limited helicopter training data (5 videos, 8.1% of frames)
    - Check for **aircraft ↔ skydiver misclassification** — tail fins and antennas
      occasionally classified as skydivers
    """)


# ═══════════════════════════════════════════════════════════════════════════
# PAGE 3: Thesis Results — Experiment 2 (Rotation Detection)
# ═══════════════════════════════════════════════════════════════════════════

EXP2_VARIANTS = ["CNN1D_pose_n", "GRU_pose_n", "CNN1D_pose_x", "GRU_pose_x"]
EXP2_ROTATION_LABELS = ["LEFT", "RIGHT", "BACK"]
EXP2_FULL_LABELS = ["NORMAL", "LEFT", "RIGHT", "BACK"]


def list_rotation_runs() -> list[dict]:
    """Return completed rotation_detection runs, newest first.

    Scans BASE_DIR / results / rotation_detection / runs for directories
    that contain ``comparison_results.json`` and optionally reads
    ``run_info.yaml`` for metadata.
    """
    runs_dir = RESULTS_DIRS["Rotation Detection"]
    if not runs_dir.exists():
        return []
    entries: list[dict] = []
    for d in sorted(runs_dir.iterdir(), reverse=True):
        if not d.is_dir():
            continue
        results_path = d / "comparison_results.json"
        if not results_path.exists():
            continue
        info: dict = {}
        info_path = d / "run_info.yaml"
        if info_path.exists():
            with open(info_path, encoding="utf-8") as f:
                info = yaml.safe_load(f) or {}
        entries.append({
            "run_id": d.name,
            "run_dir": d,
            "status": info.get("status", "unknown"),
            "duration": info.get("duration_seconds"),
            "notes": info.get("notes", ""),
        })
    return entries


@st.cache_data(show_spinner=False)
def load_exp2_results(run_dir_str: str) -> dict:
    """Load comparison_results.json for a given run directory."""
    with open(Path(run_dir_str) / "comparison_results.json", encoding="utf-8") as f:
        return json.load(f)


def _variant_label(variant: str) -> str:
    """Pretty-print a variant identifier (CNN1D_pose_n → CNN1D + pose_n)."""
    if "_pose_" in variant:
        classifier, pose = variant.split("_pose_")
        return f"{classifier} + pose_{pose}"
    return variant


def render_exp2_model_comparison(data: dict) -> None:
    """Section 4.2.1 — compact comparison table across all 4 variants."""
    st.header("4.2.1 Model Comparison")
    st.markdown(
        "Rotation-only metrics (LEFT/RIGHT/BACK, NORMAL excluded) plus "
        "event-level results after post-processing."
    )

    rows = []
    for v in EXP2_VARIANTS:
        if v not in data:
            continue
        m = data[v]
        evt = m.get("event_metrics_agg", {})
        vids = m.get("videos_tested", 68)
        rows.append({
            "Variant": _variant_label(v),
            "Rot-only F1": f"{m['rotation_only_f1_macro']:.3f}",
            "Rot-only Acc": f"{m['rotation_only_accuracy']:.3f}",
            "Class-Acc (pos.)": f"{evt.get('classification_accuracy', 0.0):.3f}",
            "Videos w/ 6 events": f"{m['videos_with_6_pp']}/{vids}",
            "Mean events (raw → pp)": (
                f"{m['mean_events_per_video_raw']:.1f} → "
                f"{m['mean_events_per_video_pp']:.1f}"
            ),
            "Training time (s)": f"{m.get('training_time', 0):.0f}",
        })
    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, hide_index=True)

    if st.button("💾 Export table", key="exp2_export_comparison"):
        # Export raw numeric version (not the pre-formatted strings)
        num_rows = []
        for v in EXP2_VARIANTS:
            if v not in data:
                continue
            m = data[v]
            evt = m.get("event_metrics_agg", {})
            num_rows.append({
                "variant": v,
                "classifier": v.split("_pose_")[0],
                "pose_model": "pose_" + v.split("_pose_")[1],
                "rotation_only_f1_macro": m["rotation_only_f1_macro"],
                "rotation_only_accuracy": m["rotation_only_accuracy"],
                "classification_accuracy_positional": evt.get("classification_accuracy"),
                "videos_with_6_pp": m["videos_with_6_pp"],
                "videos_tested": m.get("videos_tested"),
                "mean_events_raw": m["mean_events_per_video_raw"],
                "mean_events_pp": m["mean_events_per_video_pp"],
                "training_time_s": m.get("training_time"),
            })
        export_dataframe(pd.DataFrame(num_rows), "exp2_model_comparison")


def _plot_confusion_matrix(cm: np.ndarray, labels: list[str], title: str) -> plt.Figure:
    """Render a normalized confusion matrix as a heatmap."""
    cm = np.asarray(cm, dtype=np.float64)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums > 0)

    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)

    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Ground truth")
    ax.set_title(title)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            count = int(cm[i, j])
            frac = cm_norm[i, j]
            color = "white" if frac > 0.5 else "black"
            ax.text(
                j, i, f"{count}\n({frac:.2f})",
                ha="center", va="center", color=color, fontsize=9,
            )

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig


def render_exp2_confusion_matrix(data: dict) -> None:
    """Section 4.2.2 — rotation-only confusion matrix for a chosen variant."""
    st.header("4.2.2 Confusion Matrix (Best Model)")
    st.markdown(
        "Rotation-only 3×3 confusion matrix, normalized by row "
        "(recall per class). Absolute counts shown alongside fractions."
    )

    available = [v for v in EXP2_VARIANTS if v in data]
    default_idx = available.index("GRU_pose_x") if "GRU_pose_x" in available else 0
    variant = st.selectbox(
        "Variant",
        options=available,
        format_func=_variant_label,
        index=default_idx,
        key="exp2_cm_variant",
    )

    cm = data[variant].get("rotation_only_confusion")
    if cm is None:
        st.warning(f"No confusion matrix available for {variant}")
        return

    fig = _plot_confusion_matrix(
        np.array(cm),
        EXP2_ROTATION_LABELS,
        f"Rotation-only Confusion Matrix — {_variant_label(variant)}",
    )
    st.pyplot(fig, use_container_width=False)

    if st.button("💾 Export figure", key="exp2_export_cm"):
        export_figure(fig, f"exp2_confusion_matrix_{variant}")
    plt.close(fig)


def render_exp2_postprocessing_effect(data: dict) -> None:
    """Section 4.2.3 — raw vs. post-processed event counts per video."""
    st.header("4.2.3 Post-Processing Effect")
    st.markdown(
        "Mean number of detected rotation events per video before and after "
        "the five-stage post-processing pipeline. The dashed line marks the "
        "expected count of six rotations per competition video."
    )

    variants = [v for v in EXP2_VARIANTS if v in data]
    raw_vals = [data[v]["mean_events_per_video_raw"] for v in variants]
    pp_vals = [data[v]["mean_events_per_video_pp"] for v in variants]
    vids_6_raw = [data[v]["videos_with_6_raw"] for v in variants]
    vids_6_pp = [data[v]["videos_with_6_pp"] for v in variants]
    vids_total = data[variants[0]].get("videos_tested", 68) if variants else 68

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    x = np.arange(len(variants))
    width = 0.38

    bars_raw = ax.bar(x - width / 2, raw_vals, width, label="Raw predictions",
                      color="#c44e52")
    bars_pp = ax.bar(x + width / 2, pp_vals, width, label="After post-processing",
                     color="#4c72b0")
    ax.axhline(6, color="black", linestyle="--", linewidth=1, label="Expected (6)")

    for bar, val in zip(bars_raw, raw_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.3,
                f"{val:.1f}", ha="center", va="bottom", fontsize=9)
    for bar, val in zip(bars_pp, pp_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.3,
                f"{val:.1f}", ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels([_variant_label(v) for v in variants], rotation=15, ha="right")
    ax.set_ylabel("Mean rotation events per video")
    ax.set_title("Post-Processing Effect on Event Counts (68 test videos)")
    ax.set_ylim(0, max(raw_vals) * 1.15 if raw_vals else 1)
    ax.legend(loc="upper right")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=False)

    # Annotation table with exact-6 counts
    ann = pd.DataFrame({
        "Variant": [_variant_label(v) for v in variants],
        "Videos with 6 events (raw)": [f"{n}/{vids_total}" for n in vids_6_raw],
        "Videos with 6 events (pp)": [f"{n}/{vids_total}" for n in vids_6_pp],
    })
    st.dataframe(ann, use_container_width=True, hide_index=True)

    if st.button("💾 Export figure", key="exp2_export_pp"):
        export_figure(fig, "exp2_postprocessing_effect")
    plt.close(fig)


def render_exp2_per_position_accuracy(data: dict) -> None:
    """Section 4.2.4 — per-position classification accuracy (P1–P6)."""
    st.header("4.2.4 Per-Position Accuracy")
    st.markdown(
        "Positional classification accuracy for maneuver positions 1–6. "
        "Position 3 (the first back loop) is consistently the weakest "
        "position across all variants."
    )

    variants = [v for v in EXP2_VARIANTS if v in data]
    positions = [1, 2, 3, 4, 5, 6]
    colors = ["#8da0cb", "#66c2a5", "#fc8d62", "#e78ac3"]

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    x = np.arange(len(positions))
    width = 0.20

    for i, v in enumerate(variants):
        per_pos = data[v]["event_metrics_agg"].get("per_position_accuracy", {})
        vals = [per_pos.get(str(p), per_pos.get(p, 0.0)) for p in positions]
        ax.bar(x + (i - len(variants) / 2 + 0.5) * width, vals, width,
               label=_variant_label(v), color=colors[i % len(colors)])

    ax.set_xticks(x)
    ax.set_xticklabels([f"P{p}" for p in positions])
    ax.set_ylabel("Classification accuracy")
    ax.set_title("Per-Position Classification Accuracy")
    ax.set_ylim(0, 1.05)
    ax.axhline(1.0, color="gray", linewidth=0.5)
    ax.legend(loc="lower left", ncol=2, fontsize=8)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=False)

    if st.button("💾 Export figure", key="exp2_export_perpos"):
        export_figure(fig, "exp2_per_position_accuracy")
    plt.close(fig)


def render_exp2_interactive_report(run_dir: Path) -> None:
    """Section 4.2.5 — embed the per-video visual_report.html."""
    st.header("4.2.5 Interactive Per-Video Report")
    html_path = run_dir / "visual_report.html"
    if not html_path.exists():
        st.warning(f"visual_report.html not found in {run_dir}")
        return

    st.markdown(
        f"Source: `{html_path.name}` — per-video timelines of ground truth "
        "vs. predictions (raw and post-processed), with event markers."
    )

    col1, col2 = st.columns([1, 3])
    with col1:
        if st.button("🌐 Open in browser", key="exp2_open_html"):
            webbrowser.open(html_path.as_uri())
    with col2:
        st.caption(f"Path: `{html_path}`")

    with open(html_path, encoding="utf-8") as f:
        html_content = f.read()
    st.components.v1.html(html_content, height=900, scrolling=True)


def render_exp2_key_observations(data: dict) -> None:
    """Section 4.2.6 — key observations for the thesis discussion."""
    st.header("4.2.6 Key Observations")
    best = "GRU_pose_x" if "GRU_pose_x" in data else EXP2_VARIANTS[0]
    m = data.get(best, {})
    evt = m.get("event_metrics_agg", {})

    st.markdown(f"""
- **Best model:** {_variant_label(best)} — rotation-only F1 =
  **{m.get('rotation_only_f1_macro', 0):.3f}**, positional classification
  accuracy = **{evt.get('classification_accuracy', 0):.1%}**, correctly
  detected exactly six events in **{m.get('videos_with_6_pp', 0)}/{m.get('videos_tested', 68)}**
  test videos.
- **Pose extractor dominates:** Upgrading from pose_n to pose_x improves
  rotation-only F1 by roughly 5–6 points; the classifier choice
  (CNN1D vs. GRU) contributes at most 1 point within the same pose tier.
- **Post-processing is essential:** Raw classifier predictions produce
  11.7–17.0 rotation segments per video on average. The five-stage cleanup
  pipeline consolidates these to ~5.7–5.9 events, matching the expected
  count of six within ±0.3.
- **Position 3 (first back loop) is the weakest prediction position** for
  all variants, reflecting the visual similarity between early back-loop
  phases and the preceding turns.
- **BACK is the hardest rotation class:** Recall for BACK in the rotation-only
  confusion matrix is consistently ~0.80, while LEFT and RIGHT exceed 0.90.
""")


def page_thesis_results_exp2() -> None:
    """Render the thesis results page for Experiment 2 (rotation detection)."""
    st.title("📝 Thesis Results — Experiment 2 (Rotation Detection)")

    runs = list_rotation_runs()
    if not runs:
        st.error(
            "No rotation_detection runs with `comparison_results.json` found "
            f"under `{RESULTS_DIRS['Rotation Detection']}`.\n\n"
            "Set `SKYDIVING_BASE_DIR` to the directory containing `results/`."
        )
        return

    st.sidebar.header("Run Selection")
    run_labels = [
        f"{r['run_id']}  {status_badge(r['status'])}"
        for r in runs
    ]
    idx = st.sidebar.selectbox(
        "Rotation run",
        options=list(range(len(runs))),
        format_func=lambda i: run_labels[i],
        index=0,
    )
    selected = runs[idx]

    if selected["notes"]:
        st.sidebar.caption(f"📝 {selected['notes']}")
    if selected["duration"]:
        st.sidebar.caption(f"⏱ {format_duration(selected['duration'])}")

    section = st.sidebar.radio(
        "Section",
        [
            "4.2.1 Model Comparison",
            "4.2.2 Confusion Matrix",
            "4.2.3 Post-Processing Effect",
            "4.2.4 Per-Position Accuracy",
            "4.2.5 Interactive Report",
            "4.2.6 Key Observations",
        ],
        index=0,
    )

    if st.sidebar.button("🔄 Refresh", key="exp2_refresh"):
        st.cache_data.clear()
        st.rerun()

    st.caption(
        f"Run: `{selected['run_id']}`  ·  "
        f"Source: `{selected['run_dir']}`"
    )

    try:
        data = load_exp2_results(str(selected["run_dir"]))
    except Exception as exc:
        st.error(f"Failed to load comparison_results.json: {exc}")
        return

    if section == "4.2.1 Model Comparison":
        render_exp2_model_comparison(data)
    elif section == "4.2.2 Confusion Matrix":
        render_exp2_confusion_matrix(data)
    elif section == "4.2.3 Post-Processing Effect":
        render_exp2_postprocessing_effect(data)
    elif section == "4.2.4 Per-Position Accuracy":
        render_exp2_per_position_accuracy(data)
    elif section == "4.2.5 Interactive Report":
        render_exp2_interactive_report(selected["run_dir"])
    elif section == "4.2.6 Key Observations":
        render_exp2_key_observations(data)


# ---------------------------------------------------------------------------
# Page routing
# ---------------------------------------------------------------------------

if page == "📊 Run Overview":
    page_run_overview()
elif page == "📝 Thesis Results":
    page_thesis_results()
elif page == "📝 Thesis Results — Exp 2":
    page_thesis_results_exp2()
