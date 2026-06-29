"""Ground-truth lookup for the demo pipeline.

Resolves a video path to its ground-truth annotations (exit/canopy frames and
rotation maneuvers) when available. Ground truth only exists for the configured
sources (katar, ravenna); for any other video the lookup returns ``None`` and the
demo runs without a GT comparison.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from src.common.config import resolve_path
from src.rotation.extract_features import load_ground_truth
from src.rotation.prepare_dataset import get_rotation_sequence


@dataclass
class GroundTruth:
    """Ground-truth annotations for a single video.

    Attributes:
        video_name: Prefixed video name matched in the GT index (e.g. ``ravenna_1_1``).
        source: Source/competition name (e.g. ``ravenna``).
        exit_frame: Frame of the skydiver exit, or ``None``.
        canopy_frame: Frame of canopy/parachute deployment, or ``None``.
        maneuvers: Ordered list of ``(frame, RotationClass)`` rotation starts.
        stop_frame: Maneuver stop frame, or ``None``.
    """

    video_name: str
    source: str
    exit_frame: int | None
    canopy_frame: int | None
    maneuvers: list[tuple[int, int]] = field(default_factory=list)
    stop_frame: int | None = None


def _build_sources(cfg: dict) -> list[dict]:
    """Resolve the configured GT sources to absolute paths."""
    sources = []
    for i, src in enumerate(cfg["paths"]["sources"]):
        sources.append(
            {
                "name": src["name"],
                "ground_truth": str(resolve_path(cfg, "paths", "sources", i, "ground_truth")),
                "video_dir": str(resolve_path(cfg, "paths", "sources", i, "video_dir")),
            }
        )
    return sources


def _candidate_names(video_path: Path) -> list[str]:
    """Build candidate prefixed video names for GT lookup.

    Handles both already-prefixed stems (``ravenna_1_1``) and bare stems
    (``1_1``) inside a source-named folder (``data/videos/ravenna/1_1.mp4``).

    The video's own parent folder is the only source prefix tried; we never
    guess across *other* sources, since a bare stem like ``1_1`` exists in
    several sources and would otherwise match the wrong source's ground truth
    (e.g. a china video matching ``katar_1_1``).
    """
    stem = video_path.stem
    parent = video_path.parent.name
    candidates = [stem, f"{parent}_{stem}"]
    # De-duplicate, preserve order
    seen: set[str] = set()
    ordered: list[str] = []
    for c in candidates:
        if c not in seen:
            seen.add(c)
            ordered.append(c)
    return ordered


def lookup_ground_truth(
    cfg: dict,
    video_path: Path,
    gt_csv: Path | None = None,
) -> GroundTruth | None:
    """Look up ground truth for a video.

    Args:
        cfg: Loaded demo config dict.
        video_path: Path to the input video.
        gt_csv: Optional explicit GT CSV path. If given, only this file is searched.

    Returns:
        A ``GroundTruth`` instance if a matching row is found, otherwise ``None``.
    """
    if gt_csv is not None:
        sources = [{"name": video_path.parent.name, "ground_truth": str(gt_csv)}]
    else:
        sources = _build_sources(cfg)

    gt = load_ground_truth(sources)
    if gt.empty:
        return None

    index = {str(row["video_name"]).strip(): row for _, row in gt.iterrows()}

    for candidate in _candidate_names(video_path):
        row = index.get(candidate)
        if row is None:
            continue

        maneuvers, stop = get_rotation_sequence(row)
        exit_frame = int(row["skydiver_frame"]) if pd.notna(row.get("skydiver_frame")) else None
        canopy_frame = (
            int(row["parachute_frame"]) if pd.notna(row.get("parachute_frame")) else None
        )
        return GroundTruth(
            video_name=candidate,
            source=str(row.get("source", video_path.parent.name)),
            exit_frame=exit_frame,
            canopy_frame=canopy_frame,
            maneuvers=maneuvers,
            stop_frame=stop,
        )

    return None
