"""
Rotation detection models for Experiment 2.

Three approaches:
  1. AlgorithmicDetector: Threshold on keypoint velocity (binary only)
  2. CNN1D: Temporal convolutions on feature windows
  3. GRUClassifier: Bidirectional GRU on feature sequences
"""

import numpy as np
import torch
import torch.nn as nn

from src.common.constants import N_FEATURES_PER_FRAME


# ============================================================================
# 1. ALGORITHMIC BASELINE
# ============================================================================

class AlgorithmicDetector:
    """Binary rotation detection via keypoint velocity threshold.

    Cannot distinguish L/R/B — only NORMAL vs. ROTATING.
    For fair comparison with learned models, outputs binary predictions
    where all rotation types are collapsed to a single class.
    """

    # Velocity feature index in 57D vector: 34 kp_pos + 17 conf + [velocity] + 5 engineered
    VELOCITY_IDX = 51

    def __init__(
        self,
        velocity_threshold: float = 0.15,
        min_rotation_frames: int = 8,
        smoothing: int = 5,
    ) -> None:
        self.velocity_threshold = velocity_threshold
        self.min_rotation_frames = min_rotation_frames
        self.smoothing = smoothing

    def predict_video(self, features: np.ndarray, has_pose: np.ndarray) -> np.ndarray:
        """Predict per-frame binary labels for a full video.

        Args:
            features: (N, 57) per-frame feature vectors.
            has_pose: (N,) boolean mask indicating valid pose frames.

        Returns:
            (N,) array with 0=NORMAL, 1=ROTATING.
        """
        n_frames = len(features)
        velocity = features[:, self.VELOCITY_IDX].copy()

        # Smooth velocity signal
        if self.smoothing > 1:
            kernel = np.ones(self.smoothing) / self.smoothing
            velocity = np.convolve(velocity, kernel, mode="same")

        # Threshold + mask frames without pose
        is_rotating = (velocity > self.velocity_threshold) & has_pose

        # Minimum duration filter
        labels = np.zeros(n_frames, dtype=np.int64)
        in_rotation = False
        start = 0

        for i in range(n_frames):
            if is_rotating[i] and not in_rotation:
                in_rotation = True
                start = i
            elif not is_rotating[i] and in_rotation:
                if (i - start) >= self.min_rotation_frames:
                    labels[start:i] = 1
                in_rotation = False

        # Handle rotation extending to end of video
        if in_rotation and (n_frames - start) >= self.min_rotation_frames:
            labels[start:n_frames] = 1

        return labels

    def predict_windows(self, X: np.ndarray) -> np.ndarray:
        """Predict window labels (binary: 0=NORMAL, 1=ROTATING).

        Args:
            X: (n_windows, window_size, 57) feature windows.

        Returns:
            (n_windows,) binary predictions.
        """
        mean_vel = X[:, :, self.VELOCITY_IDX].mean(axis=1)
        return (mean_vel > self.velocity_threshold).astype(np.int64)


# ============================================================================
# 2. CNN 1D
# ============================================================================

class CNN1D(nn.Module):
    """1D convolutional model for rotation classification.

    Captures local temporal patterns in keypoint sequences.
    Input: (batch, seq_len, features) → Output: (batch, n_classes)
    """

    def __init__(
        self,
        input_dim: int = N_FEATURES_PER_FRAME,
        n_classes: int = 4,
        filters: list[int] | None = None,
        kernel_size: int = 5,
    ) -> None:
        super().__init__()
        filters = filters or [32, 64]

        layers: list[nn.Module] = []
        in_channels = input_dim
        for f in filters:
            layers.extend([
                nn.Conv1d(in_channels, f, kernel_size, padding=kernel_size // 2),
                nn.BatchNorm1d(f),
                nn.ReLU(),
                nn.Dropout(0.2),
            ])
            in_channels = f

        self.conv = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Sequential(
            nn.Linear(filters[-1], 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 1)   # (batch, features, seq_len)
        x = self.conv(x)
        x = self.pool(x)
        x = x.squeeze(-1)        # (batch, filters[-1])
        return self.classifier(x)


# ============================================================================
# 3. GRU
# ============================================================================

class GRUClassifier(nn.Module):
    """Bidirectional GRU for rotation classification.

    Captures sequential dependencies in keypoint time series.
    Input: (batch, seq_len, features) → Output: (batch, n_classes)
    """

    def __init__(
        self,
        input_dim: int = N_FEATURES_PER_FRAME,
        n_classes: int = 4,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True,
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 2, 32),  # *2 for bidirectional
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)      # (batch, seq_len, hidden*2)
        out = out[:, -1, :]        # last timestep
        return self.classifier(out)


# ============================================================================
# FACTORY
# ============================================================================

def create_model(
    method_cfg: dict,
    input_dim: int = N_FEATURES_PER_FRAME,
    n_classes: int = 4,
) -> AlgorithmicDetector | CNN1D | GRUClassifier:
    """Create a rotation detection model from config dict.

    Args:
        method_cfg: Method config from experiment2.yaml (must have 'type' key).
        input_dim: Feature vector dimension per frame.
        n_classes: Number of output classes.

    Returns:
        Instantiated model.

    Raises:
        ValueError: If method_cfg['type'] is unknown.
    """
    mtype = method_cfg["type"]

    if mtype == "algorithmic":
        return AlgorithmicDetector()

    if mtype == "cnn_1d":
        return CNN1D(
            input_dim=input_dim,
            n_classes=n_classes,
            filters=method_cfg.get("filters", [32, 64]),
            kernel_size=method_cfg.get("kernel_size", 5),
        )

    if mtype == "gru":
        return GRUClassifier(
            input_dim=input_dim,
            n_classes=n_classes,
            hidden_size=method_cfg.get("hidden_size", 64),
            num_layers=method_cfg.get("num_layers", 2),
            dropout=method_cfg.get("dropout", 0.3),
        )

    raise ValueError(f"Unknown model type: {mtype}")
