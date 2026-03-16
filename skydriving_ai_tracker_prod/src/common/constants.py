"""
Shared constants used across both experiments.
"""

from enum import IntEnum


class DetectionClass(IntEnum):
    """Object detection class IDs (YOLOv8 training order)."""
    HELICOPTER = 0
    AIRCRAFT = 1
    SKYDIVER = 2
    CANOPY = 3


DETECTION_CLASS_NAMES = {
    DetectionClass.HELICOPTER: "Helicopter",
    DetectionClass.AIRCRAFT: "Aircraft",
    DetectionClass.SKYDIVER: "Skydiver",
    DetectionClass.CANOPY: "Canopy",
}


class RotationClass(IntEnum):
    """Rotation classification labels."""
    NORMAL = 0
    LEFT = 1
    RIGHT = 2
    BACK = 3


ROTATION_CLASS_NAMES = {
    RotationClass.NORMAL: "NORMAL",
    RotationClass.LEFT: "LEFT",
    RotationClass.RIGHT: "RIGHT",
    RotationClass.BACK: "BACK",
}

# Feature vector dimensions
N_KEYPOINTS = 17          # COCO keypoints
N_FEATURES_PER_FRAME = 57 # 34 (pos) + 17 (conf) + 1 (velocity) + 5 (engineered)
