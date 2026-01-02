#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Rotations-Erkennung für Skydiving Videos - Binäre Klassifikation

Unterscheidet nur: NORMAL (stabil) vs ROTATING (Manöver aktiv)

Implementierte Ansätze:
1. Referenz-Pose Vergleich
2. Winkel-Stabilität (Varianz im Zeitfenster)
3. Winkeländerungs-Geschwindigkeit
4. Keypoint-Geschwindigkeit
5. Bounding Box Aspect Ratio
6. Kombiniert (Ensemble)

Autor: Thomas Gaube
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Dict
from collections import deque
from abc import ABC, abstractmethod


@dataclass
class RotationEvent:
    """Ein erkanntes Rotations-Event (Manöver)"""
    start_frame: int
    end_frame: int
    confidence: float
    details: dict = field(default_factory=dict)
    
    @property
    def duration_frames(self) -> int:
        return self.end_frame - self.start_frame
    
    def to_dict(self) -> dict:
        return {
            'start_frame': int(self.start_frame),
            'end_frame': int(self.end_frame),
            'duration_frames': int(self.duration_frames),
            'confidence': float(self.confidence),
            'details': {k: float(v) if isinstance(v, (np.floating, float)) else v 
                       for k, v in self.details.items()}
        }


class FeatureExtractor:
    """Extrahiert Features aus Keypoints und Bounding Boxes"""
    
    # COCO Keypoint Indizes
    NOSE = 0
    L_SHOULDER, R_SHOULDER = 5, 6
    L_HIP, R_HIP = 11, 12
    
    @staticmethod
    def normalize_angle(angle: float) -> float:
        """Normalisiert Winkel auf -180 bis 180"""
        while angle > 180:
            angle -= 360
        while angle < -180:
            angle += 360
        return angle
    
    @classmethod
    def get_shoulder_angle(cls, keypoints: np.ndarray, 
                           confidences: np.ndarray,
                           min_conf: float = 0.3) -> Optional[float]:
        """Schulterwinkel (0° = horizontal)"""
        if (confidences[cls.L_SHOULDER] < min_conf or 
            confidences[cls.R_SHOULDER] < min_conf):
            return None
        
        l = keypoints[cls.L_SHOULDER]
        r = keypoints[cls.R_SHOULDER]
        
        dx = r[0] - l[0]
        dy = r[1] - l[1]
        
        return cls.normalize_angle(np.degrees(np.arctan2(dy, dx)))
    
    @classmethod
    def get_body_tilt(cls, keypoints: np.ndarray,
                      confidences: np.ndarray,
                      min_conf: float = 0.3) -> Optional[float]:
        """Body Tilt (90° = Bauchlage)"""
        required = [cls.L_SHOULDER, cls.R_SHOULDER, cls.L_HIP, cls.R_HIP]
        if any(confidences[i] < min_conf for i in required):
            return None
        
        shoulder_mid = (keypoints[cls.L_SHOULDER] + keypoints[cls.R_SHOULDER]) / 2
        hip_mid = (keypoints[cls.L_HIP] + keypoints[cls.R_HIP]) / 2
        
        dx = hip_mid[0] - shoulder_mid[0]
        dy = hip_mid[1] - shoulder_mid[1]
        
        return cls.normalize_angle(np.degrees(np.arctan2(dy, dx)))
    
    @classmethod
    def get_head_hip_distance(cls, keypoints: np.ndarray,
                               confidences: np.ndarray,
                               min_conf: float = 0.3) -> Optional[float]:
        """Vertikale Distanz Kopf zu Hüfte"""
        if confidences[cls.NOSE] < min_conf:
            return None
        if confidences[cls.L_HIP] < min_conf or confidences[cls.R_HIP] < min_conf:
            return None
        
        hip_mid_y = (keypoints[cls.L_HIP][1] + keypoints[cls.R_HIP][1]) / 2
        return keypoints[cls.NOSE][1] - hip_mid_y
    
    @classmethod
    def get_keypoint_velocity(cls, keypoints_current: np.ndarray,
                               keypoints_prev: np.ndarray,
                               confidences_current: np.ndarray,
                               confidences_prev: np.ndarray,
                               min_conf: float = 0.3) -> float:
        """Durchschnittliche Keypoint-Geschwindigkeit"""
        velocities = []
        
        for i in range(len(keypoints_current)):
            if confidences_current[i] >= min_conf and confidences_prev[i] >= min_conf:
                dx = keypoints_current[i][0] - keypoints_prev[i][0]
                dy = keypoints_current[i][1] - keypoints_prev[i][1]
                v = np.sqrt(dx**2 + dy**2)
                velocities.append(v)
        
        return np.mean(velocities) if velocities else 0.0
    
    @staticmethod
    def get_bbox_aspect_ratio(bbox: np.ndarray) -> float:
        """Aspect Ratio der Bounding Box (width/height)"""
        x1, y1, x2, y2 = bbox
        width = x2 - x1
        height = y2 - y1
        
        if height < 1:
            return 1.0
        return width / height
    
    @classmethod
    def extract_all(cls, keypoints: Optional[np.ndarray],
                    confidences: Optional[np.ndarray],
                    bbox: Optional[np.ndarray] = None,
                    keypoints_prev: Optional[np.ndarray] = None,
                    confidences_prev: Optional[np.ndarray] = None,
                    min_conf: float = 0.3) -> dict:
        """Extrahiert alle Features"""
        features = {
            'shoulder_angle': None,
            'body_tilt': None,
            'head_hip_dist': None,
            'keypoint_velocity': 0.0,
            'bbox_aspect_ratio': None,
            'has_keypoints': False
        }
        
        if keypoints is not None and confidences is not None:
            features['has_keypoints'] = True
            features['shoulder_angle'] = cls.get_shoulder_angle(keypoints, confidences, min_conf)
            features['body_tilt'] = cls.get_body_tilt(keypoints, confidences, min_conf)
            features['head_hip_dist'] = cls.get_head_hip_distance(keypoints, confidences, min_conf)
            
            if keypoints_prev is not None and confidences_prev is not None:
                features['keypoint_velocity'] = cls.get_keypoint_velocity(
                    keypoints, keypoints_prev, confidences, confidences_prev, min_conf
                )
        
        if bbox is not None:
            features['bbox_aspect_ratio'] = cls.get_bbox_aspect_ratio(bbox)
        
        return features


# ============================================================================
# BASIS-KLASSE
# ============================================================================

class BaseRotationDetector(ABC):
    """Abstrakte Basisklasse für Rotations-Detektoren"""
    
    def __init__(self, name: str,
                 min_rotation_frames: int = 8,
                 min_stable_frames: int = 5):
        self.name = name
        self.min_rotation_frames = min_rotation_frames
        self.min_stable_frames = min_stable_frames
        
        # State
        self.is_rotating = False
        self.rotation_start_frame = None
        self.frames_in_state = 0
        
        # Results
        self.detected_events: List[RotationEvent] = []
        self.rotation_signal: List[float] = []  # Für Visualisierung
    
    def reset(self):
        self.is_rotating = False
        self.rotation_start_frame = None
        self.frames_in_state = 0
        self.detected_events = []
        self.rotation_signal = []
    
    @abstractmethod
    def compute_rotation_score(self, features: dict, frame_id: int) -> float:
        """
        Berechnet Rotations-Score (0-1).
        Muss von Subklassen implementiert werden.
        """
        pass
    
    @abstractmethod
    def get_threshold(self) -> float:
        """Threshold ab dem Rotation erkannt wird"""
        pass
    
    def process_frame(self, features: dict, frame_id: int) -> Optional[RotationEvent]:
        """Verarbeitet einen Frame und gibt Event zurück wenn eines endet"""
        
        score = self.compute_rotation_score(features, frame_id)
        self.rotation_signal.append(score)
        
        is_rotating_now = score > self.get_threshold()
        completed_event = None
        
        if not self.is_rotating:
            # Aktuell NORMAL
            if is_rotating_now:
                self.frames_in_state += 1
                if self.frames_in_state >= self.min_rotation_frames:
                    # Rotation beginnt!
                    self.is_rotating = True
                    self.rotation_start_frame = frame_id - self.min_rotation_frames
                    self.frames_in_state = 0
            else:
                self.frames_in_state = 0
        else:
            # Aktuell ROTATING
            if not is_rotating_now:
                self.frames_in_state += 1
                if self.frames_in_state >= self.min_stable_frames:
                    # Rotation endet!
                    completed_event = RotationEvent(
                        start_frame=self.rotation_start_frame,
                        end_frame=frame_id - self.min_stable_frames,
                        confidence=np.mean(self.rotation_signal[-50:]) if len(self.rotation_signal) >= 50 else 0.5,
                        details={'detector': self.name}
                    )
                    self.detected_events.append(completed_event)
                    
                    self.is_rotating = False
                    self.rotation_start_frame = None
                    self.frames_in_state = 0
            else:
                self.frames_in_state = 0
        
        return completed_event
    
    def get_state(self) -> dict:
        return {
            'is_rotating': self.is_rotating,
            'score': self.rotation_signal[-1] if self.rotation_signal else 0,
            'threshold': self.get_threshold(),
            'events_found': len(self.detected_events)
        }
    
    def get_summary(self) -> dict:
        return {
            'detector': self.name,
            'total_events': len(self.detected_events),
            'events': [e.to_dict() for e in self.detected_events]
        }


# ============================================================================
# DETEKTOR 1: Referenz-Pose Vergleich
# ============================================================================

class Detector_ReferencePose(BaseRotationDetector):
    """
    Vergleicht aktuelle Pose mit "Normalposition" (Bauchlage).
    
    Referenz: shoulder_angle ≈ 0°, body_tilt ≈ 90°
    """
    
    def __init__(self, 
                 ref_shoulder: float = 0.0,
                 ref_tilt: float = 90.0,
                 threshold: float = 0.4):
        super().__init__("ReferencePose")
        self.ref_shoulder = ref_shoulder
        self.ref_tilt = ref_tilt
        self.threshold = threshold
    
    def compute_rotation_score(self, features: dict, frame_id: int) -> float:
        shoulder = features.get('shoulder_angle')
        tilt = features.get('body_tilt')
        
        if shoulder is None and tilt is None:
            return 0.0
        
        score = 0.0
        count = 0
        
        if shoulder is not None:
            # Abweichung von Referenz (0° = horizontal)
            diff = abs(FeatureExtractor.normalize_angle(shoulder - self.ref_shoulder))
            # Normalisiere auf 0-1 (90° Abweichung = 1.0)
            score += min(diff / 90.0, 1.0)
            count += 1
        
        if tilt is not None:
            # Abweichung von Referenz (90° = Bauchlage)
            diff = abs(FeatureExtractor.normalize_angle(tilt - self.ref_tilt))
            score += min(diff / 90.0, 1.0)
            count += 1
        
        return score / count if count > 0 else 0.0
    
    def get_threshold(self) -> float:
        return self.threshold


# ============================================================================
# DETEKTOR 2: Winkel-Stabilität (Varianz)
# ============================================================================

class Detector_AngleVariance(BaseRotationDetector):
    """
    Misst Varianz der Winkel über Zeitfenster.
    Hohe Varianz = Rotation.
    """
    
    def __init__(self,
                 window_size: int = 15,
                 threshold: float = 0.3):
        super().__init__("AngleVariance")
        self.window_size = window_size
        self.threshold = threshold
        
        self.shoulder_buffer = deque(maxlen=window_size)
        self.tilt_buffer = deque(maxlen=window_size)
    
    def reset(self):
        super().reset()
        self.shoulder_buffer.clear()
        self.tilt_buffer.clear()
    
    def compute_rotation_score(self, features: dict, frame_id: int) -> float:
        shoulder = features.get('shoulder_angle')
        tilt = features.get('body_tilt')
        
        if shoulder is not None:
            self.shoulder_buffer.append(shoulder)
        if tilt is not None:
            self.tilt_buffer.append(tilt)
        
        if len(self.shoulder_buffer) < 5 and len(self.tilt_buffer) < 5:
            return 0.0
        
        # Berechne Varianz (mit zirkulärer Korrektur für Winkel)
        score = 0.0
        count = 0
        
        if len(self.shoulder_buffer) >= 5:
            # Für Winkel: Varianz über sin/cos berechnen
            angles_rad = np.radians(list(self.shoulder_buffer))
            var_sin = np.var(np.sin(angles_rad))
            var_cos = np.var(np.cos(angles_rad))
            shoulder_var = var_sin + var_cos  # Max ~2 bei maximaler Streuung
            score += min(shoulder_var / 0.5, 1.0)  # Normalisiere
            count += 1
        
        if len(self.tilt_buffer) >= 5:
            angles_rad = np.radians(list(self.tilt_buffer))
            var_sin = np.var(np.sin(angles_rad))
            var_cos = np.var(np.cos(angles_rad))
            tilt_var = var_sin + var_cos
            score += min(tilt_var / 0.5, 1.0)
            count += 1
        
        return score / count if count > 0 else 0.0
    
    def get_threshold(self) -> float:
        return self.threshold


# ============================================================================
# DETEKTOR 3: Winkeländerungs-Geschwindigkeit
# ============================================================================

class Detector_AngleVelocity(BaseRotationDetector):
    """
    Misst wie schnell sich Winkel ändern.
    Schnelle Änderung = Rotation.
    """
    
    def __init__(self,
                 threshold: float = 0.3,
                 smoothing: int = 3):
        super().__init__("AngleVelocity")
        self.threshold = threshold
        self.smoothing = smoothing
        
        self.prev_shoulder = None
        self.prev_tilt = None
        self.velocity_buffer = deque(maxlen=smoothing)
    
    def reset(self):
        super().reset()
        self.prev_shoulder = None
        self.prev_tilt = None
        self.velocity_buffer.clear()
    
    def compute_rotation_score(self, features: dict, frame_id: int) -> float:
        shoulder = features.get('shoulder_angle')
        tilt = features.get('body_tilt')
        
        velocities = []
        
        if shoulder is not None and self.prev_shoulder is not None:
            delta = abs(FeatureExtractor.normalize_angle(shoulder - self.prev_shoulder))
            velocities.append(delta)
        
        if tilt is not None and self.prev_tilt is not None:
            delta = abs(FeatureExtractor.normalize_angle(tilt - self.prev_tilt))
            velocities.append(delta)
        
        self.prev_shoulder = shoulder
        self.prev_tilt = tilt
        
        if not velocities:
            return 0.0
        
        # Max velocity, normalisiert (30°/frame = 1.0)
        max_vel = max(velocities)
        score = min(max_vel / 30.0, 1.0)
        
        # Glätten
        self.velocity_buffer.append(score)
        return np.mean(self.velocity_buffer)
    
    def get_threshold(self) -> float:
        return self.threshold


# ============================================================================
# DETEKTOR 4: Keypoint-Geschwindigkeit
# ============================================================================

class Detector_KeypointVelocity(BaseRotationDetector):
    """
    Misst durchschnittliche Bewegung aller Keypoints.
    Hohe Bewegung = Rotation.
    """
    
    def __init__(self,
                 threshold: float = 0.3,
                 smoothing: int = 5):
        super().__init__("KeypointVelocity")
        self.threshold = threshold
        self.smoothing = smoothing
        
        self.velocity_buffer = deque(maxlen=smoothing)
        self.bbox_size_buffer = deque(maxlen=30)  # Für Normalisierung
    
    def reset(self):
        super().reset()
        self.velocity_buffer.clear()
        self.bbox_size_buffer.clear()
    
    def compute_rotation_score(self, features: dict, frame_id: int) -> float:
        velocity = features.get('keypoint_velocity', 0)
        aspect_ratio = features.get('bbox_aspect_ratio')
        
        # Normalisiere velocity durch durchschnittliche Box-Größe
        # (um Zoom-Effekte zu kompensieren)
        if aspect_ratio is not None:
            self.bbox_size_buffer.append(aspect_ratio)
        
        # Velocity normalisieren (50 pixel/frame = 1.0 bei normaler Größe)
        normalized_velocity = velocity / 50.0
        
        self.velocity_buffer.append(min(normalized_velocity, 1.0))
        
        return np.mean(self.velocity_buffer) if self.velocity_buffer else 0.0
    
    def get_threshold(self) -> float:
        return self.threshold


# ============================================================================
# DETEKTOR 5: Bounding Box Aspect Ratio
# ============================================================================

class Detector_BBoxAspectRatio(BaseRotationDetector):
    """
    Misst Änderung der Bounding Box Aspect Ratio.
    Starke Änderung = Rotation.
    
    Braucht KEINE Pose-Erkennung!
    """
    
    def __init__(self,
                 threshold: float = 0.25,
                 window_size: int = 10):
        super().__init__("BBoxAspectRatio")
        self.threshold = threshold
        self.window_size = window_size
        
        self.ratio_buffer = deque(maxlen=window_size)
    
    def reset(self):
        super().reset()
        self.ratio_buffer.clear()
    
    def compute_rotation_score(self, features: dict, frame_id: int) -> float:
        ratio = features.get('bbox_aspect_ratio')
        
        if ratio is None:
            return 0.0
        
        self.ratio_buffer.append(ratio)
        
        if len(self.ratio_buffer) < 3:
            return 0.0
        
        # Varianz der Aspect Ratio
        variance = np.var(list(self.ratio_buffer))
        
        # Normalisiere (Varianz von 0.1 = starke Änderung)
        score = min(variance / 0.1, 1.0)
        
        return score
    
    def get_threshold(self) -> float:
        return self.threshold


# ============================================================================
# DETEKTOR 6: Kombiniert (Ensemble)
# ============================================================================

class Detector_Combined(BaseRotationDetector):
    """
    Kombiniert alle Signale mit Gewichtung.
    Robuster als einzelne Detektoren.
    """
    
    def __init__(self,
                 threshold: float = 0.35,
                 weights: Optional[Dict[str, float]] = None):
        super().__init__("Combined")
        self.threshold = threshold
        
        # Default-Gewichte
        self.weights = weights or {
            'reference_pose': 0.15,
            'angle_variance': 0.25,
            'angle_velocity': 0.25,
            'keypoint_velocity': 0.20,
            'bbox_aspect_ratio': 0.15
        }
        
        # Sub-Detektoren (nur für Score-Berechnung)
        self.ref_detector = Detector_ReferencePose()
        self.var_detector = Detector_AngleVariance()
        self.vel_detector = Detector_AngleVelocity()
        self.kp_detector = Detector_KeypointVelocity()
        self.bbox_detector = Detector_BBoxAspectRatio()
    
    def reset(self):
        super().reset()
        self.ref_detector.reset()
        self.var_detector.reset()
        self.vel_detector.reset()
        self.kp_detector.reset()
        self.bbox_detector.reset()
    
    def compute_rotation_score(self, features: dict, frame_id: int) -> float:
        scores = {}
        
        scores['reference_pose'] = self.ref_detector.compute_rotation_score(features, frame_id)
        scores['angle_variance'] = self.var_detector.compute_rotation_score(features, frame_id)
        scores['angle_velocity'] = self.vel_detector.compute_rotation_score(features, frame_id)
        scores['keypoint_velocity'] = self.kp_detector.compute_rotation_score(features, frame_id)
        scores['bbox_aspect_ratio'] = self.bbox_detector.compute_rotation_score(features, frame_id)
        
        # Gewichtete Summe
        total = 0.0
        weight_sum = 0.0
        
        for key, weight in self.weights.items():
            if key in scores:
                total += scores[key] * weight
                weight_sum += weight
        
        return total / weight_sum if weight_sum > 0 else 0.0
    
    def get_threshold(self) -> float:
        return self.threshold


# ============================================================================
# FACTORY
# ============================================================================

def get_all_rotation_detectors() -> List[BaseRotationDetector]:
    """Erstellt alle Detektor-Varianten"""
    return [
        Detector_ReferencePose(),
        Detector_AngleVariance(),
        Detector_AngleVelocity(),
        Detector_KeypointVelocity(),
        Detector_BBoxAspectRatio(),
        Detector_Combined()
    ]


def create_detector(name: str, **kwargs) -> BaseRotationDetector:
    """Factory-Funktion für einzelnen Detektor"""
    detectors = {
        'ReferencePose': Detector_ReferencePose,
        'AngleVariance': Detector_AngleVariance,
        'AngleVelocity': Detector_AngleVelocity,
        'KeypointVelocity': Detector_KeypointVelocity,
        'BBoxAspectRatio': Detector_BBoxAspectRatio,
        'Combined': Detector_Combined
    }
    
    if name not in detectors:
        raise ValueError(f"Unknown detector: {name}")
    
    return detectors[name](**kwargs)