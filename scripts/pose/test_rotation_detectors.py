#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Vergleichstest: Alle Rotations-Detektoren mit Crop-Pipeline

Pipeline:
1. Dein trainiertes YOLO → Skydiver Bounding Box
2. Crop mit Padding
3. YOLO Pose auf Crop → Keypoints
4. Alle 6 Detektoren parallel

Output:
- Video mit Visualisierung aller Detektoren
- Vergleichstabelle
- JSON mit Details
"""

from ultralytics import YOLO
from tkinter import Tk, filedialog
from pathlib import Path
import cv2
import numpy as np
from datetime import datetime
import json
from typing import Optional, Tuple, List

from rotation_detection import (
    get_all_rotation_detectors,
    FeatureExtractor,
    BaseRotationDetector
)


# Klassen-ID für Skydiver (aus deinem trainierten Modell)
CLASS_SKYDIVER = 2

# Farben für Detektoren
DETECTOR_COLORS = {
    "ReferencePose": (255, 150, 150),
    "AngleVariance": (150, 255, 150),
    "AngleVelocity": (150, 150, 255),
    "KeypointVelocity": (255, 255, 150),
    "BBoxAspectRatio": (255, 150, 255),
    "Combined": (150, 255, 255)
}


def find_skydiver_box(det_results, min_conf: float = 0.5) -> Optional[np.ndarray]:
    """Findet Skydiver Bounding Box mit höchster Confidence"""
    if det_results[0].boxes is None or len(det_results[0].boxes) == 0:
        return None
    
    boxes = det_results[0].boxes.xyxy.cpu().numpy()
    classes = det_results[0].boxes.cls.cpu().numpy().astype(int)
    confs = det_results[0].boxes.conf.cpu().numpy()
    
    # Finde Skydiver
    skydiver_mask = (classes == CLASS_SKYDIVER) & (confs >= min_conf)
    
    if not np.any(skydiver_mask):
        return None
    
    # Beste Confidence
    skydiver_indices = np.where(skydiver_mask)[0]
    best_idx = skydiver_indices[np.argmax(confs[skydiver_mask])]
    
    return boxes[best_idx]


def crop_with_padding(frame: np.ndarray, bbox: np.ndarray, 
                      padding: float = 0.2) -> Tuple[np.ndarray, Tuple[int, int]]:
    """Crop mit Padding, gibt Crop und Offset zurück"""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = map(int, bbox)
    
    box_w = x2 - x1
    box_h = y2 - y1
    
    pad_x = int(box_w * padding)
    pad_y = int(box_h * padding)
    
    crop_x1 = max(0, x1 - pad_x)
    crop_y1 = max(0, y1 - pad_y)
    crop_x2 = min(w, x2 + pad_x)
    crop_y2 = min(h, y2 + pad_y)
    
    crop = frame[crop_y1:crop_y2, crop_x1:crop_x2]
    offset = (crop_x1, crop_y1)
    
    return crop, offset


def extract_keypoints_from_crop(pose_results, offset: Tuple[int, int]) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Extrahiert Keypoints aus Pose-Ergebnis und transformiert zurück"""
    if pose_results[0].keypoints is None or len(pose_results[0].keypoints) == 0:
        return None, None
    
    kp_data = pose_results[0].keypoints[0]
    if kp_data.xy is None or len(kp_data.xy) == 0:
        return None, None
    
    keypoints = kp_data.xy[0].cpu().numpy()
    confidences = kp_data.conf[0].cpu().numpy() if kp_data.conf is not None else np.ones(17)
    
    # Offset addieren (zurück zu Original-Koordinaten)
    keypoints = keypoints + np.array(offset)
    
    return keypoints, confidences


def draw_skeleton(frame: np.ndarray, keypoints: np.ndarray, 
                  confidences: np.ndarray, color=(0, 255, 0), min_conf=0.3):
    """Zeichnet Skelett auf Frame"""
    SKELETON = [
        (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
        (5, 11), (6, 12), (11, 12),
        (11, 13), (13, 15), (12, 14), (14, 16)
    ]
    
    for i, (kp, conf) in enumerate(zip(keypoints, confidences)):
        if conf >= min_conf:
            x, y = int(kp[0]), int(kp[1])
            cv2.circle(frame, (x, y), 4, color, -1)
    
    for (start, end) in SKELETON:
        if confidences[start] >= min_conf and confidences[end] >= min_conf:
            pt1 = (int(keypoints[start][0]), int(keypoints[start][1]))
            pt2 = (int(keypoints[end][0]), int(keypoints[end][1]))
            cv2.line(frame, pt1, pt2, color, 2)


def draw_detector_panel(frame: np.ndarray, detectors: List[BaseRotationDetector], 
                        x: int, y: int, width: int = 280):
    """Zeichnet Status aller Detektoren"""
    height = 30 + len(detectors) * 50
    
    # Hintergrund
    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x + width, y + height), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
    
    # Titel
    cv2.putText(frame, "ROTATION DETECTORS", (x + 10, y + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    y_pos = y + 45
    
    for detector in detectors:
        state = detector.get_state()
        color = DETECTOR_COLORS.get(detector.name, (200, 200, 200))
        
        # Name
        cv2.putText(frame, detector.name[:12], (x + 10, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
        
        # Score Bar
        score = state['score']
        threshold = state['threshold']
        bar_x = x + 120
        bar_width = 100
        bar_height = 12
        
        # Hintergrund
        cv2.rectangle(frame, (bar_x, y_pos - 10), 
                      (bar_x + bar_width, y_pos - 10 + bar_height),
                      (50, 50, 50), -1)
        
        # Threshold-Linie
        thresh_x = bar_x + int(threshold * bar_width)
        cv2.line(frame, (thresh_x, y_pos - 12), (thresh_x, y_pos + 4), (255, 255, 255), 1)
        
        # Score
        score_width = int(score * bar_width)
        bar_color = (0, 255, 0) if score < threshold else (0, 0, 255)
        cv2.rectangle(frame, (bar_x, y_pos - 10),
                      (bar_x + score_width, y_pos - 10 + bar_height),
                      bar_color, -1)
        
        # Status
        status = "ROT" if state['is_rotating'] else "NORM"
        status_color = (0, 0, 255) if state['is_rotating'] else (0, 255, 0)
        cv2.putText(frame, status, (x + 230, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, status_color, 1)
        
        # Events
        cv2.putText(frame, f"({state['events_found']})", (x + 260, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (150, 150, 150), 1)
        
        y_pos += 50


def draw_signal_graph(frame: np.ndarray, detectors: List[BaseRotationDetector],
                      x: int, y: int, width: int, height: int, 
                      window: int = 200):
    """Zeichnet Signalverlauf der letzten N Frames"""
    # Hintergrund
    cv2.rectangle(frame, (x, y), (x + width, y + height), (30, 30, 30), -1)
    cv2.rectangle(frame, (x, y), (x + width, y + height), (100, 100, 100), 1)
    
    # Titel
    cv2.putText(frame, "Signal History", (x + 5, y + 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
    
    graph_y = y + 25
    graph_h = height - 30
    
    for detector in detectors:
        signal = detector.rotation_signal[-window:] if detector.rotation_signal else []
        if len(signal) < 2:
            continue
        
        color = DETECTOR_COLORS.get(detector.name, (200, 200, 200))
        
        # Signal zeichnen
        points = []
        for i, val in enumerate(signal):
            px = x + int(i / window * width)
            py = graph_y + graph_h - int(val * graph_h)
            points.append((px, py))
        
        for i in range(1, len(points)):
            cv2.line(frame, points[i-1], points[i], color, 1)
    
    # Threshold-Linie (für Combined)
    combined = next((d for d in detectors if d.name == "Combined"), None)
    if combined:
        thresh_y = graph_y + graph_h - int(combined.get_threshold() * graph_h)
        cv2.line(frame, (x, thresh_y), (x + width, thresh_y), (255, 255, 255), 1)


def draw_timeline(frame: np.ndarray, detectors: List[BaseRotationDetector],
                  current_frame: int, total_frames: int):
    """Zeichnet Timeline mit Events aller Detektoren"""
    h, w = frame.shape[:2]
    
    timeline_y = h - 20 - len(detectors) * 12
    margin = 50
    timeline_w = w - 2 * margin
    
    # Hintergrund
    cv2.rectangle(frame, (margin - 5, timeline_y - 20),
                  (margin + timeline_w + 5, h - 5),
                  (20, 20, 20), -1)
    
    for i, detector in enumerate(detectors):
        y = timeline_y + i * 12
        color = DETECTOR_COLORS.get(detector.name, (150, 150, 150))
        
        # Hintergrund-Linie
        cv2.rectangle(frame, (margin, y), (margin + timeline_w, y + 8),
                      (40, 40, 40), -1)
        
        # Events markieren
        for event in detector.detected_events:
            start_x = margin + int(event.start_frame / total_frames * timeline_w)
            end_x = margin + int(event.end_frame / total_frames * timeline_w)
            cv2.rectangle(frame, (start_x, y + 1), (end_x, y + 7), color, -1)
    
    # Aktuelle Position
    current_x = margin + int(current_frame / total_frames * timeline_w)
    cv2.line(frame, (current_x, timeline_y - 5), (current_x, h - 10), (255, 255, 255), 2)


def main():
    # Video auswählen
    print("Wähle ein Video aus...")
    root = Tk()
    root.withdraw()
    video_path = filedialog.askopenfilename(
        title="Video auswählen",
        filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv"), ("All files", "*.*")]
    )
    root.destroy()
    
    if not video_path:
        print("❌ Kein Video ausgewählt!")
        return
    
    video_path = Path(video_path)
    video_name = video_path.stem
    print(f"✅ Video: {video_name}")
    
    # Modelle laden
    print("\n📦 Lade Modelle...")
    
    # Dein trainiertes YOLO für Skydiver-Detection
    print("Wähle dein trainiertes YOLO-Modell aus (best.pt)...")
    root = Tk()
    root.withdraw()
    detection_model_path = filedialog.askopenfilename(
        title="YOLO Detection Modell auswählen (best.pt)",
        filetypes=[
            ("PyTorch weights", "*.pt"),
            ("All files", "*.*")
        ],
        initialdir="runs"
    )
    root.destroy()
    
    if not detection_model_path:
        print("❌ Kein Modell ausgewählt!")
        return
    
    detection_model_path = Path(detection_model_path)
    print(f"   Detection: {detection_model_path}")
    detection_model = YOLO(str(detection_model_path))
    
    # YOLO Pose für Keypoints
    print("   Pose: yolo11x-pose.pt")
    pose_model = YOLO('yolo11x-pose.pt')
    
    # Detektoren erstellen
    print("📦 Erstelle Detektoren...")
    detectors = get_all_rotation_detectors()
    print(f"   {len(detectors)} Detektoren: {[d.name for d in detectors]}")
    
    # Output-Ordner
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path("results") / f"rotation_comparison_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Video öffnen
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"\n📹 Video Info:")
    print(f"   Resolution: {width}x{height} @ {fps:.2f} FPS")
    print(f"   Frames: {total_frames} ({total_frames/fps:.1f}s)")
    
    # Video Writer
    output_video_path = output_dir / f"{video_name}_rotation_comparison.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(output_video_path), fourcc, fps, (width, height))
    
    print(f"\n🚀 Analyse mit Crop-Pipeline läuft...")
    
    # State
    prev_keypoints = None
    prev_confidences = None
    frames_with_skydiver = 0
    frames_with_pose = 0
    
    frame_id = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        features = {
            'shoulder_angle': None,
            'body_tilt': None,
            'head_hip_dist': None,
            'keypoint_velocity': 0.0,
            'bbox_aspect_ratio': None,
            'has_keypoints': False
        }
        
        keypoints = None
        confidences = None
        skydiver_box = None
        
        # ============================================
        # CROP PIPELINE
        # ============================================
        
        # 1. Skydiver Detection
        det_results = detection_model(frame, verbose=False)
        skydiver_box = find_skydiver_box(det_results)
        
        if skydiver_box is not None:
            frames_with_skydiver += 1
            
            # Bounding Box zeichnen
            x1, y1, x2, y2 = map(int, skydiver_box)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
            cv2.putText(frame, "Skydiver", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            
            # Aspect Ratio
            features['bbox_aspect_ratio'] = FeatureExtractor.get_bbox_aspect_ratio(skydiver_box)
            
            # 2. Crop erstellen
            crop, offset = crop_with_padding(frame, skydiver_box, padding=0.3)
            
            if crop.size > 0:
                # 3. Pose auf Crop
                pose_results = pose_model(crop, verbose=False)
                keypoints, confidences = extract_keypoints_from_crop(pose_results, offset)
                
                if keypoints is not None:
                    frames_with_pose += 1
                    features['has_keypoints'] = True
                    
                    # Skeleton zeichnen
                    draw_skeleton(frame, keypoints, confidences)
                    
                    # Features extrahieren
                    features = FeatureExtractor.extract_all(
                        keypoints, confidences, skydiver_box,
                        prev_keypoints, prev_confidences
                    )
        
        # Vorherige Keypoints speichern
        prev_keypoints = keypoints
        prev_confidences = confidences
        
        # ============================================
        # ALLE DETEKTOREN
        # ============================================
        
        for detector in detectors:
            event = detector.process_frame(features, frame_id)
            
            if event:
                print(f"\n   🎯 {detector.name}: Rotation Frame {event.start_frame}-{event.end_frame}")
        
        # ============================================
        # VISUALISIERUNG
        # ============================================
        
        # Detektor-Panel
        draw_detector_panel(frame, detectors, width - 300, 10)
        
        # Signal-Graph
        draw_signal_graph(frame, detectors, 10, 10, 350, 150)
        
        # Timeline
        draw_timeline(frame, detectors, frame_id, total_frames)
        
        # Frame Info
        cv2.putText(frame, f"Frame: {frame_id}/{total_frames}", (10, height - 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        # Skydiver Status
        status = "Skydiver: FOUND" if skydiver_box is not None else "Skydiver: -"
        color = (0, 255, 0) if skydiver_box is not None else (100, 100, 100)
        cv2.putText(frame, status, (10, height - 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        pose_status = "Pose: FOUND" if features['has_keypoints'] else "Pose: -"
        pose_color = (0, 255, 0) if features['has_keypoints'] else (100, 100, 100)
        cv2.putText(frame, pose_status, (10, height - 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, pose_color, 1)
        
        out.write(frame)
        frame_id += 1
        
        if frame_id % 100 == 0:
            total_events = sum(len(d.detected_events) for d in detectors)
            print(f"   Frame {frame_id}/{total_frames} ({100*frame_id/total_frames:.1f}%) | "
                  f"Skydiver: {frames_with_skydiver} | Pose: {frames_with_pose} | Events: {total_events}")
    
    cap.release()
    out.release()
    
    # ============================================================
    # ERGEBNISSE
    # ============================================================
    
    print(f"\n{'='*80}")
    print(f"📊 VERGLEICH DER DETEKTOREN")
    print(f"{'='*80}")
    
    print(f"\n📈 Pipeline-Statistik:")
    print(f"   Frames mit Skydiver: {frames_with_skydiver}/{total_frames} ({100*frames_with_skydiver/total_frames:.1f}%)")
    print(f"   Frames mit Pose:     {frames_with_pose}/{total_frames} ({100*frames_with_pose/total_frames:.1f}%)")
    
    # Tabelle
    print(f"\n{'Detektor':<20} {'Events':<10} {'Frames (total)':<20}")
    print("-" * 50)
    
    all_results = {}
    
    for detector in detectors:
        summary = detector.get_summary()
        all_results[detector.name] = summary
        
        total_event_frames = sum(e['duration_frames'] for e in summary['events'])
        
        print(f"{detector.name:<20} {summary['total_events']:<10} {total_event_frames:<20}")
    
    # Erwartung
    print(f"\n{'='*80}")
    print(f"🎯 ERWARTUNG: 6 Rotations-Events")
    print(f"{'='*80}")
    
    print(f"\n{'Detektor':<20} {'Gefunden':<10} {'Differenz':<10}")
    print("-" * 40)
    
    for detector in detectors:
        found = len(detector.detected_events)
        diff = found - 6
        diff_str = f"+{diff}" if diff > 0 else str(diff)
        
        print(f"{detector.name:<20} {found:<10} {diff_str:<10}")
    
    # Details
    print(f"\n📋 DETAILS PRO DETEKTOR:")
    
    for detector in detectors:
        events = detector.detected_events
        if events:
            print(f"\n{detector.name}:")
            for e in events:
                t_start = e.start_frame / fps
                t_end = e.end_frame / fps
                print(f"   [{t_start:.2f}s - {t_end:.2f}s] ({e.duration_frames} frames)")
    
    # JSON speichern
    results_json = {
        'video': str(video_path),
        'fps': float(fps),
        'total_frames': int(total_frames),
        'pipeline_stats': {
            'frames_with_skydiver': int(frames_with_skydiver),
            'frames_with_pose': int(frames_with_pose)
        },
        'expected_events': 6,
        'detectors': all_results
    }
    
    json_path = output_dir / f"{video_name}_rotation_results.json"
    with open(json_path, 'w') as f:
        json.dump(results_json, f, indent=2, default=lambda x: float(x) if isinstance(x, np.floating) else x)
    
    print(f"\n📁 Output:")
    print(f"   Video: {output_video_path}")
    print(f"   JSON:  {json_path}")
    print(f"{'='*80}")
    
    # Empfehlung
    print(f"\n💡 EMPFEHLUNG:")
    
    closest_detector = min(detectors, key=lambda d: abs(len(d.detected_events) - 6))
    closest_count = len(closest_detector.detected_events)
    
    if closest_count == 6:
        print(f"   ✅ {closest_detector.name} hat genau 6 Events gefunden!")
    elif 4 <= closest_count <= 8:
        print(f"   ⚠️ {closest_detector.name} ist am nächsten ({closest_count} Events).")
        print(f"   → Thresholds anpassen könnte helfen.")
    else:
        print(f"   ❌ Kein Detektor nahe an 6 Events.")
        print(f"   → Crop-Pipeline oder Pose-Erkennung prüfen.")


if __name__ == "__main__":
    main()