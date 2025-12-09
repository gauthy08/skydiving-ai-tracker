#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
YOLO Pose Test für Skydiving Videos
- Testet ob Keypoints bei Fallschirmspringern erkannt werden
- Visualisiert Keypoints und Confidence-Werte
- Speichert annotiertes Video und Keypoint-Daten
"""

from ultralytics import YOLO
from tkinter import Tk, filedialog
from pathlib import Path
import cv2
import numpy as np
from datetime import datetime
import json

# COCO Keypoint Namen (17 Keypoints)
KEYPOINT_NAMES = [
    'nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
    'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
    'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
    'left_knee', 'right_knee', 'left_ankle', 'right_ankle'
]

# Verbindungen für Skelett-Visualisierung
SKELETON = [
    (0, 1), (0, 2), (1, 3), (2, 4),  # Kopf
    (5, 6),  # Schultern
    (5, 7), (7, 9),  # Linker Arm
    (6, 8), (8, 10),  # Rechter Arm
    (5, 11), (6, 12),  # Torso
    (11, 12),  # Hüften
    (11, 13), (13, 15),  # Linkes Bein
    (12, 14), (14, 16)   # Rechtes Bein
]


def draw_keypoints(frame, keypoints, confidences, min_conf=0.3):
    """Zeichnet Keypoints und Skelett auf Frame"""
    h, w = frame.shape[:2]
    
    # Farben
    point_color = (0, 255, 0)  # Grün für Keypoints
    skeleton_color = (255, 255, 0)  # Cyan für Skelett
    low_conf_color = (0, 0, 255)  # Rot für niedrige Confidence
    
    valid_points = {}
    
    # Keypoints zeichnen
    for i, (kp, conf) in enumerate(zip(keypoints, confidences)):
        x, y = int(kp[0]), int(kp[1])
        
        if conf > min_conf and 0 < x < w and 0 < y < h:
            color = point_color if conf > 0.5 else low_conf_color
            cv2.circle(frame, (x, y), 4, color, -1)
            cv2.circle(frame, (x, y), 6, color, 1)
            
            # Keypoint-Name und Confidence
            label = f"{KEYPOINT_NAMES[i][:3]}:{conf:.2f}"
            cv2.putText(frame, label, (x + 5, y - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.3, color, 1)
            
            valid_points[i] = (x, y)
    
    # Skelett zeichnen
    for (start_idx, end_idx) in SKELETON:
        if start_idx in valid_points and end_idx in valid_points:
            start_point = valid_points[start_idx]
            end_point = valid_points[end_idx]
            cv2.line(frame, start_point, end_point, skeleton_color, 2)
    
    return frame, len(valid_points)


def calculate_body_orientation(keypoints, confidences, min_conf=0.3):
    """
    Berechnet grobe Körperorientierung aus Keypoints
    Returns: dict mit Winkeln und Metriken
    """
    result = {
        'shoulder_angle': None,  # Winkel der Schulterachse
        'hip_angle': None,       # Winkel der Hüftachse
        'body_tilt': None,       # Neigung des Torsos
        'is_valid': False
    }
    
    # Indizes
    L_SHOULDER, R_SHOULDER = 5, 6
    L_HIP, R_HIP = 11, 12
    
    def get_point(idx):
        if confidences[idx] > min_conf:
            return tuple(keypoints[idx][:2])  # Als Tuple zurückgeben
        return None
    
    l_shoulder = get_point(L_SHOULDER)
    r_shoulder = get_point(R_SHOULDER)
    l_hip = get_point(L_HIP)
    r_hip = get_point(R_HIP)
    
    # Schulterwinkel (0° = horizontal, 90° = vertikal)
    if l_shoulder is not None and r_shoulder is not None:
        dx = r_shoulder[0] - l_shoulder[0]
        dy = r_shoulder[1] - l_shoulder[1]
        result['shoulder_angle'] = np.degrees(np.arctan2(dy, dx))
    
    # Hüftwinkel
    if l_hip is not None and r_hip is not None:
        dx = r_hip[0] - l_hip[0]
        dy = r_hip[1] - l_hip[1]
        result['hip_angle'] = np.degrees(np.arctan2(dy, dx))
    
    # Body Tilt (Verbindung Schulter-Mitte zu Hüft-Mitte)
    if all(p is not None for p in [l_shoulder, r_shoulder, l_hip, r_hip]):
        shoulder_mid = ((l_shoulder[0] + r_shoulder[0]) / 2,
                        (l_shoulder[1] + r_shoulder[1]) / 2)
        hip_mid = ((l_hip[0] + r_hip[0]) / 2,
                   (l_hip[1] + r_hip[1]) / 2)
        
        dx = hip_mid[0] - shoulder_mid[0]
        dy = hip_mid[1] - shoulder_mid[1]
        result['body_tilt'] = np.degrees(np.arctan2(dy, dx))
        result['is_valid'] = True
    
    return result


def main():
    # Video auswählen
    print("Wähle ein Video aus...")
    root = Tk()
    root.withdraw()
    video_path = filedialog.askopenfilename(
        title="Video auswählen",
        filetypes=[
            ("Video files", "*.mp4 *.avi *.mov *.mkv"),
            ("All files", "*.*")
        ]
    )
    root.destroy()
    
    if not video_path:
        print("❌ Kein Video ausgewählt!")
        return
    
    video_path = Path(video_path)
    video_name = video_path.stem
    print(f"✅ Video: {video_name}")
    
    # YOLO Pose Modell laden
    print("📦 Lade YOLOv8 Pose Modell...")
    model = YOLO('yolov8n-pose.pt')  # Nano-Version für Geschwindigkeit
    
    # Output-Ordner erstellen
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path("results") / f"pose_test_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Video öffnen
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"   Resolution: {width}x{height} @ {fps:.2f} FPS")
    print(f"   Frames: {total_frames}")
    
    # Video Writer
    output_video_path = output_dir / f"{video_name}_pose.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(output_video_path), fourcc, fps, (width, height))
    
    # Daten sammeln
    frame_data = []
    frames_with_detection = 0
    frames_with_keypoints = 0
    
    print(f"\n🚀 Pose-Erkennung läuft...")
    
    frame_id = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # YOLO Pose Inferenz
        results = model(frame, verbose=False)
        
        annotated_frame = frame.copy()
        frame_info = {
            'frame_id': frame_id,
            'persons_detected': 0,
            'keypoints_detected': 0,
            'avg_confidence': 0,
            'orientation': None
        }
        
        # Prüfen ob Personen erkannt wurden
        if results[0].keypoints is not None and len(results[0].keypoints) > 0:
            frames_with_detection += 1
            
            # Erste erkannte Person (Skydiver)
            keypoints = results[0].keypoints[0]
            
            if keypoints.xy is not None and len(keypoints.xy) > 0:
                kp_coords = keypoints.xy[0].cpu().numpy()  # Shape: (17, 2)
                kp_conf = keypoints.conf[0].cpu().numpy() if keypoints.conf is not None else np.ones(17)
                
                # Keypoints zählen mit conf > 0.3
                valid_kps = np.sum(kp_conf > 0.3)
                avg_conf = np.mean(kp_conf[kp_conf > 0.3]) if valid_kps > 0 else 0
                
                frame_info['persons_detected'] = len(results[0].keypoints)
                frame_info['keypoints_detected'] = int(valid_kps)
                frame_info['avg_confidence'] = float(avg_conf)
                
                if valid_kps >= 4:  # Mindestens 4 Keypoints
                    frames_with_keypoints += 1
                    
                    # Orientierung berechnen
                    orientation = calculate_body_orientation(kp_coords, kp_conf)
                    frame_info['orientation'] = orientation
                    
                    # Keypoints visualisieren
                    annotated_frame, _ = draw_keypoints(annotated_frame, kp_coords, kp_conf)
                    
                    # Info-Overlay
                    info_text = f"KPs: {valid_kps}/17 | Conf: {avg_conf:.2f}"
                    if orientation['shoulder_angle'] is not None:
                        info_text += f" | Shoulder: {orientation['shoulder_angle']:.1f}°"
                    
                    cv2.putText(annotated_frame, info_text, (10, 30),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Frame-Nummer
        cv2.putText(annotated_frame, f"Frame: {frame_id}", (10, height - 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        out.write(annotated_frame)
        frame_data.append(frame_info)
        
        frame_id += 1
        
        # Progress
        if frame_id % 30 == 0:
            print(f"   Frame {frame_id}/{total_frames} ({100*frame_id/total_frames:.1f}%) "
                  f"| Detections: {frames_with_keypoints}/{frame_id}")
    
    cap.release()
    out.release()
    
    # Statistiken
    print(f"\n{'='*60}")
    print(f"📊 ERGEBNISSE")
    print(f"{'='*60}")
    print(f"   Total Frames: {total_frames}")
    print(f"   Frames mit Person erkannt: {frames_with_detection} ({100*frames_with_detection/total_frames:.1f}%)")
    print(f"   Frames mit ≥4 Keypoints: {frames_with_keypoints} ({100*frames_with_keypoints/total_frames:.1f}%)")
    
    # Keypoint-Statistik über alle Frames
    kp_counts = [f['keypoints_detected'] for f in frame_data if f['keypoints_detected'] > 0]
    if kp_counts:
        print(f"\n   Keypoint-Statistik (wenn erkannt):")
        print(f"   - Durchschnitt: {np.mean(kp_counts):.1f} Keypoints")
        print(f"   - Minimum: {np.min(kp_counts)} Keypoints")
        print(f"   - Maximum: {np.max(kp_counts)} Keypoints")
    
    # Orientierungs-Daten extrahieren
    orientations = [f['orientation'] for f in frame_data 
                   if f['orientation'] is not None and f['orientation']['is_valid']]
    
    if orientations:
        shoulder_angles = [o['shoulder_angle'] for o in orientations if o['shoulder_angle'] is not None]
        body_tilts = [o['body_tilt'] for o in orientations if o['body_tilt'] is not None]
        
        print(f"\n   Orientierungs-Statistik:")
        if shoulder_angles:
            print(f"   - Schulterwinkel: {np.mean(shoulder_angles):.1f}° ± {np.std(shoulder_angles):.1f}°")
        if body_tilts:
            print(f"   - Body Tilt: {np.mean(body_tilts):.1f}° ± {np.std(body_tilts):.1f}°")
    
    # Daten speichern
    json_path = output_dir / f"{video_name}_pose_data.json"
    with open(json_path, 'w') as f:
        json.dump({
            'video': str(video_path),
            'total_frames': total_frames,
            'fps': fps,
            'frames_with_detection': frames_with_detection,
            'frames_with_keypoints': frames_with_keypoints,
            'frame_data': frame_data
        }, f, indent=2, default=str)
    
    print(f"\n📁 Output:")
    print(f"   Video: {output_video_path}")
    print(f"   Daten: {json_path}")
    print(f"{'='*60}")
    
    # Bewertung
    detection_rate = frames_with_keypoints / total_frames if total_frames > 0 else 0
    
    print(f"\n🎯 BEWERTUNG FÜR MANÖVER-ERKENNUNG:")
    if detection_rate > 0.7:
        print("   ✅ GUT: Keypoint-Erkennung funktioniert zuverlässig!")
        print("   → Manöver-Erkennung via Pose-Analyse ist machbar.")
    elif detection_rate > 0.3:
        print("   ⚠️ MITTEL: Keypoint-Erkennung funktioniert teilweise.")
        print("   → Manöver-Erkennung möglich, aber mit Lücken.")
        print("   → Alternative: Bounding-Box-Rotation + Optical Flow")
    else:
        print("   ❌ SCHLECHT: Keypoint-Erkennung unzureichend.")
        print("   → Empfehlung: Alternative Methoden nutzen:")
        print("      1. Optical Flow der Bounding Box")
        print("      2. Silhouetten-Analyse")
        print("      3. Custom Action Recognition Model")


if __name__ == "__main__":
    main()