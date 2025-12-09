#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Batch-Tracking mit Event-Detection für Skydiving Videos
- Erkennt erstes Auftreten von Skydiver und Canopy
- Speichert Event-Bilder und vergleicht mit Ground Truth
"""

from ultralytics import YOLO
from tkinter import Tk, filedialog
from pathlib import Path
import cv2
from datetime import datetime
import argparse
import pandas as pd
import numpy as np

VIDEO_EXTENSIONS = ['.mp4', '.avi', '.mov', '.mkv', '.MP4', '.AVI', '.MOV', '.MKV']

# Klassen-IDs aus dem Modell
CLASS_HELICOPTER = 0
CLASS_AIRCRAFT = 1
CLASS_SKYDIVER = 2
CLASS_CANOPY = 3

def get_video_files(input_dir: Path):
    """Findet alle Video-Dateien im angegebenen Ordner"""
    video_files = []
    for ext in VIDEO_EXTENSIONS:
        video_files.extend(input_dir.glob(f"*{ext}"))
    return sorted(video_files)

def load_ground_truth(gt_path: Path):
    """Lädt Ground Truth CSV und gibt Dictionary zurück"""
    if not gt_path.exists():
        print(f"⚠️ Ground Truth Datei nicht gefunden: {gt_path}")
        return {}
    
    df = pd.read_csv(gt_path)
    gt_dict = {}
    
    for _, row in df.iterrows():
        video_name = str(row['video_name'])
        skydiver_frame = int(row['skydiver_frame']) if pd.notna(row['skydiver_frame']) else None
        parachute_frame = int(row['parachute_frame']) if pd.notna(row['parachute_frame']) else None
        gt_dict[video_name] = {
            'skydiver_frame': skydiver_frame,
            'parachute_frame': parachute_frame
        }
    
    return gt_dict

def save_event_image(frame, output_path: Path, video_name: str, event_type: str, frame_id: int,
                     boxes=None, confidences=None, class_ids=None, class_names=None):
    """Speichert ein Event-Bild mit Bounding Boxes und Confidence-Werten"""
    # Frame kopieren für Annotationen
    annotated_frame = frame.copy()
    
    # Farben für verschiedene Klassen
    colors = {
        CLASS_HELICOPTER: (255, 0, 0),    # Blau
        CLASS_AIRCRAFT: (0, 255, 0),      # Grün  
        CLASS_SKYDIVER: (0, 0, 255),      # Rot
        CLASS_CANOPY: (255, 255, 0)       # Cyan
    }
    
    # Default Klassennamen falls nicht übergeben
    if class_names is None:
        class_names = {
            CLASS_HELICOPTER: "Helicopter",
            CLASS_AIRCRAFT: "Aircraft",
            CLASS_SKYDIVER: "Skydiver",
            CLASS_CANOPY: "Canopy"
        }
    
    # Bounding Boxes zeichnen
    if boxes is not None and confidences is not None and class_ids is not None:
        for box, conf, cls_id in zip(boxes, confidences, class_ids):
            x1, y1, x2, y2 = map(int, box)
            color = colors.get(cls_id, (255, 255, 255))
            
            # Box zeichnen
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
            
            # Label mit Confidence
            label = f"{class_names.get(cls_id, f'Class{cls_id}')} {conf:.2f}"
            
            # Label-Hintergrund
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            label_y = y1 - 10 if y1 - 10 > 10 else y1 + 20
            cv2.rectangle(annotated_frame, 
                         (x1, label_y - label_size[1] - 5),
                         (x1 + label_size[0], label_y + 5),
                         color, -1)
            
            # Text
            cv2.putText(annotated_frame, label, (x1, label_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    filename = f"{video_name}_{event_type}_frame{frame_id}.jpg"
    filepath = output_path / filename
    cv2.imwrite(str(filepath), annotated_frame)
    return filepath

def process_video(video_path: Path, model: YOLO, output_dir: Path, 
                  conf_threshold: float, save_video: bool,
                  ground_truth: dict, results_data: list):
    """Verarbeitet ein einzelnes Video mit Event-Detection"""
    
    video_name = video_path.stem
    
    # Check ob Ground Truth vorhanden
    if video_name not in ground_truth:
        print(f"⚠️ Überspringe {video_name} - keine Ground Truth gefunden")
        return False
    
    print(f"\n{'='*60}")
    print(f"📹 Video: {video_name}")
    print(f"{'='*60}")
    
    gt = ground_truth[video_name]
    
    # Video öffnen
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"❌ Fehler beim Öffnen von {video_path}")
        return False
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"   Resolution: {width}x{height} @ {fps:.2f} FPS")
    print(f"   Frames: {total_frames}")
    print(f"   Ground Truth: Skydiver={gt['skydiver_frame']}, Parachute={gt['parachute_frame']}")
    
    # Video Writer (optional)
    out = None
    if save_video:
        output_video_path = output_dir / "videos" / f"{video_name}_tracked.mp4"
        output_video_path.parent.mkdir(exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(str(output_video_path), fourcc, fps, (width, height))
    
    # MOT-Format Datei vorbereiten
    mot_dir = output_dir / "mot_data"
    mot_dir.mkdir(exist_ok=True)
    mot_file = open(mot_dir / f"{video_name}.txt", 'w')
    
    # Event-Tracking Variablen
    first_skydiver_frame = None
    first_skydiver_image = None
    first_skydiver_boxes = None
    first_skydiver_confs = None
    first_skydiver_classes = None
    
    first_canopy_frame = None
    first_canopy_image = None
    first_canopy_boxes = None
    first_canopy_confs = None
    first_canopy_classes = None
    
    frame_id = 0
    print(f"🚀 Tracking läuft...")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Tracking auf diesem Frame
        results = model.track(
            source=frame,
            tracker='bytetrack.yaml',
            conf=conf_threshold,
            persist=True,
            verbose=False
        )
        
        # MOT-Format Daten speichern
        if results[0].boxes is not None and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()  # x1,y1,x2,y2
            track_ids = results[0].boxes.id.cpu().numpy().astype(int)
            confidences = results[0].boxes.conf.cpu().numpy()
            class_ids = results[0].boxes.cls.cpu().numpy().astype(int)
            
            for box, track_id, conf, cls_id in zip(boxes, track_ids, confidences, class_ids):
                x1, y1, x2, y2 = box
                width_box = x2 - x1
                height_box = y2 - y1
                
                # MOT-Format: frame, id, x1, y1, w, h, conf, class, -1, -1
                line = f"{frame_id},{track_id},{x1:.2f},{y1:.2f},{width_box:.2f},{height_box:.2f},{conf:.4f},{cls_id},-1,-1\n"
                mot_file.write(line)
            
            # Event-Detection: Check ob Skydiver oder Canopy im Frame
            # Erste Skydiver Detection
            if first_skydiver_frame is None and CLASS_SKYDIVER in class_ids:
                first_skydiver_frame = frame_id
                first_skydiver_image = frame.copy()
                first_skydiver_boxes = boxes.copy()
                first_skydiver_confs = confidences.copy()
                first_skydiver_classes = class_ids.copy()
                print(f"   ✓ Skydiver detected at frame {frame_id}")
            
            # Erste Canopy Detection
            if first_canopy_frame is None and CLASS_CANOPY in class_ids:
                first_canopy_frame = frame_id
                first_canopy_image = frame.copy()
                first_canopy_boxes = boxes.copy()
                first_canopy_confs = confidences.copy()
                first_canopy_classes = class_ids.copy()
                print(f"   ✓ Canopy detected at frame {frame_id}")
        
        # Video Output (optional)
        if save_video and out is not None:
            annotated_frame = results[0].plot()
            out.write(annotated_frame)
        
        frame_id += 1
        
        # Progress (alle 100 Frames)
        if frame_id % 100 == 0:
            print(f"   Frame {frame_id}/{total_frames} ({100*frame_id/total_frames:.1f}%)")
    
    cap.release()
    if out is not None:
        out.release()
    mot_file.close()
    
    # Event-Bilder speichern
    events_dir = output_dir / "event_images"
    events_dir.mkdir(exist_ok=True)
    
    if first_skydiver_image is not None:
        save_event_image(first_skydiver_image, events_dir, video_name, "skydiver", first_skydiver_frame,
                        boxes=first_skydiver_boxes, confidences=first_skydiver_confs, 
                        class_ids=first_skydiver_classes)
    
    if first_canopy_image is not None:
        save_event_image(first_canopy_image, events_dir, video_name, "canopy", first_canopy_frame,
                        boxes=first_canopy_boxes, confidences=first_canopy_confs,
                        class_ids=first_canopy_classes)
    
    # Ergebnisse berechnen
    skydiver_error = abs(first_skydiver_frame - gt['skydiver_frame']) if first_skydiver_frame and gt['skydiver_frame'] else None
    parachute_error = abs(first_canopy_frame - gt['parachute_frame']) if first_canopy_frame and gt['parachute_frame'] else None
    
    # Ergebnisse sammeln
    result = {
        'video_name': video_name,
        'predicted_skydiver_frame': first_skydiver_frame,
        'gt_skydiver_frame': gt['skydiver_frame'],
        'skydiver_error': skydiver_error,
        'predicted_parachute_frame': first_canopy_frame,
        'gt_parachute_frame': gt['parachute_frame'],
        'parachute_error': parachute_error
    }
    results_data.append(result)
    
    print(f"\n📊 Ergebnisse:")
    print(f"   Skydiver: Predicted={first_skydiver_frame}, GT={gt['skydiver_frame']}, Error={skydiver_error}")
    print(f"   Parachute: Predicted={first_canopy_frame}, GT={gt['parachute_frame']}, Error={parachute_error}")
    
    return True

def main():
    parser = argparse.ArgumentParser(description='Batch-Tracking mit Event-Detection und Validierung')
    parser.add_argument('--input-dir', type=str, help='Pfad zum Video-Ordner (optional, sonst Dialog)')
    parser.add_argument('--model', type=str, default='runs/first_yolo11/weights/best.pt', 
                        help='Pfad zum YOLO-Modell')
    parser.add_argument('--ground-truth', type=str, help='Pfad zur Ground Truth CSV (optional, sonst Dialog)')
    parser.add_argument('--conf', type=float, default=0.5, help='Confidence Threshold für ByteTrack (default: 0.5)')
    parser.add_argument('--save-video', action='store_true', default=True, help='Annotierte Videos speichern')
    parser.add_argument('--no-video', action='store_false', dest='save_video', help='Keine Videos speichern, nur Events')
    parser.add_argument('--limit', type=int, default=None, help='Nur die ersten N Videos verarbeiten (z.B. --limit 5)')
    args = parser.parse_args()
    
    # Input-Ordner bestimmen
    if args.input_dir:
        input_dir = Path(args.input_dir)
    else:
        print("Wähle einen Ordner mit Videos aus...")
        root = Tk()
        root.withdraw()
        input_dir = filedialog.askdirectory(title="Video-Ordner auswählen")
        root.destroy()
        if not input_dir:
            print("❌ Kein Ordner ausgewählt!")
            return
        input_dir = Path(input_dir)
    
    if not input_dir.exists():
        print(f"❌ Ordner existiert nicht: {input_dir}")
        return
    
    # Ground Truth CSV bestimmen
    if args.ground_truth:
        gt_path = Path(args.ground_truth)
    else:
        print("Wähle die Ground Truth CSV aus...")
        root = Tk()
        root.withdraw()
        gt_file = filedialog.askopenfilename(
            title="Ground Truth CSV auswählen",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
        )
        root.destroy()
        if not gt_file:
            print("❌ Keine Ground Truth ausgewählt!")
            return
        gt_path = Path(gt_file)
    
    # Ground Truth laden
    ground_truth = load_ground_truth(gt_path)
    if not ground_truth:
        print("❌ Keine Ground Truth Daten gefunden!")
        return
    
    # Videos finden
    video_files = get_video_files(input_dir)
    if not video_files:
        print(f"❌ Keine Videos gefunden in: {input_dir}")
        return
    
    # Limit anwenden falls gewünscht
    if args.limit and args.limit > 0:
        video_files = video_files[:args.limit]
        print(f"📌 Limitierung auf die ersten {args.limit} Videos")
    
    print(f"\n{'='*80}")
    print(f"🎬 Konfiguration:")
    print(f"{'='*80}")
    print(f"   Videos gefunden: {len(video_files)}")
    print(f"   Ground Truth Einträge: {len(ground_truth)}")
    print(f"   Confidence Threshold: {args.conf}")
    print(f"   Videos speichern: {args.save_video}")
    if args.limit:
        print(f"   Limit: Erste {args.limit} Videos")
    
    # Modell laden
    model_path = Path(args.model)
    if not model_path.exists():
        print(f"\n❌ Modell nicht gefunden: {model_path}")
        return
    
    print(f"\n📦 Lade Modell: {model_path}")
    model = YOLO(str(model_path))
    
    # Output-Ordner in results/ erstellen
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path("results") / f"validation_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"📁 Output-Ordner: {output_dir}")
    
    # Alle Videos verarbeiten
    batch_start_time = datetime.now()
    results_data = []
    successful = 0
    skipped = 0
    
    for video_path in video_files:
        try:
            success = process_video(
                video_path, model, output_dir, 
                args.conf, args.save_video,
                ground_truth, results_data
            )
            if success:
                successful += 1
            else:
                skipped += 1
        except Exception as e:
            print(f"❌ Fehler bei {video_path.name}: {e}")
            skipped += 1
    
    # Ergebnisse speichern
    if results_data:
        results_df = pd.DataFrame(results_data)
        
        # CSV mit Predictions speichern
        predictions_csv = output_dir / "predictions.csv"
        results_df[['video_name', 'predicted_skydiver_frame', 'predicted_parachute_frame']].to_csv(
            predictions_csv, index=False,
            columns=['video_name', 'predicted_skydiver_frame', 'predicted_parachute_frame'],
            header=['video_name', 'skydiver_frame', 'parachute_frame']
        )
        
        # Detaillierte Ergebnisse mit Vergleich
        detailed_csv = output_dir / "validation_results.csv"
        results_df.to_csv(detailed_csv, index=False)
        
        # Statistiken berechnen
        mae_skydiver = results_df['skydiver_error'].dropna().mean()
        mae_parachute = results_df['parachute_error'].dropna().mean()
        
        print(f"\n{'='*80}")
        print(f"📊 VALIDIERUNG ABGESCHLOSSEN")
        print(f"{'='*80}")
        print(f"   Videos verarbeitet: {successful}")
        print(f"   Videos übersprungen: {skipped}")
        print(f"\n   Mean Absolute Error (MAE):")
        print(f"   - Skydiver Detection: {mae_skydiver:.1f} frames")
        print(f"   - Parachute Detection: {mae_parachute:.1f} frames")
        
        # Summary speichern
        with open(output_dir / "summary.txt", "w") as f:
            f.write(f"Validation Run: {timestamp}\n")
            f.write(f"{'='*60}\n")
            f.write(f"Model: {model_path}\n")
            f.write(f"Confidence Threshold: {args.conf}\n")
            if args.limit:
                f.write(f"Video Limit: First {args.limit} videos\n")
            f.write(f"Videos processed: {successful}\n")
            f.write(f"Videos skipped: {skipped}\n")
            f.write(f"\nMean Absolute Error (MAE):\n")
            f.write(f"- Skydiver Detection: {mae_skydiver:.1f} frames\n")
            f.write(f"- Parachute Detection: {mae_parachute:.1f} frames\n")
            f.write(f"\nOutput Structure:\n")
            f.write(f"- event_images/: Event detection images\n")
            f.write(f"- mot_data/: MOT format tracking data\n")
            if args.save_video:
                f.write(f"- videos/: Annotated tracking videos\n")
    
    total_time = (datetime.now() - batch_start_time).total_seconds()
    print(f"\n   Gesamtzeit: {total_time/60:.1f} Minuten")
    print(f"\n📁 Alle Ergebnisse in: {output_dir.absolute()}")
    print(f"{'='*80}")

if __name__ == "__main__":
    main()