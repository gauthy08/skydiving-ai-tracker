#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Batch-Tracking für alle Videos in einem Ordner
Speichert Tracking-Daten im MOT-Format mit sprechendem Namen und Timestamp
"""

from ultralytics import YOLO
from tkinter import Tk, filedialog
from pathlib import Path
import cv2
from datetime import datetime
import argparse

VIDEO_EXTENSIONS = ['.mp4', '.avi', '.mov', '.mkv', '.MP4', '.AVI', '.MOV', '.MKV']

def get_video_files(input_dir: Path):
    """Findet alle Video-Dateien im angegebenen Ordner"""
    video_files = []
    for ext in VIDEO_EXTENSIONS:
        video_files.extend(input_dir.glob(f"*{ext}"))
    return sorted(video_files)

def process_video(video_path: Path, model: YOLO, output_base_dir: Path, video_idx: int, total_videos: int):
    """Verarbeitet ein einzelnes Video mit Tracking"""
    
    video_name = video_path.stem
    print(f"\n{'='*80}")
    print(f"📹 Video {video_idx}/{total_videos}: {video_name}")
    print(f"{'='*80}")
    
    # Output-Ordner für dieses Video erstellen
    video_output_dir = output_base_dir / video_name
    video_output_dir.mkdir(parents=True, exist_ok=True)
    tracks_dir = video_output_dir / "tracks"
    tracks_dir.mkdir(exist_ok=True)
    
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
    
    # Video Writer für Output
    output_video_path = video_output_dir / f"{video_name}_tracked.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(output_video_path), fourcc, fps, (width, height))
    
    # TXT File für Tracking-Daten
    txt_path = tracks_dir / f"{video_name}.txt"
    txt_file = open(txt_path, 'w')
    
    frame_id = 0
    start_time = datetime.now()
    
    print(f"🚀 Tracking läuft...")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Tracking auf diesem Frame
        results = model.track(
            source=frame,
            tracker='bytetrack.yaml',
            conf=0.25,
            persist=True,
            verbose=False
        )
        
        # Annotiertes Frame rendern
        annotated_frame = results[0].plot()
        out.write(annotated_frame)
        
        # Tracking-Daten extrahieren und speichern
        if results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            track_ids = results[0].boxes.id.cpu().numpy().astype(int)
            confidences = results[0].boxes.conf.cpu().numpy()
            class_ids = results[0].boxes.cls.cpu().numpy().astype(int)
            
            for box, track_id, conf, cls_id in zip(boxes, track_ids, confidences, class_ids):
                x1, y1, x2, y2 = box
                width_box = x2 - x1
                height_box = y2 - y1
                
                # MOT-Format: frame, id, x1, y1, w, h, conf, class, -1, -1
                line = f"{frame_id},{track_id},{x1:.2f},{y1:.2f},{width_box:.2f},{height_box:.2f},{conf:.4f},{cls_id},-1,-1\n"
                txt_file.write(line)
        
        frame_id += 1
        
        # Progress (alle 30 Frames)
        if frame_id % 30 == 0:
            elapsed = (datetime.now() - start_time).total_seconds()
            fps_processing = frame_id / elapsed if elapsed > 0 else 0
            eta_seconds = (total_frames - frame_id) / fps_processing if fps_processing > 0 else 0
            eta_str = f"{int(eta_seconds // 60)}m {int(eta_seconds % 60)}s"
            
            print(f"   Frame {frame_id}/{total_frames} ({100*frame_id/total_frames:.1f}%) | "
                  f"Speed: {fps_processing:.1f} FPS | ETA: {eta_str}")
    
    cap.release()
    out.release()
    txt_file.close()
    
    processing_time = (datetime.now() - start_time).total_seconds()
    print(f"\n✅ Video fertig in {processing_time:.1f}s ({total_frames/processing_time:.1f} FPS)")
    print(f"   📁 Output: {video_output_dir.name}/")
    
    return True

def main():
    parser = argparse.ArgumentParser(description='Batch-Tracking für Videos')
    parser.add_argument('--input-dir', type=str, help='Pfad zum Video-Ordner (optional, sonst Dialog)')
    parser.add_argument('--model', type=str, default='runs/first_yolo11/weights/best.pt', 
                        help='Pfad zum YOLO-Modell')
    parser.add_argument('--output-base', type=str, default='runs/batch_track',
                        help='Basis-Ordner für Outputs')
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
    
    # Videos finden
    video_files = get_video_files(input_dir)
    if not video_files:
        print(f"❌ Keine Videos gefunden in: {input_dir}")
        print(f"   Unterstützte Formate: {', '.join(VIDEO_EXTENSIONS)}")
        return
    
    print(f"\n{'='*80}")
    print(f"🎬 Gefundene Videos: {len(video_files)}")
    print(f"{'='*80}")
    for i, vf in enumerate(video_files, 1):
        print(f"   {i}. {vf.name}")
    
    # Modell laden
    model_path = Path(args.model)
    if not model_path.exists():
        print(f"\n❌ Modell nicht gefunden: {model_path}")
        return
    
    print(f"\n📦 Lade Modell: {model_path}")
    model = YOLO(str(model_path))
    
    # Output-Ordner mit Timestamp erstellen
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_dir = Path(args.output_base) / f"{timestamp}_batch_tracking"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"📁 Output-Ordner: {output_dir}")
    
    # Alle Videos verarbeiten
    batch_start_time = datetime.now()
    successful = 0
    failed = 0
    
    for idx, video_path in enumerate(video_files, 1):
        try:
            success = process_video(video_path, model, output_dir, idx, len(video_files))
            if success:
                successful += 1
            else:
                failed += 1
        except Exception as e:
            print(f"❌ Fehler bei {video_path.name}: {e}")
            failed += 1
    
    # Zusammenfassung
    total_time = (datetime.now() - batch_start_time).total_seconds()
    print(f"\n{'='*80}")
    print(f"🏁 BATCH-TRACKING ABGESCHLOSSEN")
    print(f"{'='*80}")
    print(f"   Erfolgreich: {successful}/{len(video_files)}")
    print(f"   Fehlgeschlagen: {failed}/{len(video_files)}")
    print(f"   Gesamtzeit: {total_time/60:.1f} Minuten")
    print(f"   Durchschnitt: {total_time/len(video_files):.1f}s pro Video")
    print(f"\n📁 Alle Ergebnisse in: {output_dir.absolute()}")
    print(f"{'='*80}")

if __name__ == "__main__":
    main()