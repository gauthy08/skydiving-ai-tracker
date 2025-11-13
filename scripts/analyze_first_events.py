#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Erste Event-Analyse: Wann tauchen Skydiver und Parachute zum ersten Mal auf?

Liest alle .txt-Tracking-Dateien ein und ermittelt:
- Frame des ersten Skydiver-Auftritts (class_id = 2)
- Frame des ersten Parachute-Auftritts (class_id = 3)
- Extrahiert entsprechende Frames aus den tracked Videos

Output:
  runs/analysis/summary.csv  - Übersicht aller Videos
  runs/analysis/frames/      - Extrahierte Frames
"""

from pathlib import Path
import pandas as pd
import cv2
from collections import defaultdict
import argparse
from tkinter import Tk, filedialog

# Klassen-IDs
CLASS_SKYDIVER = 2
CLASS_PARACHUTE = 3

def parse_mot_file(txt_path):
    """
    Liest MOT-Format ein und gibt dict zurück:
    {frame_id: [(track_id, class_id, conf, bbox), ...]}
    """
    data = defaultdict(list)
    
    with open(txt_path, 'r') as f:
        for line in f:
            parts = line.strip().split(',')
            if len(parts) < 8:
                continue
            
            frame_id = int(parts[0])
            track_id = int(parts[1])
            x1, y1, w, h = map(float, parts[2:6])
            conf = float(parts[6])
            class_id = int(parts[7])
            
            data[frame_id].append({
                'track_id': track_id,
                'class_id': class_id,
                'conf': conf,
                'bbox': (x1, y1, w, h)
            })
    
    return data

def find_first_appearances(tracking_data):
    """
    Findet den ersten Frame für Skydiver und Parachute.
    Returns: (first_skydiver_frame, first_parachute_frame)
             None wenn nicht gefunden
    """
    first_skydiver = None
    first_parachute = None
    
    # Frames sortiert durchgehen
    for frame_id in sorted(tracking_data.keys()):
        detections = tracking_data[frame_id]
        
        for det in detections:
            if det['class_id'] == CLASS_SKYDIVER and first_skydiver is None:
                first_skydiver = frame_id
            
            if det['class_id'] == CLASS_PARACHUTE and first_parachute is None:
                first_parachute = frame_id
        
        # Beide gefunden? Fertig!
        if first_skydiver is not None and first_parachute is not None:
            break
    
    return first_skydiver, first_parachute

def extract_frame(video_path, frame_number, output_path):
    """
    Extrahiert einen einzelnen Frame aus einem Video.
    """
    cap = cv2.VideoCapture(str(video_path))
    
    # Springe zum gewünschten Frame
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
    ret, frame = cap.read()
    cap.release()
    
    if ret:
        cv2.imwrite(str(output_path), frame)
        return True
    return False

def main():
    parser = argparse.ArgumentParser(description='Analysiert erste Skydiver/Parachute Erscheinungen')
    parser.add_argument('--batch-dir', type=str, 
                        help='Spezifischer Batch-Ordner (optional, sonst Dialog)')
    args = parser.parse_args()
    
    # Sammle alle .txt und zugehörige Videos
    results = []
    
    # Bestimme welcher Batch-Ordner analysiert werden soll
    if args.batch_dir:
        # Spezifischer Ordner wurde als Parameter angegeben
        batch_dir = Path(args.batch_dir)
        if not batch_dir.exists():
            print(f"❌ Ordner existiert nicht: {batch_dir}")
            return
    else:
        # Interaktiver Dialog zur Auswahl des Batch-Ordners
        runs_dir = Path("runs/batch_track")
        
        if not runs_dir.exists():
            print("❌ Kein 'runs/batch_track' Ordner gefunden!")
            print("   Führe erst run_batch_tracking.py aus.")
            return
        
        # Finde alle Batch-Ordner
        available_batches = sorted([d for d in runs_dir.iterdir() if d.is_dir()])
        
        if not available_batches:
            print("❌ Keine Batch-Tracking-Runs gefunden in runs/batch_track/")
            return
        
        print(f"📁 Verfügbare Batch-Runs: {len(available_batches)}")
        for i, batch in enumerate(available_batches, 1):
            print(f"   {i}. {batch.name}")
        
        print("\nWähle einen Batch-Ordner aus...")
        root = Tk()
        root.withdraw()
        selected = filedialog.askdirectory(
            title="Batch-Ordner auswählen",
            initialdir=str(runs_dir.absolute())
        )
        root.destroy()
        
        if not selected:
            print("❌ Kein Ordner ausgewählt!")
            return
        
        batch_dir = Path(selected)
    
    batch_dirs = [batch_dir]
    print(f"\n📁 Analysiere: {batch_dir.name}\n")
    
    for batch_dir in batch_dirs:
        print(f"🗂️  Batch: {batch_dir.name}\n")
        
        # Finde alle Video-Unterordner
        video_dirs = sorted([d for d in batch_dir.iterdir() if d.is_dir()])
        
        for video_dir in video_dirs:
            video_name = video_dir.name
            tracks_dir = video_dir / "tracks"
            
            if not tracks_dir.exists():
                print(f"⚠️  {video_name}: Kein tracks/ Ordner gefunden")
                continue
            
            # Finde .txt Datei
            txt_files = list(tracks_dir.glob("*.txt"))
            
            if not txt_files:
                print(f"⚠️  {video_name}: Keine .txt Datei gefunden")
                continue
            
            txt_file = txt_files[0]  # Sollte nur eine geben
            
            print(f"🔍 Analysiere: {video_name}")
            
            # Tracking-Daten laden
            tracking_data = parse_mot_file(txt_file)
            
            if not tracking_data:
                print(f"   ⚠️  Keine Tracking-Daten gefunden")
                results.append({
                    'video_name': video_name,
                    'batch': batch_dir.name,
                    'first_skydiver_frame': None,
                    'first_parachute_frame': None,
                    'status': 'no_data'
                })
                continue
            
            # Erste Erscheinungen finden
            first_skydiver, first_parachute = find_first_appearances(tracking_data)
            
            # Status ermitteln
            if first_skydiver is None and first_parachute is None:
                status = 'none_detected'
            elif first_skydiver is None:
                status = 'only_parachute'
            elif first_parachute is None:
                status = 'only_skydiver'
            else:
                status = 'both_detected'
            
            print(f"   ✓ Skydiver: Frame {first_skydiver if first_skydiver else '-'}")
            print(f"   ✓ Parachute: Frame {first_parachute if first_parachute else '-'}")
            print(f"   Status: {status}\n")
            
            results.append({
                'video_name': video_name,
                'batch': batch_dir.name,
                'first_skydiver_frame': first_skydiver,
                'first_parachute_frame': first_parachute,
                'status': status
            })
            
            # Frames extrahieren (das tracked Video liegt im video_dir)
            tracked_video = video_dir / f"{video_name}_tracked.mp4"
            
            if tracked_video.exists():
                frames_dir = Path("runs/analysis/frames")
                frames_dir.mkdir(parents=True, exist_ok=True)
                
                if first_skydiver is not None:
                    out_path = frames_dir / f"{video_name}_skydiver_frame_{first_skydiver}.jpg"
                    if extract_frame(tracked_video, first_skydiver, out_path):
                        print(f"   💾 Skydiver-Frame gespeichert: {out_path.name}")
                
                if first_parachute is not None:
                    out_path = frames_dir / f"{video_name}_parachute_frame_{first_parachute}.jpg"
                    if extract_frame(tracked_video, first_parachute, out_path):
                        print(f"   💾 Parachute-Frame gespeichert: {out_path.name}")
                
                print()
            else:
                print(f"   ⚠️  Tracked-Video nicht gefunden: {tracked_video.name}\n")
    
    # CSV-Report erstellen
    if results:
        df = pd.DataFrame(results)
        
        analysis_dir = Path("runs/analysis")
        analysis_dir.mkdir(parents=True, exist_ok=True)
        
        csv_path = analysis_dir / "summary.csv"
        df.to_csv(csv_path, index=False)
        
        print("\n" + "="*60)
        print("✅ ANALYSE ABGESCHLOSSEN!")
        print("="*60)
        print(f"📊 Summary: {csv_path.absolute()}")
        print(f"🖼️  Frames: {(analysis_dir / 'frames').absolute()}")
        print(f"\n📈 Anzahl Videos: {len(df)}")
        print(f"📈 Status-Verteilung:")
        print(df['status'].value_counts().to_string())
        print("="*60)
    else:
        print("❌ Keine Ergebnisse gefunden!")

if __name__ == "__main__":
    main()