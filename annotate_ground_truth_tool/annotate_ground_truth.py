#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Ground Truth Annotation Tool für Event-Frames

Features:
- Frame-Nummer groß im Video eingeblendet
- Tastatur-Navigation
- Markierung von Skydiver und Parachute Events
- Automatisches Speichern in CSV

Tastenkürzel:
  → / D     = Nächster Frame
  ← / A     = Vorheriger Frame
  SPACE     = Play/Pause
  S         = Markiere Skydiver-Frame
  P         = Markiere Parachute-Frame
  R         = Reset Markierungen für aktuelles Video
  N         = Nächstes Video (speichert automatisch)
  Q         = Quit (speichert automatisch)
"""

from pathlib import Path
import cv2
import pandas as pd
from tkinter import Tk, filedialog
import argparse

VIDEO_EXTENSIONS = ['.mp4', '.avi', '.mov', '.mkv', '.MP4', '.AVI', '.MOV', '.MKV']

class GroundTruthAnnotator:
    def __init__(self, video_path, output_csv):
        self.video_path = Path(video_path)
        self.video_name = self.video_path.stem
        self.output_csv = Path(output_csv)
        
        # Video laden
        self.cap = cv2.VideoCapture(str(video_path))
        if not self.cap.isOpened():
            raise ValueError(f"Kann Video nicht öffnen: {video_path}")
        
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Annotation State
        self.current_frame = 0
        self.playing = False
        self.skydiver_frame = None
        self.parachute_frame = None
        
        # Lade existierende Annotations falls vorhanden
        self._load_existing_annotations()
        
        print("\n" + "="*80)
        print(f"📹 Video: {self.video_name}")
        print(f"   Frames: {self.total_frames} @ {self.fps:.2f} FPS")
        print(f"   Resolution: {self.width}x{self.height}")
        print("="*80)
        print("\n⌨️  TASTENKÜRZEL:")
        print("   → / D         = Nächster Frame")
        print("   ← / A         = Vorheriger Frame")
        print("   SPACE         = Play/Pause")
        print("   S             = Markiere SKYDIVER-Frame")
        print("   P             = Markiere PARACHUTE-Frame")
        print("   R             = Reset Markierungen")
        print("   N             = Nächstes Video")
        print("   Q             = Quit")
        print("="*80 + "\n")
    
    def _load_existing_annotations(self):
        """Lade existierende Annotations für dieses Video"""
        if self.output_csv.exists():
            df = pd.read_csv(self.output_csv)
            existing = df[df['video_name'] == self.video_name]
            if not existing.empty:
                row = existing.iloc[0]
                self.skydiver_frame = None if pd.isna(row['skydiver_frame']) else int(row['skydiver_frame'])
                self.parachute_frame = None if pd.isna(row['parachute_frame']) else int(row['parachute_frame'])
                print(f"ℹ️  Existierende Annotations geladen:")
                print(f"   Skydiver: {self.skydiver_frame if self.skydiver_frame else '-'}")
                print(f"   Parachute: {self.parachute_frame if self.parachute_frame else '-'}")
    
    def _read_frame(self, frame_number):
        """Liest einen spezifischen Frame"""
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        ret, frame = self.cap.read()
        return frame if ret else None
    
    def _draw_overlay(self, frame):
        """Zeichnet Frame-Nummer und Markierungen auf das Bild"""
        if frame is None:
            return None
        
        frame = frame.copy()
        h, w = frame.shape[:2]
        
        # Frame-Nummer (groß, oben links)
        frame_text = f"Frame: {self.current_frame} / {self.total_frames}"
        cv2.putText(frame, frame_text, (20, 60), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
        
        # Zeitstempel (oben links, unter Frame-Nummer)
        time_seconds = self.current_frame / self.fps
        time_text = f"Time: {time_seconds:.2f}s"
        cv2.putText(frame, time_text, (20, 110), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        
        # Markierungen anzeigen
        y_offset = h - 100
        
        # Skydiver Markierung
        skydiver_text = f"[S] Skydiver: {self.skydiver_frame if self.skydiver_frame is not None else 'not set'}"
        color = (0, 255, 0) if self.skydiver_frame is not None else (0, 0, 255)
        cv2.putText(frame, skydiver_text, (20, y_offset), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
        
        # Highlight wenn wir am markierten Frame sind
        if self.skydiver_frame == self.current_frame:
            cv2.putText(frame, ">>> SKYDIVER FRAME <<<", (20, y_offset - 40), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
        
        # Parachute Markierung
        y_offset += 50
        parachute_text = f"[P] Parachute: {self.parachute_frame if self.parachute_frame is not None else 'not set'}"
        color = (0, 255, 0) if self.parachute_frame is not None else (0, 0, 255)
        cv2.putText(frame, parachute_text, (20, y_offset), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
        
        # Highlight wenn wir am markierten Frame sind
        if self.parachute_frame == self.current_frame:
            cv2.putText(frame, ">>> PARACHUTE FRAME <<<", (20, y_offset - 40), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
        
        return frame
    
    def _save_annotation(self):
        """Speichert die Annotation in CSV"""
        # Lade existierende CSV oder erstelle neue
        if self.output_csv.exists():
            df = pd.read_csv(self.output_csv)
            # Entferne alten Eintrag für dieses Video
            df = df[df['video_name'] != self.video_name]
        else:
            df = pd.DataFrame(columns=['video_name', 'skydiver_frame', 'parachute_frame'])
        
        # Füge neuen Eintrag hinzu
        new_row = pd.DataFrame([{
            'video_name': self.video_name,
            'skydiver_frame': self.skydiver_frame,
            'parachute_frame': self.parachute_frame
        }])
        
        df = pd.concat([df, new_row], ignore_index=True)
        df.to_csv(self.output_csv, index=False)
        
        print(f"\n💾 Gespeichert: {self.video_name}")
        print(f"   Skydiver: {self.skydiver_frame if self.skydiver_frame else '-'}")
        print(f"   Parachute: {self.parachute_frame if self.parachute_frame else '-'}")
    
    def run(self):
        """Hauptschleife für Annotation"""
        window_name = f"Ground Truth Annotation - {self.video_name}"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        
        # Fenster auf 80% der Bildschirmgröße setzen
        cv2.resizeWindow(window_name, int(self.width * 0.8), int(self.height * 0.8))
        
        skip_video = False
        
        while True:
            # Frame lesen
            frame = self._read_frame(self.current_frame)
            if frame is None:
                print("⚠️  Konnte Frame nicht lesen, gehe zu Frame 0")
                self.current_frame = 0
                continue
            
            # Overlay zeichnen
            display_frame = self._draw_overlay(frame)
            
            # Anzeigen
            cv2.imshow(window_name, display_frame)
            
            # Tastatur-Input (1ms wait für smooth playback)
            key = cv2.waitKey(1 if self.playing else 0) & 0xFF
            
            # Play/Pause
            if key == ord(' '):
                self.playing = not self.playing
                print(f"▶️  {'Playing' if self.playing else '⏸️  Paused'}")
            
            # Navigation
            elif key == 83 or key == ord('d'):  # Rechts-Pfeil oder D
                self.current_frame = min(self.current_frame + 1, self.total_frames - 1)
                self.playing = False
            
            elif key == 81 or key == ord('a'):  # Links-Pfeil oder A
                self.current_frame = max(self.current_frame - 1, 0)
                self.playing = False
            
            # Markierungen
            elif key == ord('s') or key == ord('S'):
                self.skydiver_frame = self.current_frame
                print(f"✓ Skydiver markiert bei Frame {self.current_frame}")
            
            elif key == ord('p') or key == ord('P'):
                self.parachute_frame = self.current_frame
                print(f"✓ Parachute markiert bei Frame {self.current_frame}")
            
            # Reset
            elif key == ord('r') or key == ord('R'):
                self.skydiver_frame = None
                self.parachute_frame = None
                print("🔄 Markierungen zurückgesetzt")
            
            # Nächstes Video
            elif key == ord('n') or key == ord('N'):
                print("\n➡️  Nächstes Video...")
                skip_video = True
                break
            
            # Quit
            elif key == ord('q') or key == ord('Q') or key == 27:  # ESC
                print("\n👋 Beende Annotation...")
                skip_video = False
                break
            
            # Auto-advance beim Abspielen
            if self.playing:
                self.current_frame += 1
                if self.current_frame >= self.total_frames:
                    self.current_frame = self.total_frames - 1
                    self.playing = False
                    print("⏹️  Video Ende erreicht")
        
        # Speichere vor dem Schließen
        self._save_annotation()
        
        cv2.destroyAllWindows()
        self.cap.release()
        
        return skip_video  # True = nächstes Video, False = Quit

def get_video_files(directory):
    """Findet alle Videos in einem Ordner"""
    video_files = []
    for ext in VIDEO_EXTENSIONS:
        video_files.extend(directory.glob(f"*{ext}"))
    return sorted(video_files)

def main():
    parser = argparse.ArgumentParser(description='Ground Truth Annotation Tool')
    parser.add_argument('--input', type=str, 
                        help='Video-Datei oder Ordner (optional, sonst Dialog)')
    parser.add_argument('--output', type=str, default='runs/analysis/ground_truth.csv',
                        help='Output CSV Datei')
    args = parser.parse_args()
    
    # Input bestimmen
    if args.input:
        input_path = Path(args.input)
    else:
        print("Wähle ein Video oder einen Ordner aus...")
        root = Tk()
        root.withdraw()
        
        # Versuche Datei-Auswahl
        video_path = filedialog.askopenfilename(
            title="Video auswählen (oder Cancel für Ordner-Auswahl)",
            filetypes=[
                ("Video files", " ".join(f"*{ext}" for ext in VIDEO_EXTENSIONS)),
                ("All files", "*.*")
            ]
        )
        
        if video_path:
            input_path = Path(video_path)
        else:
            # Ordner-Auswahl
            folder_path = filedialog.askdirectory(title="Video-Ordner auswählen")
            if not folder_path:
                print("❌ Keine Auswahl getroffen!")
                return
            input_path = Path(folder_path)
        
        root.destroy()
    
    if not input_path.exists():
        print(f"❌ Pfad existiert nicht: {input_path}")
        return
    
    # Bestimme Video-Liste
    if input_path.is_file():
        video_files = [input_path]
    else:
        video_files = get_video_files(input_path)
        if not video_files:
            print(f"❌ Keine Videos gefunden in: {input_path}")
            return
        print(f"\n📁 Gefundene Videos: {len(video_files)}")
        for i, vf in enumerate(video_files, 1):
            print(f"   {i}. {vf.name}")
    
    # Output CSV vorbereiten
    output_csv = Path(args.output)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    
    print(f"\n💾 Output CSV: {output_csv.absolute()}\n")
    
    # Videos annotieren
    for i, video_file in enumerate(video_files, 1):
        print(f"\n{'='*80}")
        print(f"Video {i}/{len(video_files)}")
        print(f"{'='*80}")
        
        try:
            annotator = GroundTruthAnnotator(video_file, output_csv)
            continue_batch = annotator.run()
            
            if not continue_batch:
                print("\n👋 Annotation abgebrochen")
                break
                
        except Exception as e:
            print(f"❌ Fehler bei {video_file.name}: {e}")
            continue
    
    # Zusammenfassung
    if output_csv.exists():
        df = pd.read_csv(output_csv)
        print("\n" + "="*80)
        print("📊 ZUSAMMENFASSUNG")
        print("="*80)
        print(f"Annotierte Videos: {len(df)}")
        print(f"Beide Events markiert: {len(df[(df['skydiver_frame'].notna()) & (df['parachute_frame'].notna())])}")
        print(f"Nur Skydiver: {len(df[(df['skydiver_frame'].notna()) & (df['parachute_frame'].isna())])}")
        print(f"Nur Parachute: {len(df[(df['skydiver_frame'].isna()) & (df['parachute_frame'].notna())])}")
        print(f"Keine Events: {len(df[(df['skydiver_frame'].isna()) & (df['parachute_frame'].isna())])}")
        print(f"\n💾 Gespeichert in: {output_csv.absolute()}")
        print("="*80)

if __name__ == "__main__":
    main()