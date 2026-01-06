#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
analyze_detection_errors.py
===========================

Interaktives Analyse-Tool für Detection-Ergebnisse.

Features:
- Sortiert Ergebnisse nach Fehler (schlechteste zuerst)
- Zeigt Detection-Bilder mit Overlay-Informationen
- Navigation durch alle Ergebnisse
- Statistiken und Kontext zu jedem Fall
- Export von Problemfällen
- Kategorisierung nach Fehlertypen

Autor: Thomas Gaube
Datum: Januar 2025

Aufruf:
    python analyze_detection_errors.py \
        --results-dir "results/validation_run" \
        --event canopy \
        [--video-dir "path/to/original/videos"]
        
Tastatursteuerung:
    SPACE/RIGHT : Nächstes Bild
    LEFT        : Vorheriges Bild
    HOME        : Erstes Bild (schlechtester Fall)
    END         : Letztes Bild (bester Fall)
    G           : Springe zu Video (nach Name)
    E           : Exportiere aktuellen Fall als Problemfall
    S           : Zeige Statistik-Übersicht
    F           : Filter nach Fehlerbereich
    Q/ESC       : Beenden
"""

import sys
import argparse
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
from enum import Enum
import cv2
import numpy as np
import pandas as pd
from datetime import datetime


# =============================================================================
# DATA CLASSES
# =============================================================================

class ErrorCategory(Enum):
    """Kategorisierung der Fehler."""
    PERFECT = "Perfect (0 frames)"
    EXCELLENT = "Excellent (1-5 frames)"
    GOOD = "Good (6-15 frames)"
    ACCEPTABLE = "Acceptable (16-30 frames)"
    POOR = "Poor (31-60 frames)"
    VERY_POOR = "Very Poor (61-100 frames)"
    CRITICAL = "Critical (>100 frames)"
    MISSED = "Missed Detection (FN)"
    FALSE_ALARM = "False Alarm (FP)"
    NO_GT = "No Ground Truth"


@dataclass
class DetectionCase:
    """Ein einzelner Detection-Fall zur Analyse."""
    video_name: str
    predicted_frame: Optional[int]
    gt_frame: Optional[int]
    error: Optional[int]  # signed error
    abs_error: Optional[int]
    image_path: Optional[Path]
    category: ErrorCategory
    rank: int  # Position in der sortierten Liste (1 = schlechtester)
    
    @property
    def has_image(self) -> bool:
        return self.image_path is not None and self.image_path.exists()
    
    @property
    def error_direction(self) -> str:
        if self.error is None:
            return "N/A"
        elif self.error > 0:
            return "LATE"
        elif self.error < 0:
            return "EARLY"
        else:
            return "EXACT"


def categorize_error(abs_error: Optional[int], predicted: Optional[int], gt: Optional[int]) -> ErrorCategory:
    """Kategorisiert einen Fehler."""
    if gt is None:
        return ErrorCategory.NO_GT
    if predicted is None:
        return ErrorCategory.MISSED
    if gt is None and predicted is not None:
        return ErrorCategory.FALSE_ALARM
    
    if abs_error == 0:
        return ErrorCategory.PERFECT
    elif abs_error <= 5:
        return ErrorCategory.EXCELLENT
    elif abs_error <= 15:
        return ErrorCategory.GOOD
    elif abs_error <= 30:
        return ErrorCategory.ACCEPTABLE
    elif abs_error <= 60:
        return ErrorCategory.POOR
    elif abs_error <= 100:
        return ErrorCategory.VERY_POOR
    else:
        return ErrorCategory.CRITICAL


# =============================================================================
# DATA LOADER
# =============================================================================

class ResultsLoader:
    """Lädt und verarbeitet Validierungsergebnisse."""
    
    def __init__(self, results_dir: Path, event_type: str):
        """
        Args:
            results_dir: Pfad zum Ergebnis-Ordner
            event_type: 'canopy' oder 'exit'/'skydiver'
        """
        self.results_dir = results_dir
        self.event_type = event_type.lower()
        
        # Normalisiere event_type
        if self.event_type in ['exit', 'skydiver']:
            self.event_type = 'skydiver'
            self.event_name = 'Skydiver Exit'
        else:
            self.event_type = 'canopy'
            self.event_name = 'Canopy Opening'
        
        self.csv_dir = results_dir / "csv_data"
        self.images_dir = results_dir / "event_images"
        
    def load(self) -> List[DetectionCase]:
        """Lädt alle Detection-Fälle und sortiert nach Fehler (schlechteste zuerst)."""
        
        # CSV laden
        detailed_csv = self.csv_dir / "detailed_results.csv"
        if not detailed_csv.exists():
            raise FileNotFoundError(f"CSV nicht gefunden: {detailed_csv}")
        
        df = pd.read_csv(detailed_csv)
        
        # Spalten-Präfix basierend auf Event-Typ
        prefix = self.event_type
        
        cases = []
        for _, row in df.iterrows():
            video_name = row['video_name']
            predicted = row.get(f'{prefix}_predicted')
            gt = row.get(f'{prefix}_gt')
            error = row.get(f'{prefix}_error')
            abs_error = row.get(f'{prefix}_abs_error')
            
            # Konvertiere NaN zu None
            predicted = None if pd.isna(predicted) else int(predicted)
            gt = None if pd.isna(gt) else int(gt)
            error = None if pd.isna(error) else int(error)
            abs_error = None if pd.isna(abs_error) else int(abs_error)
            
            # Bild-Pfad finden
            image_path = self._find_image(video_name)
            
            # Kategorie bestimmen
            category = categorize_error(abs_error, predicted, gt)
            
            cases.append(DetectionCase(
                video_name=video_name,
                predicted_frame=predicted,
                gt_frame=gt,
                error=error,
                abs_error=abs_error,
                image_path=image_path,
                category=category,
                rank=0  # Wird später gesetzt
            ))
        
        # Sortieren: Schlechteste zuerst
        # Missed detections und kritische Fehler zuerst, dann nach abs_error
        def sort_key(case: DetectionCase) -> Tuple:
            if case.category == ErrorCategory.MISSED:
                return (0, 0, case.video_name)  # Höchste Priorität
            elif case.category == ErrorCategory.FALSE_ALARM:
                return (1, 0, case.video_name)
            elif case.abs_error is not None:
                return (2, -case.abs_error, case.video_name)  # Größter Fehler zuerst
            else:
                return (3, 0, case.video_name)
        
        cases.sort(key=sort_key)
        
        # Ranks zuweisen
        for i, case in enumerate(cases):
            case.rank = i + 1
        
        return cases
    
    def _find_image(self, video_name: str) -> Optional[Path]:
        """Findet das Event-Bild für ein Video."""
        if not self.images_dir.exists():
            return None
        
        # Suche nach passendem Bild
        pattern = f"{video_name}_{self.event_type}_frame*.jpg"
        matches = list(self.images_dir.glob(pattern))
        
        if matches:
            return matches[0]
        return None


# =============================================================================
# STATISTICS
# =============================================================================

class StatisticsCalculator:
    """Berechnet Statistiken über die Detection-Fälle."""
    
    def __init__(self, cases: List[DetectionCase]):
        self.cases = cases
    
    def get_summary(self) -> Dict:
        """Erstellt eine Zusammenfassung der Statistiken."""
        total = len(self.cases)
        
        # Zähle Kategorien
        category_counts = {}
        for cat in ErrorCategory:
            category_counts[cat.value] = sum(1 for c in self.cases if c.category == cat)
        
        # Fehler-Statistiken (nur für gültige Fehler)
        valid_errors = [c.abs_error for c in self.cases if c.abs_error is not None]
        signed_errors = [c.error for c in self.cases if c.error is not None]
        
        stats = {
            'total': total,
            'categories': category_counts,
            'with_valid_error': len(valid_errors),
        }
        
        if valid_errors:
            stats.update({
                'mae': np.mean(valid_errors),
                'median': np.median(valid_errors),
                'std': np.std(valid_errors),
                'min': np.min(valid_errors),
                'max': np.max(valid_errors),
                'bias': np.mean(signed_errors) if signed_errors else 0,
                'within_15': sum(1 for e in valid_errors if e <= 15) / len(valid_errors) * 100,
                'within_30': sum(1 for e in valid_errors if e <= 30) / len(valid_errors) * 100,
                'within_60': sum(1 for e in valid_errors if e <= 60) / len(valid_errors) * 100,
            })
        
        return stats
    
    def print_summary(self):
        """Gibt eine formatierte Zusammenfassung aus."""
        stats = self.get_summary()
        
        print("\n" + "=" * 60)
        print("📊 STATISTIK-ÜBERSICHT")
        print("=" * 60)
        
        print(f"\n📁 Gesamt: {stats['total']} Videos")
        print(f"   Davon mit gültigem Fehler: {stats['with_valid_error']}")
        
        print("\n📈 Fehler-Statistiken:")
        if 'mae' in stats:
            print(f"   MAE:     {stats['mae']:.1f} frames")
            print(f"   Median:  {stats['median']:.1f} frames")
            print(f"   Std:     {stats['std']:.1f} frames")
            print(f"   Range:   [{stats['min']}, {stats['max']}] frames")
            print(f"   Bias:    {stats['bias']:+.1f} frames")
            print(f"\n   ≤15 frames: {stats['within_15']:.1f}%")
            print(f"   ≤30 frames: {stats['within_30']:.1f}%")
            print(f"   ≤60 frames: {stats['within_60']:.1f}%")
        
        print("\n📋 Kategorien:")
        for cat_name, count in stats['categories'].items():
            if count > 0:
                pct = count / stats['total'] * 100
                bar = "█" * int(pct / 5)
                print(f"   {cat_name:<30} {count:>3} ({pct:>5.1f}%) {bar}")
        
        print("=" * 60)


# =============================================================================
# INTERACTIVE VIEWER
# =============================================================================

class InteractiveViewer:
    """Interaktiver Viewer für Detection-Ergebnisse."""
    
    WINDOW_NAME = "Detection Error Analysis"
    
    def __init__(
        self, 
        cases: List[DetectionCase], 
        event_name: str,
        video_dir: Optional[Path] = None,
        export_dir: Optional[Path] = None
    ):
        self.cases = cases
        self.event_name = event_name
        self.video_dir = video_dir
        self.export_dir = export_dir or Path("problem_cases")
        
        self.current_idx = 0
        self.filter_min = None
        self.filter_max = None
        self.filtered_indices = list(range(len(cases)))
        
        self.stats_calc = StatisticsCalculator(cases)
        
    def run(self):
        """Startet den interaktiven Viewer."""
        if not self.cases:
            print("❌ Keine Fälle zum Anzeigen.")
            return
        
        print("\n" + "=" * 60)
        print(f"🔍 INTERAKTIVER VIEWER - {self.event_name}")
        print("=" * 60)
        print("\nTastatursteuerung:")
        print("  SPACE/→  : Nächstes Bild")
        print("  ←        : Vorheriges Bild")
        print("  HOME     : Erstes Bild (schlechtester Fall)")
        print("  END      : Letztes Bild (bester Fall)")
        print("  G        : Springe zu Video (nach Name)")
        print("  E        : Exportiere aktuellen Fall")
        print("  S        : Zeige Statistik")
        print("  F        : Filter nach Fehlerbereich")
        print("  R        : Filter zurücksetzen")
        print("  Q/ESC    : Beenden")
        print("=" * 60)
        
        cv2.namedWindow(self.WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.WINDOW_NAME, 1400, 900)
        
        self._show_current()
        
        while True:
            key = cv2.waitKey(0) & 0xFF
            
            if key == ord('q') or key == 27:  # Q oder ESC
                break
            elif key == ord(' ') or key == 83:  # Space oder Right Arrow
                self._next()
            elif key == 81:  # Left Arrow
                self._prev()
            elif key == 80:  # Home
                self._goto_first()
            elif key == 87:  # End
                self._goto_last()
            elif key == ord('g'):
                self._goto_video()
            elif key == ord('e'):
                self._export_current()
            elif key == ord('s'):
                self.stats_calc.print_summary()
            elif key == ord('f'):
                self._set_filter()
            elif key == ord('r'):
                self._reset_filter()
        
        cv2.destroyAllWindows()
    
    def _show_current(self):
        """Zeigt den aktuellen Fall an."""
        if not self.filtered_indices:
            self._show_message("Keine Fälle im aktuellen Filter")
            return
        
        case = self.cases[self.filtered_indices[self.current_idx]]
        
        # Basis-Bild erstellen oder laden
        if case.has_image:
            img = cv2.imread(str(case.image_path))
            if img is None:
                img = self._create_placeholder(case)
        else:
            img = self._create_placeholder(case)
        
        # Info-Panel erstellen und kombinieren
        info_panel = self._create_info_panel(case)
        
        # Bilder kombinieren
        combined = self._combine_images(img, info_panel)
        
        cv2.imshow(self.WINDOW_NAME, combined)
    
    def _create_placeholder(self, case: DetectionCase) -> np.ndarray:
        """Erstellt ein Placeholder-Bild wenn kein Screenshot vorhanden."""
        img = np.zeros((720, 1280, 3), dtype=np.uint8)
        img[:] = (40, 40, 40)  # Dunkelgrau
        
        # Text
        text = "Kein Bild verfügbar"
        if case.category == ErrorCategory.MISSED:
            text = "MISSED DETECTION - Kein Bild"
        
        cv2.putText(img, text, (400, 360), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.5, (200, 200, 200), 2)
        cv2.putText(img, case.video_name, (400, 420),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.0, (150, 150, 150), 2)
        
        return img
    
    def _create_info_panel(self, case: DetectionCase) -> np.ndarray:
        """Erstellt das Info-Panel mit allen Details."""
        panel_width = 450
        panel_height = 720
        panel = np.zeros((panel_height, panel_width, 3), dtype=np.uint8)
        panel[:] = (30, 30, 30)
        
        y = 30
        line_height = 28
        
        # Farben
        colors = {
            'title': (255, 255, 255),
            'label': (180, 180, 180),
            'value': (255, 255, 255),
            'good': (0, 255, 0),
            'warning': (0, 200, 255),
            'bad': (0, 0, 255),
            'neutral': (200, 200, 200),
        }
        
        def put_text(text, y_pos, color=(255, 255, 255), scale=0.6, thickness=1):
            cv2.putText(panel, text, (15, y_pos), 
                       cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness)
        
        # Header
        put_text(f"#{case.rank} / {len(self.filtered_indices)}", y, colors['title'], 0.9, 2)
        y += line_height + 10
        
        # Video Name
        put_text("VIDEO:", y, colors['label'])
        y += line_height
        # Verkürze langen Namen falls nötig
        name = case.video_name
        if len(name) > 40:
            name = name[:37] + "..."
        put_text(name, y, colors['value'], 0.5)
        y += line_height + 15
        
        # Trennlinie
        cv2.line(panel, (10, y), (panel_width - 10, y), (80, 80, 80), 1)
        y += 20
        
        # Kategorie mit Farbe
        put_text("KATEGORIE:", y, colors['label'])
        y += line_height
        
        cat_colors = {
            ErrorCategory.PERFECT: colors['good'],
            ErrorCategory.EXCELLENT: colors['good'],
            ErrorCategory.GOOD: (0, 200, 100),
            ErrorCategory.ACCEPTABLE: colors['warning'],
            ErrorCategory.POOR: (0, 100, 255),
            ErrorCategory.VERY_POOR: colors['bad'],
            ErrorCategory.CRITICAL: colors['bad'],
            ErrorCategory.MISSED: (255, 0, 255),
            ErrorCategory.FALSE_ALARM: (255, 100, 0),
            ErrorCategory.NO_GT: colors['neutral'],
        }
        put_text(case.category.value, y, cat_colors.get(case.category, colors['neutral']), 0.6, 2)
        y += line_height + 15
        
        # Frames
        put_text("FRAMES:", y, colors['label'])
        y += line_height
        
        pred_text = f"Predicted: {case.predicted_frame}" if case.predicted_frame else "Predicted: --"
        gt_text = f"Ground Truth: {case.gt_frame}" if case.gt_frame else "Ground Truth: --"
        
        put_text(pred_text, y, colors['value'])
        y += line_height
        put_text(gt_text, y, colors['value'])
        y += line_height + 15
        
        # Fehler
        cv2.line(panel, (10, y), (panel_width - 10, y), (80, 80, 80), 1)
        y += 20
        
        put_text("FEHLER:", y, colors['label'])
        y += line_height
        
        if case.error is not None:
            # Großer Fehler-Wert
            error_color = colors['good'] if case.abs_error <= 15 else (
                colors['warning'] if case.abs_error <= 30 else colors['bad']
            )
            error_sign = "+" if case.error > 0 else ""
            put_text(f"{error_sign}{case.error} frames", y, error_color, 1.2, 2)
            y += line_height + 10
            
            put_text(f"Absolut: {case.abs_error} frames", y, colors['value'])
            y += line_height
            
            direction_color = colors['warning'] if case.error > 0 else (
                (0, 255, 255) if case.error < 0 else colors['good']
            )
            put_text(f"Richtung: {case.error_direction}", y, direction_color)
            y += line_height
        else:
            if case.category == ErrorCategory.MISSED:
                put_text("DETECTION FEHLT!", y, colors['bad'], 0.8, 2)
            elif case.category == ErrorCategory.FALSE_ALARM:
                put_text("FALSCHER ALARM!", y, (255, 100, 0), 0.8, 2)
            else:
                put_text("Nicht berechenbar", y, colors['neutral'])
            y += line_height
        
        y += 20
        
        # Zusätzliche Infos
        cv2.line(panel, (10, y), (panel_width - 10, y), (80, 80, 80), 1)
        y += 20
        
        # Bild-Status
        put_text("BILD:", y, colors['label'])
        y += line_height
        if case.has_image:
            put_text("✓ Verfügbar", y, colors['good'])
        else:
            put_text("✗ Nicht verfügbar", y, colors['bad'])
        y += line_height + 20
        
        # Navigation Hilfe unten
        y = panel_height - 100
        cv2.line(panel, (10, y), (panel_width - 10, y), (80, 80, 80), 1)
        y += 15
        put_text("← → Navigation", y, (100, 100, 100), 0.45)
        y += 20
        put_text("S=Stats  E=Export  F=Filter", y, (100, 100, 100), 0.45)
        y += 20
        put_text("Q=Quit", y, (100, 100, 100), 0.45)
        
        return panel
    
    def _combine_images(self, img: np.ndarray, info_panel: np.ndarray) -> np.ndarray:
        """Kombiniert Hauptbild und Info-Panel."""
        # Skaliere Hauptbild auf passende Höhe
        target_height = info_panel.shape[0]
        scale = target_height / img.shape[0]
        new_width = int(img.shape[1] * scale)
        img_resized = cv2.resize(img, (new_width, target_height))
        
        # Horizontal kombinieren
        combined = np.hstack([img_resized, info_panel])
        
        return combined
    
    def _show_message(self, message: str):
        """Zeigt eine Nachricht im Fenster."""
        img = np.zeros((400, 800, 3), dtype=np.uint8)
        img[:] = (40, 40, 40)
        cv2.putText(img, message, (100, 200),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.0, (200, 200, 200), 2)
        cv2.imshow(self.WINDOW_NAME, img)
    
    def _next(self):
        """Geht zum nächsten Fall."""
        if self.current_idx < len(self.filtered_indices) - 1:
            self.current_idx += 1
            self._show_current()
    
    def _prev(self):
        """Geht zum vorherigen Fall."""
        if self.current_idx > 0:
            self.current_idx -= 1
            self._show_current()
    
    def _goto_first(self):
        """Springt zum ersten (schlechtesten) Fall."""
        self.current_idx = 0
        self._show_current()
    
    def _goto_last(self):
        """Springt zum letzten (besten) Fall."""
        self.current_idx = len(self.filtered_indices) - 1
        self._show_current()
    
    def _goto_video(self):
        """Springt zu einem Video nach Name."""
        print("\n🔍 Video-Name eingeben (Teil des Namens reicht):")
        search = input("   > ").strip().lower()
        
        if not search:
            return
        
        # Suche in gefilterten Indizes
        for i, idx in enumerate(self.filtered_indices):
            if search in self.cases[idx].video_name.lower():
                self.current_idx = i
                self._show_current()
                print(f"   ✓ Gefunden: {self.cases[idx].video_name}")
                return
        
        print(f"   ✗ Kein Video mit '{search}' gefunden.")
    
    def _export_current(self):
        """Exportiert den aktuellen Fall als Problemfall."""
        if not self.filtered_indices:
            return
        
        case = self.cases[self.filtered_indices[self.current_idx]]
        
        self.export_dir.mkdir(parents=True, exist_ok=True)
        
        # Exportiere Bild
        if case.has_image:
            import shutil
            dest = self.export_dir / f"rank{case.rank:03d}_{case.video_name}_{case.abs_error or 'NA'}frames.jpg"
            shutil.copy(case.image_path, dest)
            print(f"\n✓ Exportiert: {dest.name}")
        
        # Füge zu Log hinzu
        log_file = self.export_dir / "problem_cases.csv"
        with open(log_file, 'a') as f:
            f.write(f"{case.video_name},{case.predicted_frame},{case.gt_frame},{case.error},{case.category.value}\n")
        
        print(f"   Log aktualisiert: {log_file.name}")
    
    def _set_filter(self):
        """Setzt einen Filter nach Fehlerbereich."""
        print("\n📋 Filter-Optionen:")
        print("  1: Nur kritische (>100 frames)")
        print("  2: Sehr schlecht (>60 frames)")
        print("  3: Schlecht (>30 frames)")
        print("  4: Nur Missed Detections")
        print("  5: Nur False Alarms")
        print("  6: Benutzerdefiniert (min-max)")
        print("  0: Filter zurücksetzen")
        
        choice = input("Auswahl: ").strip()
        
        if choice == '1':
            self._apply_filter(min_error=100)
        elif choice == '2':
            self._apply_filter(min_error=60)
        elif choice == '3':
            self._apply_filter(min_error=30)
        elif choice == '4':
            self._apply_filter(category=ErrorCategory.MISSED)
        elif choice == '5':
            self._apply_filter(category=ErrorCategory.FALSE_ALARM)
        elif choice == '6':
            try:
                min_e = int(input("Min Fehler: ").strip() or "0")
                max_e = int(input("Max Fehler: ").strip() or "9999")
                self._apply_filter(min_error=min_e, max_error=max_e)
            except ValueError:
                print("Ungültige Eingabe")
        elif choice == '0':
            self._reset_filter()
    
    def _apply_filter(
        self, 
        min_error: int = None, 
        max_error: int = None,
        category: ErrorCategory = None
    ):
        """Wendet einen Filter an."""
        self.filtered_indices = []
        
        for i, case in enumerate(self.cases):
            include = True
            
            if category is not None:
                include = (case.category == category)
            elif min_error is not None or max_error is not None:
                if case.abs_error is None:
                    include = False
                else:
                    if min_error is not None and case.abs_error < min_error:
                        include = False
                    if max_error is not None and case.abs_error > max_error:
                        include = False
            
            if include:
                self.filtered_indices.append(i)
        
        self.current_idx = 0
        print(f"\n✓ Filter angewendet: {len(self.filtered_indices)} Fälle")
        self._show_current()
    
    def _reset_filter(self):
        """Setzt den Filter zurück."""
        self.filtered_indices = list(range(len(self.cases)))
        self.current_idx = 0
        print("\n✓ Filter zurückgesetzt")
        self._show_current()


# =============================================================================
# CLI MODE
# =============================================================================

def generate_report(cases: List[DetectionCase], output_path: Path, event_name: str):
    """Generiert einen detaillierten Report als Text-Datei."""
    
    stats = StatisticsCalculator(cases)
    summary = stats.get_summary()
    
    lines = []
    lines.append("=" * 80)
    lines.append(f"DETECTION ERROR ANALYSIS REPORT - {event_name}")
    lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("=" * 80)
    lines.append("")
    
    # Statistiken
    lines.append("SUMMARY STATISTICS")
    lines.append("-" * 40)
    lines.append(f"Total videos: {summary['total']}")
    lines.append(f"Videos with valid error: {summary['with_valid_error']}")
    
    if 'mae' in summary:
        lines.append(f"\nError Metrics:")
        lines.append(f"  MAE:    {summary['mae']:.2f} frames")
        lines.append(f"  Median: {summary['median']:.2f} frames")
        lines.append(f"  Std:    {summary['std']:.2f} frames")
        lines.append(f"  Range:  [{summary['min']}, {summary['max']}] frames")
        lines.append(f"  Bias:   {summary['bias']:+.2f} frames")
        lines.append(f"\nAccuracy at thresholds:")
        lines.append(f"  ≤15 frames: {summary['within_15']:.1f}%")
        lines.append(f"  ≤30 frames: {summary['within_30']:.1f}%")
        lines.append(f"  ≤60 frames: {summary['within_60']:.1f}%")
    
    lines.append(f"\nCategories:")
    for cat_name, count in summary['categories'].items():
        if count > 0:
            pct = count / summary['total'] * 100
            lines.append(f"  {cat_name:<30} {count:>3} ({pct:>5.1f}%)")
    
    lines.append("")
    lines.append("=" * 80)
    lines.append("DETAILED RESULTS (sorted by error, worst first)")
    lines.append("=" * 80)
    lines.append("")
    lines.append(f"{'Rank':<6} {'Video':<45} {'Pred':>8} {'GT':>8} {'Error':>8} {'Category':<25}")
    lines.append("-" * 110)
    
    for case in cases:
        pred_str = str(case.predicted_frame) if case.predicted_frame else "--"
        gt_str = str(case.gt_frame) if case.gt_frame else "--"
        error_str = f"{case.error:+d}" if case.error is not None else "--"
        
        video_name = case.video_name[:43] + ".." if len(case.video_name) > 45 else case.video_name
        
        lines.append(f"{case.rank:<6} {video_name:<45} {pred_str:>8} {gt_str:>8} {error_str:>8} {case.category.value:<25}")
    
    lines.append("")
    lines.append("=" * 80)
    lines.append("END OF REPORT")
    
    output_path.write_text("\n".join(lines), encoding='utf-8')
    return output_path


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Interaktive Analyse von Detection-Fehlern',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Beispiel:
    python analyze_detection_errors.py \\
        --results-dir "results/validation_run" \\
        --event canopy
        
    python analyze_detection_errors.py \\
        --results-dir "results/validation_run" \\
        --event exit \\
        --report-only
        """
    )
    
    parser.add_argument('--results-dir', type=str, required=True,
                        help='Pfad zum Validierungs-Ergebnis-Ordner')
    parser.add_argument('--event', type=str, required=True, choices=['canopy', 'exit', 'skydiver'],
                        help='Event-Typ: canopy oder exit/skydiver')
    parser.add_argument('--video-dir', type=str, default=None,
                        help='Optionaler Pfad zu Original-Videos')
    parser.add_argument('--export-dir', type=str, default='problem_cases',
                        help='Verzeichnis für exportierte Problemfälle')
    parser.add_argument('--report-only', action='store_true',
                        help='Nur Report generieren, keine interaktive Ansicht')
    parser.add_argument('--stats-only', action='store_true',
                        help='Nur Statistiken ausgeben')
    
    args = parser.parse_args()
    
    # Pfade
    results_dir = Path(args.results_dir)
    if not results_dir.exists():
        print(f"❌ Ergebnis-Verzeichnis nicht gefunden: {results_dir}")
        sys.exit(1)
    
    video_dir = Path(args.video_dir) if args.video_dir else None
    export_dir = Path(args.export_dir)
    
    # Daten laden
    print(f"\n📂 Lade Daten aus: {results_dir}")
    
    try:
        loader = ResultsLoader(results_dir, args.event)
        cases = loader.load()
    except Exception as e:
        print(f"❌ Fehler beim Laden: {e}")
        sys.exit(1)
    
    print(f"✓ {len(cases)} Fälle geladen für '{loader.event_name}'")
    
    # Statistiken
    stats_calc = StatisticsCalculator(cases)
    
    if args.stats_only:
        stats_calc.print_summary()
        return
    
    # Report generieren
    if args.report_only:
        report_path = results_dir / f"error_analysis_{args.event}.txt"
        generate_report(cases, report_path, loader.event_name)
        print(f"\n✓ Report generiert: {report_path}")
        stats_calc.print_summary()
        return
    
    # Interaktiver Viewer
    viewer = InteractiveViewer(
        cases=cases,
        event_name=loader.event_name,
        video_dir=video_dir,
        export_dir=export_dir
    )
    
    viewer.run()


if __name__ == "__main__":
    main()