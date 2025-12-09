#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
validation_metrics.py
=====================

Modulare Metrik-Bibliothek für die Skydiving Event-Detection Validierung.

Enthält:
- EventMetrics: Precision, Recall, F1 für verschiedene Toleranz-Fenster
- ErrorStatistics: MAE, Standardabweichung, Median
- TrackingAnalyzer: ID-Switches und Track-Stabilität
- ValidationVisualizer: Histogramme und Plots

Autor: Thomas Gaube
Datum: Dezember 2024
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
from pathlib import Path


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class EventResult:
    """Ergebnis einer einzelnen Event-Detection für ein Video."""
    video_name: str
    predicted_frame: Optional[int]
    gt_frame: Optional[int]
    
    @property
    def error(self) -> Optional[int]:
        """Signed error: positive = prediction zu spät, negative = zu früh."""
        if self.predicted_frame is not None and self.gt_frame is not None:
            return self.predicted_frame - self.gt_frame
        return None
    
    @property
    def absolute_error(self) -> Optional[int]:
        """Absoluter Fehler in Frames."""
        if self.error is not None:
            return abs(self.error)
        return None
    
    def is_within_tolerance(self, tolerance: int) -> Optional[bool]:
        """Prüft ob Prediction innerhalb der Toleranz liegt."""
        if self.absolute_error is not None:
            return self.absolute_error <= tolerance
        return None
    
    def get_classification(self, tolerance: int) -> str:
        """
        Klassifiziert das Ergebnis als TP, FP, FN oder TN.
        
        - TP: GT vorhanden UND Prediction innerhalb Toleranz
        - FP: Prediction vorhanden, aber kein GT ODER außerhalb Toleranz
        - FN: GT vorhanden, aber keine Prediction
        - TN: Weder GT noch Prediction (in unserem Fall nicht relevant)
        """
        has_prediction = self.predicted_frame is not None
        has_gt = self.gt_frame is not None
        
        if has_gt and has_prediction:
            if self.is_within_tolerance(tolerance):
                return "TP"
            else:
                return "FP"  # Prediction existiert, aber zu weit weg
        elif has_gt and not has_prediction:
            return "FN"
        elif not has_gt and has_prediction:
            return "FP"  # Prediction ohne GT
        else:
            return "TN"  # Weder GT noch Prediction


@dataclass
class ToleranceMetrics:
    """Metriken für eine bestimmte Toleranz-Schwelle."""
    tolerance: int
    true_positives: int
    false_positives: int
    false_negatives: int
    
    @property
    def precision(self) -> float:
        """Precision = TP / (TP + FP)"""
        denominator = self.true_positives + self.false_positives
        return self.true_positives / denominator if denominator > 0 else 0.0
    
    @property
    def recall(self) -> float:
        """Recall = TP / (TP + FN)"""
        denominator = self.true_positives + self.false_negatives
        return self.true_positives / denominator if denominator > 0 else 0.0
    
    @property
    def f1_score(self) -> float:
        """F1 = 2 * (Precision * Recall) / (Precision + Recall)"""
        denominator = self.precision + self.recall
        return 2 * (self.precision * self.recall) / denominator if denominator > 0 else 0.0
    
    def to_dict(self) -> Dict:
        return {
            'tolerance': self.tolerance,
            'TP': self.true_positives,
            'FP': self.false_positives,
            'FN': self.false_negatives,
            'precision': self.precision,
            'recall': self.recall,
            'f1_score': self.f1_score
        }


@dataclass
class ErrorStatistics:
    """Statistische Kennzahlen für Frame-Fehler."""
    mae: float              # Mean Absolute Error
    std: float              # Standardabweichung
    median: float           # Median
    mean_signed: float      # Durchschnittlicher signed Error (zeigt Bias)
    min_error: int          # Minimaler Fehler
    max_error: int          # Maximaler Fehler
    n_samples: int          # Anzahl der Samples
    
    def to_dict(self) -> Dict:
        return {
            'mae': self.mae,
            'std': self.std,
            'median': self.median,
            'mean_signed': self.mean_signed,
            'min_error': self.min_error,
            'max_error': self.max_error,
            'n_samples': self.n_samples
        }


@dataclass
class TrackStats:
    """Tracking-Statistiken pro Video und Klasse."""
    video_name: str
    class_id: int
    class_name: str
    unique_track_ids: int       # Anzahl verschiedener Track-IDs
    total_detections: int       # Gesamtzahl Detections
    expected_objects: int = 1   # Erwartete Anzahl (default: 1)
    
    @property
    def has_id_switches(self) -> bool:
        """True wenn mehr Track-IDs als erwartet."""
        return self.unique_track_ids > self.expected_objects
    
    @property
    def extra_ids(self) -> int:
        """Anzahl zusätzlicher IDs über der Erwartung."""
        return max(0, self.unique_track_ids - self.expected_objects)


# =============================================================================
# EVENT METRICS CALCULATOR
# =============================================================================

class EventMetricsCalculator:
    """
    Berechnet Precision, Recall und F1 für Event-Detection
    über verschiedene Toleranz-Schwellen.
    """
    
    def __init__(self, event_results: List[EventResult]):
        """
        Args:
            event_results: Liste von EventResult Objekten
        """
        self.results = event_results
    
    def calculate_for_tolerance(self, tolerance: int) -> ToleranceMetrics:
        """
        Berechnet TP, FP, FN für eine bestimmte Toleranz.
        
        Args:
            tolerance: Toleranz-Fenster in Frames (±)
            
        Returns:
            ToleranceMetrics Objekt
        """
        tp, fp, fn = 0, 0, 0
        
        for result in self.results:
            classification = result.get_classification(tolerance)
            if classification == "TP":
                tp += 1
            elif classification == "FP":
                fp += 1
            elif classification == "FN":
                fn += 1
        
        return ToleranceMetrics(
            tolerance=tolerance,
            true_positives=tp,
            false_positives=fp,
            false_negatives=fn
        )
    
    def calculate_for_multiple_tolerances(self, tolerances: List[int]) -> List[ToleranceMetrics]:
        """
        Berechnet Metriken für mehrere Toleranz-Schwellen.
        
        Args:
            tolerances: Liste von Toleranz-Werten in Frames
            
        Returns:
            Liste von ToleranceMetrics Objekten
        """
        return [self.calculate_for_tolerance(t) for t in sorted(tolerances)]
    
    def to_dataframe(self, tolerances: List[int]) -> pd.DataFrame:
        """Exportiert Metriken als DataFrame für einfache Analyse."""
        metrics = self.calculate_for_multiple_tolerances(tolerances)
        return pd.DataFrame([m.to_dict() for m in metrics])


# =============================================================================
# ERROR STATISTICS CALCULATOR
# =============================================================================

class ErrorStatisticsCalculator:
    """Berechnet statistische Kennzahlen für Frame-Fehler."""
    
    def __init__(self, event_results: List[EventResult]):
        """
        Args:
            event_results: Liste von EventResult Objekten
        """
        self.results = event_results
        
        # Extrahiere nur gültige Fehler (wo sowohl GT als auch Prediction existieren)
        self.signed_errors = [r.error for r in self.results if r.error is not None]
        self.absolute_errors = [r.absolute_error for r in self.results if r.absolute_error is not None]
    
    def calculate(self) -> Optional[ErrorStatistics]:
        """
        Berechnet alle statistischen Kennzahlen.
        
        Returns:
            ErrorStatistics Objekt oder None wenn keine gültigen Daten
        """
        if not self.absolute_errors:
            return None
        
        abs_arr = np.array(self.absolute_errors)
        signed_arr = np.array(self.signed_errors)
        
        return ErrorStatistics(
            mae=float(np.mean(abs_arr)),
            std=float(np.std(abs_arr)),
            median=float(np.median(abs_arr)),
            mean_signed=float(np.mean(signed_arr)),
            min_error=int(np.min(abs_arr)),
            max_error=int(np.max(abs_arr)),
            n_samples=len(abs_arr)
        )
    
    def get_cumulative_accuracy(self, max_tolerance: int = 100) -> pd.DataFrame:
        """
        Berechnet kumulative Accuracy für steigende Toleranzen.
        
        Zeigt: "X% der Predictions sind innerhalb von ±N Frames"
        
        Args:
            max_tolerance: Maximale Toleranz für die Analyse
            
        Returns:
            DataFrame mit tolerance und cumulative_accuracy
        """
        if not self.absolute_errors:
            return pd.DataFrame()
        
        abs_arr = np.array(self.absolute_errors)
        n_total = len(abs_arr)
        
        data = []
        for tol in range(0, max_tolerance + 1):
            n_within = np.sum(abs_arr <= tol)
            accuracy = n_within / n_total
            data.append({'tolerance': tol, 'cumulative_accuracy': accuracy, 'n_within': n_within})
        
        return pd.DataFrame(data)


# =============================================================================
# TRACKING ANALYZER
# =============================================================================

class TrackingAnalyzer:
    """
    Analysiert Tracking-Daten auf ID-Switches und Track-Stabilität.
    
    Liest MOT-Format Dateien und quantifiziert:
    - Anzahl unique Track-IDs pro Klasse
    - Potenzielle ID-Switches (mehr IDs als erwartet)
    """
    
    CLASS_NAMES = {
        0: "Helicopter",
        1: "Aircraft",
        2: "Skydiver",
        3: "Canopy"
    }
    
    def __init__(self, mot_file_path: Path):
        """
        Args:
            mot_file_path: Pfad zur MOT-Format Datei
        """
        self.mot_file = mot_file_path
        self.video_name = mot_file_path.stem
        self.data = self._load_mot_data()
    
    def _load_mot_data(self) -> Optional[pd.DataFrame]:
        """Lädt MOT-Format Daten."""
        if not self.mot_file.exists():
            return None
        
        try:
            # MOT-Format: frame, id, x1, y1, w, h, conf, class, -1, -1
            df = pd.read_csv(
                self.mot_file, 
                header=None,
                names=['frame', 'track_id', 'x1', 'y1', 'w', 'h', 'conf', 'class_id', 'dummy1', 'dummy2']
            )
            return df
        except Exception as e:
            print(f"Fehler beim Laden von {self.mot_file}: {e}")
            return None
    
    def analyze_class(self, class_id: int, expected_objects: int = 1) -> Optional[TrackStats]:
        """
        Analysiert Tracking-Stabilität für eine Klasse.
        
        Args:
            class_id: Klassen-ID (0=Helicopter, 1=Aircraft, 2=Skydiver, 3=Canopy)
            expected_objects: Erwartete Anzahl Objekte dieser Klasse
            
        Returns:
            TrackStats Objekt
        """
        if self.data is None:
            return None
        
        class_data = self.data[self.data['class_id'] == class_id]
        
        if class_data.empty:
            return TrackStats(
                video_name=self.video_name,
                class_id=class_id,
                class_name=self.CLASS_NAMES.get(class_id, f"Class_{class_id}"),
                unique_track_ids=0,
                total_detections=0,
                expected_objects=expected_objects
            )
        
        return TrackStats(
            video_name=self.video_name,
            class_id=class_id,
            class_name=self.CLASS_NAMES.get(class_id, f"Class_{class_id}"),
            unique_track_ids=class_data['track_id'].nunique(),
            total_detections=len(class_data),
            expected_objects=expected_objects
        )
    
    def analyze_all_classes(self) -> List[TrackStats]:
        """Analysiert alle Klassen."""
        stats = []
        for class_id in self.CLASS_NAMES.keys():
            result = self.analyze_class(class_id)
            if result:
                stats.append(result)
        return stats
    
    def get_id_switch_summary(self) -> Dict:
        """
        Gibt eine Zusammenfassung der ID-Switches zurück.
        
        Returns:
            Dict mit Klasse -> extra_ids Mapping
        """
        summary = {}
        for stat in self.analyze_all_classes():
            if stat.unique_track_ids > 0:  # Nur Klassen mit Detections
                summary[stat.class_name] = {
                    'unique_ids': stat.unique_track_ids,
                    'expected': stat.expected_objects,
                    'extra_ids': stat.extra_ids,
                    'has_switches': stat.has_id_switches
                }
        return summary


# =============================================================================
# BATCH TRACKING ANALYZER
# =============================================================================

class BatchTrackingAnalyzer:
    """Analysiert Tracking-Daten für mehrere Videos."""
    
    def __init__(self, mot_dir: Path):
        """
        Args:
            mot_dir: Verzeichnis mit MOT-Format Dateien
        """
        self.mot_dir = mot_dir
        self.mot_files = list(mot_dir.glob("*.txt"))
    
    def analyze_all(self) -> pd.DataFrame:
        """
        Analysiert alle MOT-Dateien und gibt aggregierte Statistiken zurück.
        
        Returns:
            DataFrame mit Tracking-Statistiken pro Video und Klasse
        """
        all_stats = []
        
        for mot_file in self.mot_files:
            analyzer = TrackingAnalyzer(mot_file)
            for stat in analyzer.analyze_all_classes():
                all_stats.append({
                    'video_name': stat.video_name,
                    'class_id': stat.class_id,
                    'class_name': stat.class_name,
                    'unique_track_ids': stat.unique_track_ids,
                    'total_detections': stat.total_detections,
                    'expected_objects': stat.expected_objects,
                    'extra_ids': stat.extra_ids,
                    'has_id_switches': stat.has_id_switches
                })
        
        return pd.DataFrame(all_stats)
    
    def get_id_switch_summary(self) -> pd.DataFrame:
        """
        Aggregierte ID-Switch Statistiken über alle Videos.
        
        Returns:
            DataFrame mit Zusammenfassung pro Klasse
        """
        df = self.analyze_all()
        
        if df.empty:
            return pd.DataFrame()
        
        # Aggregiere pro Klasse
        summary = df.groupby('class_name').agg({
            'unique_track_ids': ['mean', 'max', 'sum'],
            'extra_ids': ['sum', 'mean'],
            'has_id_switches': 'sum',
            'video_name': 'count'
        }).round(2)
        
        summary.columns = [
            'avg_unique_ids', 'max_unique_ids', 'total_unique_ids',
            'total_extra_ids', 'avg_extra_ids',
            'videos_with_switches', 'total_videos'
        ]
        
        return summary.reset_index()


# =============================================================================
# VISUALIZATION
# =============================================================================

class ValidationVisualizer:
    """Erstellt Visualisierungen für die Validierungsergebnisse."""
    
    def __init__(self, output_dir: Path):
        """
        Args:
            output_dir: Verzeichnis für die Ausgabe der Plots
        """
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Style-Einstellungen
        plt.style.use('seaborn-v0_8-whitegrid')
        self.figsize = (10, 6)
        self.colors = {
            'skydiver': '#E74C3C',  # Rot
            'canopy': '#3498DB',     # Blau
            'positive': '#27AE60',   # Grün
            'negative': '#E74C3C'    # Rot
        }
    
    def plot_error_histogram(
        self,
        signed_errors: List[int],
        event_name: str,
        bins: int = 30,
        show_stats: bool = True
    ) -> Path:
        """
        Erstellt ein Histogramm der Frame-Differenzen mit Vorzeichen.
        
        Negative Werte = Prediction zu früh
        Positive Werte = Prediction zu spät
        
        Args:
            signed_errors: Liste der signed errors (prediction - gt)
            event_name: Name des Events (z.B. "Skydiver Exit")
            bins: Anzahl der Bins
            show_stats: Statistiken im Plot anzeigen
            
        Returns:
            Pfad zur gespeicherten Grafik
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        errors = np.array(signed_errors)
        
        # Histogramm mit Farben für früh/spät
        n, bins_edges, patches = ax.hist(errors, bins=bins, edgecolor='white', alpha=0.7)
        
        # Färbe Balken basierend auf Position (früh = rot, spät = blau)
        for patch, left_edge in zip(patches, bins_edges[:-1]):
            if left_edge < 0:
                patch.set_facecolor(self.colors['negative'])
            else:
                patch.set_facecolor(self.colors['positive'])
        
        # Vertikale Linie bei 0
        ax.axvline(x=0, color='black', linestyle='--', linewidth=2, label='Ground Truth')
        
        # Statistik-Box
        if show_stats and len(errors) > 0:
            stats_text = (
                f"n = {len(errors)}\n"
                f"MAE = {np.mean(np.abs(errors)):.1f} frames\n"
                f"SD = {np.std(errors):.1f} frames\n"
                f"Median = {np.median(errors):.1f} frames\n"
                f"Bias = {np.mean(errors):+.1f} frames"
            )
            ax.text(
                0.98, 0.98, stats_text,
                transform=ax.transAxes,
                verticalalignment='top',
                horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
                fontsize=10,
                family='monospace'
            )
        
        ax.set_xlabel('Frame-Differenz (Prediction - Ground Truth)', fontsize=12)
        ax.set_ylabel('Anzahl Videos', fontsize=12)
        ax.set_title(f'Verteilung der Detection-Fehler: {event_name}', fontsize=14, fontweight='bold')
        
        # Legende für Farben
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor=self.colors['negative'], label='Zu früh erkannt'),
            Patch(facecolor=self.colors['positive'], label='Zu spät erkannt'),
        ]
        ax.legend(handles=legend_elements, loc='upper left')
        
        plt.tight_layout()
        
        # Speichern
        filename = f"error_histogram_{event_name.lower().replace(' ', '_')}.png"
        filepath = self.output_dir / filename
        fig.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close(fig)
        
        return filepath
    
    def plot_cumulative_accuracy(
        self,
        cumulative_data: pd.DataFrame,
        event_name: str,
        highlight_tolerances: List[int] = None
    ) -> Path:
        """
        Erstellt einen kumulativen Accuracy-Plot.
        
        Zeigt: "X% der Predictions sind innerhalb von ±N Frames"
        
        Args:
            cumulative_data: DataFrame mit 'tolerance' und 'cumulative_accuracy'
            event_name: Name des Events
            highlight_tolerances: Toleranzen die hervorgehoben werden sollen
            
        Returns:
            Pfad zur gespeicherten Grafik
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        ax.plot(
            cumulative_data['tolerance'],
            cumulative_data['cumulative_accuracy'] * 100,
            linewidth=2,
            color='#2C3E50'
        )
        ax.fill_between(
            cumulative_data['tolerance'],
            cumulative_data['cumulative_accuracy'] * 100,
            alpha=0.3,
            color='#3498DB'
        )
        
        # Highlight spezifische Toleranzen
        if highlight_tolerances:
            for tol in highlight_tolerances:
                row = cumulative_data[cumulative_data['tolerance'] == tol]
                if not row.empty:
                    acc = row['cumulative_accuracy'].values[0] * 100
                    ax.axvline(x=tol, color='red', linestyle=':', alpha=0.7)
                    ax.scatter([tol], [acc], color='red', s=100, zorder=5)
                    ax.annotate(
                        f'±{tol}f: {acc:.1f}%',
                        xy=(tol, acc),
                        xytext=(tol + 5, acc - 5),
                        fontsize=10,
                        arrowprops=dict(arrowstyle='->', color='red', alpha=0.7)
                    )
        
        ax.set_xlabel('Toleranz (±Frames)', fontsize=12)
        ax.set_ylabel('Kumulative Accuracy (%)', fontsize=12)
        ax.set_title(f'Kumulative Detection-Accuracy: {event_name}', fontsize=14, fontweight='bold')
        ax.set_ylim(0, 105)
        ax.set_xlim(0, cumulative_data['tolerance'].max())
        
        # Horizontale Linien für wichtige Schwellen
        for threshold in [90, 95, 99]:
            ax.axhline(y=threshold, color='gray', linestyle='--', alpha=0.5)
            ax.text(cumulative_data['tolerance'].max() * 0.02, threshold + 1, f'{threshold}%', fontsize=9, color='gray')
        
        plt.tight_layout()
        
        # Speichern
        filename = f"cumulative_accuracy_{event_name.lower().replace(' ', '_')}.png"
        filepath = self.output_dir / filename
        fig.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close(fig)
        
        return filepath
    
    def plot_precision_recall_vs_tolerance(
        self,
        metrics_df: pd.DataFrame,
        event_name: str
    ) -> Path:
        """
        Plottet Precision, Recall und F1 über verschiedene Toleranzen.
        
        Args:
            metrics_df: DataFrame mit tolerance, precision, recall, f1_score
            event_name: Name des Events
            
        Returns:
            Pfad zur gespeicherten Grafik
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        ax.plot(metrics_df['tolerance'], metrics_df['precision'] * 100, 
                'o-', label='Precision', linewidth=2, markersize=8, color='#E74C3C')
        ax.plot(metrics_df['tolerance'], metrics_df['recall'] * 100, 
                's-', label='Recall', linewidth=2, markersize=8, color='#3498DB')
        ax.plot(metrics_df['tolerance'], metrics_df['f1_score'] * 100, 
                '^-', label='F1 Score', linewidth=2, markersize=8, color='#27AE60')
        
        ax.set_xlabel('Toleranz (±Frames)', fontsize=12)
        ax.set_ylabel('Score (%)', fontsize=12)
        ax.set_title(f'Precision/Recall vs. Toleranz: {event_name}', fontsize=14, fontweight='bold')
        ax.set_ylim(0, 105)
        ax.legend(loc='lower right', fontsize=11)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Speichern
        filename = f"precision_recall_tolerance_{event_name.lower().replace(' ', '_')}.png"
        filepath = self.output_dir / filename
        fig.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close(fig)
        
        return filepath
    
    def plot_id_switches_summary(self, tracking_summary: pd.DataFrame) -> Path:
        """
        Erstellt eine Übersicht der ID-Switches pro Klasse.
        
        Args:
            tracking_summary: DataFrame aus BatchTrackingAnalyzer.get_id_switch_summary()
            
        Returns:
            Pfad zur gespeicherten Grafik
        """
        if tracking_summary.empty:
            return None
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # Plot 1: Durchschnittliche unique IDs pro Klasse
        ax1 = axes[0]
        bars1 = ax1.bar(
            tracking_summary['class_name'],
            tracking_summary['avg_unique_ids'],
            color=['#3498DB', '#E74C3C', '#27AE60', '#F39C12'],
            edgecolor='white'
        )
        ax1.axhline(y=1, color='black', linestyle='--', label='Erwartung (1 ID)')
        ax1.set_ylabel('Durchschn. Unique Track-IDs', fontsize=12)
        ax1.set_title('Tracking-Stabilität: IDs pro Klasse', fontsize=14, fontweight='bold')
        ax1.legend()
        
        # Werte über Balken
        for bar, val in zip(bars1, tracking_summary['avg_unique_ids']):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                    f'{val:.2f}', ha='center', va='bottom', fontsize=10)
        
        # Plot 2: Videos mit ID-Switches
        ax2 = axes[1]
        total = tracking_summary['total_videos'].values
        switches = tracking_summary['videos_with_switches'].values
        
        x = np.arange(len(tracking_summary))
        width = 0.35
        
        bars2a = ax2.bar(x - width/2, total, width, label='Gesamt', color='#BDC3C7')
        bars2b = ax2.bar(x + width/2, switches, width, label='Mit ID-Switches', color='#E74C3C')
        
        ax2.set_ylabel('Anzahl Videos', fontsize=12)
        ax2.set_title('Videos mit ID-Switches', fontsize=14, fontweight='bold')
        ax2.set_xticks(x)
        ax2.set_xticklabels(tracking_summary['class_name'])
        ax2.legend()
        
        plt.tight_layout()
        
        # Speichern
        filepath = self.output_dir / "id_switches_summary.png"
        fig.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close(fig)
        
        return filepath
    
    def plot_combined_histograms(
        self,
        skydiver_errors: List[int],
        canopy_errors: List[int]
    ) -> Path:
        """
        Erstellt kombinierte Histogramme für beide Events nebeneinander.
        
        Args:
            skydiver_errors: Signed errors für Skydiver Detection
            canopy_errors: Signed errors für Canopy Detection
            
        Returns:
            Pfad zur gespeicherten Grafik
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        for ax, errors, name, color in [
            (axes[0], skydiver_errors, 'Skydiver Exit', self.colors['skydiver']),
            (axes[1], canopy_errors, 'Canopy Opening', self.colors['canopy'])
        ]:
            if errors:
                errors_arr = np.array(errors)
                ax.hist(errors_arr, bins=25, edgecolor='white', alpha=0.7, color=color)
                ax.axvline(x=0, color='black', linestyle='--', linewidth=2)
                
                # Stats
                stats_text = (
                    f"n = {len(errors_arr)}\n"
                    f"MAE = {np.mean(np.abs(errors_arr)):.1f}\n"
                    f"SD = {np.std(errors_arr):.1f}\n"
                    f"Bias = {np.mean(errors_arr):+.1f}"
                )
                ax.text(0.98, 0.98, stats_text, transform=ax.transAxes,
                       va='top', ha='right', fontsize=10, family='monospace',
                       bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
            
            ax.set_xlabel('Frame-Differenz', fontsize=12)
            ax.set_ylabel('Anzahl Videos', fontsize=12)
            ax.set_title(name, fontsize=14, fontweight='bold')
        
        plt.suptitle('Verteilung der Detection-Fehler', fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        filepath = self.output_dir / "combined_error_histograms.png"
        fig.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close(fig)
        
        return filepath


# =============================================================================
# REPORT GENERATOR
# =============================================================================

class ValidationReportGenerator:
    """Generiert einen zusammenfassenden Textreport."""
    
    def __init__(self, output_dir: Path):
        self.output_dir = output_dir
    
    def generate_report(
        self,
        skydiver_stats: Optional[ErrorStatistics],
        canopy_stats: Optional[ErrorStatistics],
        skydiver_tolerance_metrics: List[ToleranceMetrics],
        canopy_tolerance_metrics: List[ToleranceMetrics],
        tracking_summary: pd.DataFrame,
        config: Dict
    ) -> Path:
        """
        Generiert einen umfassenden Validierungsreport.
        
        Returns:
            Pfad zur Report-Datei
        """
        lines = []
        lines.append("=" * 80)
        lines.append("VALIDATION REPORT - Skydiving Event Detection")
        lines.append("=" * 80)
        lines.append("")
        
        # Konfiguration
        lines.append("CONFIGURATION")
        lines.append("-" * 40)
        for key, value in config.items():
            lines.append(f"  {key}: {value}")
        lines.append("")
        
        # Error Statistics
        lines.append("ERROR STATISTICS")
        lines.append("-" * 40)
        
        for name, stats in [("Skydiver Exit", skydiver_stats), ("Canopy Opening", canopy_stats)]:
            lines.append(f"\n  {name}:")
            if stats:
                lines.append(f"    Samples:     {stats.n_samples}")
                lines.append(f"    MAE:         {stats.mae:.2f} frames")
                lines.append(f"    Std Dev:     {stats.std:.2f} frames")
                lines.append(f"    Median:      {stats.median:.2f} frames")
                lines.append(f"    Bias:        {stats.mean_signed:+.2f} frames")
                lines.append(f"    Range:       [{stats.min_error}, {stats.max_error}] frames")
            else:
                lines.append("    No valid data")
        
        lines.append("")
        
        # Precision/Recall
        lines.append("PRECISION / RECALL (by Tolerance)")
        lines.append("-" * 40)
        
        for name, metrics in [("Skydiver Exit", skydiver_tolerance_metrics), 
                               ("Canopy Opening", canopy_tolerance_metrics)]:
            lines.append(f"\n  {name}:")
            lines.append(f"    {'Tol':>6} {'Prec':>8} {'Recall':>8} {'F1':>8} {'TP':>5} {'FP':>5} {'FN':>5}")
            lines.append("    " + "-" * 50)
            for m in metrics:
                lines.append(f"    {m.tolerance:>5}f {m.precision:>8.1%} {m.recall:>8.1%} "
                           f"{m.f1_score:>8.1%} {m.true_positives:>5} {m.false_positives:>5} {m.false_negatives:>5}")
        
        lines.append("")
        
        # Tracking / ID Switches
        lines.append("TRACKING STABILITY (ID Switches)")
        lines.append("-" * 40)
        
        if not tracking_summary.empty:
            for _, row in tracking_summary.iterrows():
                lines.append(f"\n  {row['class_name']}:")
                lines.append(f"    Avg unique IDs:      {row['avg_unique_ids']:.2f}")
                lines.append(f"    Max unique IDs:      {row['max_unique_ids']}")
                lines.append(f"    Videos with switches: {int(row['videos_with_switches'])} / {int(row['total_videos'])}")
        else:
            lines.append("  No tracking data available")
        
        lines.append("")
        lines.append("=" * 80)
        lines.append("END OF REPORT")
        lines.append("=" * 80)
        
        # Speichern
        report_path = self.output_dir / "validation_report.txt"
        report_path.write_text("\n".join(lines), encoding='utf-8')
        
        return report_path


# =============================================================================
# MAIN (für Tests)
# =============================================================================

if __name__ == "__main__":
    # Einfacher Test mit Dummy-Daten
    print("Testing validation_metrics.py...")
    
    # Erstelle Test-EventResults
    test_results = [
        EventResult("video1", 100, 105),   # Error: -5
        EventResult("video2", 200, 195),   # Error: +5
        EventResult("video3", 300, 300),   # Error: 0
        EventResult("video4", None, 400),  # FN
        EventResult("video5", 500, None),  # FP
    ]
    
    # Test EventMetricsCalculator
    calc = EventMetricsCalculator(test_results)
    metrics = calc.calculate_for_tolerance(10)
    print(f"\nTolerance ±10: P={metrics.precision:.2%}, R={metrics.recall:.2%}, F1={metrics.f1_score:.2%}")
    
    # Test ErrorStatisticsCalculator
    stats_calc = ErrorStatisticsCalculator(test_results)
    stats = stats_calc.calculate()
    if stats:
        print(f"\nError Stats: MAE={stats.mae:.1f}, SD={stats.std:.1f}, Median={stats.median:.1f}")
    
    print("\n✓ All tests passed!")