#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
threshold_optimizer.py
======================

Findet optimale Confidence-Thresholds für Skydiver und Canopy Detection.

Voraussetzung: MOT-Daten wurden mit niedrigem Threshold (z.B. 0.1) erzeugt.
Dieses Script filtert die MOT-Daten nachträglich und testet verschiedene
Thresholds ohne erneute Video-Verarbeitung.

Aufruf:
    python threshold_optimizer.py \
        --mot-dir results/validation_xxx/mot_data \
        --ground-truth data/ground_truth.csv \
        --skydiver-range 0.3 0.7 \
        --canopy-range 0.2 0.6 \
        --step 0.05

Autor: Thomas Gaube
Datum: Dezember 2024
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from validation_metrics import EventResult, EventMetricsCalculator, ErrorStatisticsCalculator


# =============================================================================
# CONSTANTS
# =============================================================================

CLASS_SKYDIVER = 2
CLASS_CANOPY = 3

CLASS_NAMES = {
    CLASS_SKYDIVER: "Skydiver",
    CLASS_CANOPY: "Canopy"
}


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class ThresholdRange:
    """Definiert Suchbereich für einen Threshold."""
    min_val: float
    max_val: float
    step: float
    
    def values(self) -> List[float]:
        """Gibt Liste aller Threshold-Werte im Bereich zurück."""
        vals = []
        current = self.min_val
        while current <= self.max_val + 1e-9:  # Float-Toleranz
            vals.append(round(current, 4))
            current += self.step
        return vals


@dataclass
class OptimizationResult:
    """Ergebnis der Threshold-Optimierung für ein Event."""
    event_type: str
    optimal_threshold_mae: float
    optimal_mae: float
    optimal_threshold_f1: float
    optimal_f1: float
    sweep_data: pd.DataFrame


# =============================================================================
# MOT EVENT EXTRACTOR
# =============================================================================

class MOTEventExtractor:
    """Extrahiert Events aus MOT-Daten mit konfigurierbarem Threshold."""
    
    MOT_COLUMNS = ['frame', 'track_id', 'x1', 'y1', 'w', 'h', 'conf', 'class_id', 'dummy1', 'dummy2']
    
    def __init__(self, mot_file: Path):
        self.video_name = mot_file.stem
        self.data = self._load(mot_file)
    
    def _load(self, mot_file: Path) -> Optional[pd.DataFrame]:
        """Lädt MOT-Format Daten."""
        if not mot_file.exists():
            return None
        try:
            df = pd.read_csv(mot_file, header=None, names=self.MOT_COLUMNS)
            return df
        except Exception as e:
            print(f"⚠ Fehler beim Laden von {mot_file}: {e}")
            return None
    
    def get_first_event_frame(self, class_id: int, min_conf: float) -> Optional[int]:
        """
        Findet ersten Frame wo class_id mit conf >= min_conf erscheint.
        
        Args:
            class_id: Klassen-ID (2=Skydiver, 3=Canopy)
            min_conf: Minimaler Confidence-Wert
            
        Returns:
            Frame-Nummer oder None wenn nicht gefunden
        """
        if self.data is None:
            return None
        
        filtered = self.data[
            (self.data['class_id'] == class_id) & 
            (self.data['conf'] >= min_conf)
        ]
        
        if filtered.empty:
            return None
        
        return int(filtered['frame'].min())


# =============================================================================
# THRESHOLD OPTIMIZER
# =============================================================================

class ThresholdOptimizer:
    """Optimiert Confidence-Thresholds basierend auf MOT-Daten."""
    
    def __init__(self, mot_dir: Path, ground_truth: Dict[str, Dict], tolerance: int = 30):
        """
        Args:
            mot_dir: Verzeichnis mit MOT-Format Dateien
            ground_truth: Dict {video_name: {'skydiver_frame': int, 'parachute_frame': int}}
            tolerance: Toleranz in Frames für Precision/Recall Berechnung
        """
        self.mot_dir = mot_dir
        self.ground_truth = ground_truth
        self.tolerance = tolerance
        
        # Lade alle MOT-Dateien
        self.extractors: Dict[str, MOTEventExtractor] = {}
        for mot_file in mot_dir.glob("*.txt"):
            video_name = mot_file.stem
            if video_name in ground_truth:  # Nur Videos mit GT
                self.extractors[video_name] = MOTEventExtractor(mot_file)
        
        print(f"📂 Geladen: {len(self.extractors)} Videos mit Ground Truth")
    
    def _get_event_results(self, class_id: int, threshold: float) -> List[EventResult]:
        """Erstellt EventResults für alle Videos bei gegebenem Threshold."""
        results = []
        
        gt_key = 'skydiver_frame' if class_id == CLASS_SKYDIVER else 'parachute_frame'
        
        for video_name, extractor in self.extractors.items():
            predicted = extractor.get_first_event_frame(class_id, threshold)
            gt_frame = self.ground_truth[video_name].get(gt_key)
            
            results.append(EventResult(
                video_name=video_name,
                predicted_frame=predicted,
                gt_frame=gt_frame
            ))
        
        return results
    
    def evaluate_threshold(self, class_id: int, threshold: float) -> Dict:
        """
        Berechnet Metriken für einen Threshold.
        
        Returns:
            Dict mit threshold, mae, std, precision, recall, f1
        """
        results = self._get_event_results(class_id, threshold)
        
        # Error Statistics (MAE, Std)
        stats_calc = ErrorStatisticsCalculator(results)
        stats = stats_calc.calculate()
        
        # Precision/Recall/F1
        metrics_calc = EventMetricsCalculator(results)
        tol_metrics = metrics_calc.calculate_for_tolerance(self.tolerance)
        
        return {
            'threshold': threshold,
            'mae': stats.mae if stats else float('nan'),
            'std': stats.std if stats else float('nan'),
            'median': stats.median if stats else float('nan'),
            'n_valid': stats.n_samples if stats else 0,
            'precision': tol_metrics.precision,
            'recall': tol_metrics.recall,
            'f1': tol_metrics.f1_score,
            'tp': tol_metrics.true_positives,
            'fp': tol_metrics.false_positives,
            'fn': tol_metrics.false_negatives
        }
    
    def sweep(self, class_id: int, threshold_range: ThresholdRange) -> pd.DataFrame:
        """
        Testet alle Thresholds im Bereich.
        
        Args:
            class_id: Klassen-ID
            threshold_range: Suchbereich
            
        Returns:
            DataFrame mit allen Metriken pro Threshold
        """
        event_name = CLASS_NAMES.get(class_id, f"Class_{class_id}")
        thresholds = threshold_range.values()
        
        print(f"\n🔍 Sweep {event_name}: {len(thresholds)} Thresholds "
              f"[{threshold_range.min_val} - {threshold_range.max_val}], step={threshold_range.step}")
        
        results = []
        for thresh in thresholds:
            metrics = self.evaluate_threshold(class_id, thresh)
            results.append(metrics)
        
        return pd.DataFrame(results)
    
    def find_optimal(self, class_id: int, threshold_range: ThresholdRange) -> OptimizationResult:
        """
        Findet optimale Thresholds nach MAE und F1.
        
        Args:
            class_id: Klassen-ID
            threshold_range: Suchbereich
            
        Returns:
            OptimizationResult mit beiden Optima
        """
        event_name = CLASS_NAMES.get(class_id, f"Class_{class_id}")
        sweep_df = self.sweep(class_id, threshold_range)
        
        # Optimal nach MAE (niedrigster Wert)
        valid_mae = sweep_df[sweep_df['mae'].notna()]
        if not valid_mae.empty:
            idx_mae = valid_mae['mae'].idxmin()
            opt_thresh_mae = valid_mae.loc[idx_mae, 'threshold']
            opt_mae = valid_mae.loc[idx_mae, 'mae']
        else:
            opt_thresh_mae, opt_mae = float('nan'), float('nan')
        
        # Optimal nach F1 (höchster Wert)
        idx_f1 = sweep_df['f1'].idxmax()
        opt_thresh_f1 = sweep_df.loc[idx_f1, 'threshold']
        opt_f1 = sweep_df.loc[idx_f1, 'f1']
        
        return OptimizationResult(
            event_type=event_name,
            optimal_threshold_mae=opt_thresh_mae,
            optimal_mae=opt_mae,
            optimal_threshold_f1=opt_thresh_f1,
            optimal_f1=opt_f1,
            sweep_data=sweep_df
        )


# =============================================================================
# VISUALIZATION
# =============================================================================

class ThresholdVisualizer:
    """Erstellt Visualisierungen für Threshold-Optimierung."""
    
    def __init__(self, output_dir: Path):
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def plot_sweep_curves(
        self, 
        skydiver_result: OptimizationResult, 
        canopy_result: OptimizationResult
    ) -> Path:
        """Erstellt kombinierte Plots für beide Events."""
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        for col, (result, color) in enumerate([
            (skydiver_result, '#E74C3C'),
            (canopy_result, '#3498DB')
        ]):
            df = result.sweep_data
            
            # MAE Plot (obere Reihe)
            ax_mae = axes[0, col]
            ax_mae.plot(df['threshold'], df['mae'], 'o-', color=color, linewidth=2, markersize=6)
            ax_mae.axvline(result.optimal_threshold_mae, color='green', linestyle='--', 
                          label=f'Optimal: {result.optimal_threshold_mae:.2f}')
            ax_mae.scatter([result.optimal_threshold_mae], [result.optimal_mae], 
                          color='green', s=150, zorder=5, marker='*')
            ax_mae.set_xlabel('Confidence Threshold')
            ax_mae.set_ylabel('MAE (Frames)')
            ax_mae.set_title(f'{result.event_type} - MAE\nOptimal: {result.optimal_threshold_mae:.2f} → MAE={result.optimal_mae:.1f}')
            ax_mae.legend()
            ax_mae.grid(True, alpha=0.3)
            
            # F1 Plot (untere Reihe)
            ax_f1 = axes[1, col]
            ax_f1.plot(df['threshold'], df['precision'], 's--', color='#9B59B6', 
                      linewidth=1.5, markersize=5, label='Precision', alpha=0.7)
            ax_f1.plot(df['threshold'], df['recall'], '^--', color='#F39C12', 
                      linewidth=1.5, markersize=5, label='Recall', alpha=0.7)
            ax_f1.plot(df['threshold'], df['f1'], 'o-', color=color, 
                      linewidth=2, markersize=6, label='F1')
            ax_f1.axvline(result.optimal_threshold_f1, color='green', linestyle='--')
            ax_f1.scatter([result.optimal_threshold_f1], [result.optimal_f1], 
                         color='green', s=150, zorder=5, marker='*')
            ax_f1.set_xlabel('Confidence Threshold')
            ax_f1.set_ylabel('Score')
            ax_f1.set_title(f'{result.event_type} - Precision/Recall/F1\nOptimal: {result.optimal_threshold_f1:.2f} → F1={result.optimal_f1:.1%}')
            ax_f1.legend(loc='lower left')
            ax_f1.grid(True, alpha=0.3)
            ax_f1.set_ylim(0, 1.05)
        
        plt.tight_layout()
        
        filepath = self.output_dir / "threshold_optimization.png"
        fig.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close(fig)
        
        return filepath
    
    def plot_single_event(self, result: OptimizationResult) -> Path:
        """Erstellt detaillierten Plot für ein einzelnes Event."""
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        df = result.sweep_data
        
        # MAE mit Fehlerbereich
        ax1.fill_between(df['threshold'], 
                        df['mae'] - df['std'], 
                        df['mae'] + df['std'], 
                        alpha=0.2, color='blue')
        ax1.plot(df['threshold'], df['mae'], 'o-', linewidth=2, markersize=6)
        ax1.axvline(result.optimal_threshold_mae, color='green', linestyle='--', linewidth=2)
        ax1.set_xlabel('Confidence Threshold', fontsize=12)
        ax1.set_ylabel('MAE ± Std (Frames)', fontsize=12)
        ax1.set_title(f'{result.event_type}: MAE vs Threshold', fontsize=14, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        
        # Precision/Recall/F1
        ax2.plot(df['threshold'], df['precision'], 's-', label='Precision', linewidth=2)
        ax2.plot(df['threshold'], df['recall'], '^-', label='Recall', linewidth=2)
        ax2.plot(df['threshold'], df['f1'], 'o-', label='F1', linewidth=2)
        ax2.axvline(result.optimal_threshold_f1, color='green', linestyle='--', linewidth=2)
        ax2.set_xlabel('Confidence Threshold', fontsize=12)
        ax2.set_ylabel('Score', fontsize=12)
        ax2.set_title(f'{result.event_type}: P/R/F1 vs Threshold', fontsize=14, fontweight='bold')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        ax2.set_ylim(0, 1.05)
        
        plt.tight_layout()
        
        filename = f"threshold_{result.event_type.lower()}.png"
        filepath = self.output_dir / filename
        fig.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close(fig)
        
        return filepath


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def load_ground_truth(gt_path: Path) -> Dict[str, Dict]:
    """Lädt Ground Truth CSV."""
    if not gt_path.exists():
        raise FileNotFoundError(f"Ground Truth nicht gefunden: {gt_path}")
    
    df = pd.read_csv(gt_path)
    gt_dict = {}
    
    for _, row in df.iterrows():
        video_name = str(row['video_name'])
        gt_dict[video_name] = {
            'skydiver_frame': int(row['skydiver_frame']) if pd.notna(row.get('skydiver_frame')) else None,
            'parachute_frame': int(row['parachute_frame']) if pd.notna(row.get('parachute_frame')) else None
        }
    
    return gt_dict


def print_results(skydiver: OptimizationResult, canopy: OptimizationResult):
    """Gibt formatierte Ergebnisse aus."""
    
    print(f"\n{'='*70}")
    print("📊 OPTIMIZATION RESULTS")
    print(f"{'='*70}")
    
    print(f"\n{'Event':<12} {'Metric':<8} {'Threshold':>10} {'Value':>12}")
    print("-" * 50)
    
    print(f"{'Skydiver':<12} {'MAE':<8} {skydiver.optimal_threshold_mae:>10.2f} {skydiver.optimal_mae:>10.1f} frames")
    print(f"{'Skydiver':<12} {'F1':<8} {skydiver.optimal_threshold_f1:>10.2f} {skydiver.optimal_f1:>10.1%}")
    print(f"{'Canopy':<12} {'MAE':<8} {canopy.optimal_threshold_mae:>10.2f} {canopy.optimal_mae:>10.1f} frames")
    print(f"{'Canopy':<12} {'F1':<8} {canopy.optimal_threshold_f1:>10.2f} {canopy.optimal_f1:>10.1%}")
    
    print(f"\n{'='*70}")
    print("💡 EMPFEHLUNG")
    print(f"{'='*70}")
    print(f"   Skydiver Threshold: {skydiver.optimal_threshold_mae:.2f} (nach MAE)")
    print(f"   Canopy Threshold:   {canopy.optimal_threshold_mae:.2f} (nach MAE)")
    print(f"{'='*70}\n")


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Optimiert Confidence-Thresholds für Skydiver und Canopy Detection',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Beispiel:
    python threshold_optimizer.py \\
        --mot-dir results/validation_xxx/mot_data \\
        --ground-truth data/ground_truth.csv \\
        --skydiver-range 0.3 0.7 \\
        --canopy-range 0.2 0.6 \\
        --step 0.05
        """
    )
    
    parser.add_argument('--mot-dir', type=str, required=True,
                        help='Verzeichnis mit MOT-Format Dateien')
    parser.add_argument('--ground-truth', type=str, required=True,
                        help='Pfad zur Ground Truth CSV')
    parser.add_argument('--skydiver-range', type=float, nargs=2, default=[0.1, 0.9],
                        metavar=('MIN', 'MAX'),
                        help='Threshold-Bereich für Skydiver (default: 0.1 0.9)')
    parser.add_argument('--canopy-range', type=float, nargs=2, default=[0.1, 0.9],
                        metavar=('MIN', 'MAX'),
                        help='Threshold-Bereich für Canopy (default: 0.1 0.9)')
    parser.add_argument('--step', type=float, default=0.05,
                        help='Schrittweite für Threshold-Suche (default: 0.05)')
    parser.add_argument('--tolerance', type=int, default=30,
                        help='Toleranz in Frames für P/R Berechnung (default: 30)')
    parser.add_argument('--output-dir', type=str, default='threshold_optimization',
                        help='Output-Verzeichnis (default: threshold_optimization)')
    
    args = parser.parse_args()
    
    # Pfade validieren
    mot_dir = Path(args.mot_dir)
    if not mot_dir.exists():
        print(f"❌ MOT-Verzeichnis nicht gefunden: {mot_dir}")
        return
    
    gt_path = Path(args.ground_truth)
    ground_truth = load_ground_truth(gt_path)
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Threshold Ranges
    skydiver_range = ThresholdRange(args.skydiver_range[0], args.skydiver_range[1], args.step)
    canopy_range = ThresholdRange(args.canopy_range[0], args.canopy_range[1], args.step)
    
    print(f"\n{'='*70}")
    print("🎯 THRESHOLD OPTIMIZER")
    print(f"{'='*70}")
    print(f"   MOT-Daten:      {mot_dir}")
    print(f"   Ground Truth:   {gt_path} ({len(ground_truth)} Videos)")
    print(f"   Toleranz:       ±{args.tolerance} Frames")
    print(f"   Skydiver Range: [{skydiver_range.min_val}, {skydiver_range.max_val}], step={skydiver_range.step}")
    print(f"   Canopy Range:   [{canopy_range.min_val}, {canopy_range.max_val}], step={canopy_range.step}")
    
    # Optimizer
    optimizer = ThresholdOptimizer(mot_dir, ground_truth, tolerance=args.tolerance)
    
    # Optimierung
    skydiver_result = optimizer.find_optimal(CLASS_SKYDIVER, skydiver_range)
    canopy_result = optimizer.find_optimal(CLASS_CANOPY, canopy_range)
    
    # Ergebnisse ausgeben
    print_results(skydiver_result, canopy_result)
    
    # Visualisierungen
    visualizer = ThresholdVisualizer(output_dir)
    
    combined_plot = visualizer.plot_sweep_curves(skydiver_result, canopy_result)
    print(f"📈 Plot gespeichert: {combined_plot}")
    
    sky_plot = visualizer.plot_single_event(skydiver_result)
    can_plot = visualizer.plot_single_event(canopy_result)
    print(f"📈 Einzelplots: {sky_plot.name}, {can_plot.name}")
    
    # CSV Export
    skydiver_result.sweep_data.to_csv(output_dir / "skydiver_sweep.csv", index=False)
    canopy_result.sweep_data.to_csv(output_dir / "canopy_sweep.csv", index=False)
    print(f"📄 CSVs gespeichert in: {output_dir}")
    
    # Summary CSV
    summary = pd.DataFrame([
        {'event': 'Skydiver', 'metric': 'MAE', 'optimal_threshold': skydiver_result.optimal_threshold_mae, 'value': skydiver_result.optimal_mae},
        {'event': 'Skydiver', 'metric': 'F1', 'optimal_threshold': skydiver_result.optimal_threshold_f1, 'value': skydiver_result.optimal_f1},
        {'event': 'Canopy', 'metric': 'MAE', 'optimal_threshold': canopy_result.optimal_threshold_mae, 'value': canopy_result.optimal_mae},
        {'event': 'Canopy', 'metric': 'F1', 'optimal_threshold': canopy_result.optimal_threshold_f1, 'value': canopy_result.optimal_f1},
    ])
    summary.to_csv(output_dir / "optimal_thresholds.csv", index=False)
    
    print(f"\n✅ Fertig! Alle Ergebnisse in: {output_dir.absolute()}")


if __name__ == "__main__":
    main()