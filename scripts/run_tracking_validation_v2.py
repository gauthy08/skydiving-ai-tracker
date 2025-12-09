#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
run_tracking_validation_v2.py
=============================

Erweiterte Validierungs-Pipeline für Skydiving Event-Detection.

Features:
- Event-Detection mit YOLO + ByteTrack
- Precision/Recall mit konfigurierbaren Toleranzen
- Fehlerstatistiken: MAE, Standardabweichung, Median, Bias
- ID-Switch Analyse pro Klasse
- Visualisierungen: Histogramme, Kumulative Accuracy, P/R-Kurven
- Umfassender Validierungsreport

Autor: Thomas Gaube
Datum: Dezember 2024

Aufruf:
    python run_tracking_validation_v2.py \
        --model runs/baseline_model_202512072/weights/best.pt \
        --input-dir "path/to/videos" \
        --ground-truth "path/to/ground_truth.csv" \
        --conf 0.5 \
        --tolerances 10 15 30 60 \
        --skydiver-tolerance 30 \
        --canopy-tolerance 30
"""

import sys
import argparse
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Optional, Tuple
import warnings

# Unterdrücke Matplotlib-Warnungen
warnings.filterwarnings('ignore', category=UserWarning)

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

# Import des Metrics-Moduls (muss im gleichen Verzeichnis oder PYTHONPATH sein)
from validation_metrics import (
    EventResult,
    EventMetricsCalculator,
    ErrorStatisticsCalculator,
    TrackingAnalyzer,
    BatchTrackingAnalyzer,
    ValidationVisualizer,
    ValidationReportGenerator,
    ToleranceMetrics,
    ErrorStatistics
)


# =============================================================================
# CONSTANTS
# =============================================================================

VIDEO_EXTENSIONS = ['.mp4', '.avi', '.mov', '.mkv', '.MP4', '.AVI', '.MOV', '.MKV']

# Klassen-IDs (müssen mit dem trainierten Modell übereinstimmen)
CLASS_HELICOPTER = 0
CLASS_AIRCRAFT = 1
CLASS_SKYDIVER = 2
CLASS_CANOPY = 3

CLASS_NAMES = {
    CLASS_HELICOPTER: "Helicopter",
    CLASS_AIRCRAFT: "Aircraft",
    CLASS_SKYDIVER: "Skydiver",
    CLASS_CANOPY: "Canopy"
}


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def get_video_files(input_dir: Path) -> List[Path]:
    """Findet alle Video-Dateien im angegebenen Ordner (ohne Duplikate)."""
    extensions = {'.mp4', '.avi', '.mov', '.mkv'}
    return sorted([
        f for f in input_dir.iterdir()
        if f.is_file() and f.suffix.lower() in extensions
    ])


def load_ground_truth(gt_path: Path) -> Dict[str, Dict]:
    """
    Lädt Ground Truth CSV und gibt Dictionary zurück.
    
    Erwartetes Format:
        video_name,skydiver_frame,parachute_frame
        video1,150,890
        video2,120,920
    """
    if not gt_path.exists():
        print(f"⚠️ Ground Truth Datei nicht gefunden: {gt_path}")
        return {}
    
    df = pd.read_csv(gt_path)
    gt_dict = {}
    
    for _, row in df.iterrows():
        video_name = str(row['video_name'])
        skydiver_frame = int(row['skydiver_frame']) if pd.notna(row.get('skydiver_frame')) else None
        parachute_frame = int(row['parachute_frame']) if pd.notna(row.get('parachute_frame')) else None
        gt_dict[video_name] = {
            'skydiver_frame': skydiver_frame,
            'parachute_frame': parachute_frame
        }
    
    return gt_dict


def save_event_image(
    frame: np.ndarray,
    output_path: Path,
    video_name: str,
    event_type: str,
    frame_id: int,
    boxes: np.ndarray = None,
    confidences: np.ndarray = None,
    class_ids: np.ndarray = None
) -> Path:
    """Speichert ein Event-Bild mit Bounding Boxes und Confidence-Werten."""
    annotated_frame = frame.copy()
    
    colors = {
        CLASS_HELICOPTER: (255, 0, 0),    # Blau (BGR)
        CLASS_AIRCRAFT: (0, 255, 0),      # Grün
        CLASS_SKYDIVER: (0, 0, 255),      # Rot
        CLASS_CANOPY: (255, 255, 0)       # Cyan
    }
    
    if boxes is not None and confidences is not None and class_ids is not None:
        for box, conf, cls_id in zip(boxes, confidences, class_ids):
            x1, y1, x2, y2 = map(int, box)
            color = colors.get(cls_id, (255, 255, 255))
            
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
            
            label = f"{CLASS_NAMES.get(cls_id, f'Class{cls_id}')} {conf:.2f}"
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            label_y = y1 - 10 if y1 - 10 > 10 else y1 + 20
            
            cv2.rectangle(annotated_frame,
                         (x1, label_y - label_size[1] - 5),
                         (x1 + label_size[0], label_y + 5),
                         color, -1)
            cv2.putText(annotated_frame, label, (x1, label_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    filename = f"{video_name}_{event_type}_frame{frame_id}.jpg"
    filepath = output_path / filename
    cv2.imwrite(str(filepath), annotated_frame)
    return filepath


# =============================================================================
# VIDEO PROCESSING
# =============================================================================

class VideoProcessor:
    """
    Verarbeitet ein einzelnes Video mit YOLO + ByteTrack.
    Extrahiert Event-Frames und Tracking-Daten.
    """
    
    def __init__(
        self,
        model: YOLO,
        conf_threshold: float = 0.5,
        save_video: bool = False
    ):
        self.model = model
        self.conf_threshold = conf_threshold
        self.save_video = save_video
    
    def process(
        self,
        video_path: Path,
        output_dir: Path,
        ground_truth: Dict
    ) -> Optional[Dict]:
        """
        Verarbeitet ein Video und gibt Ergebnisse zurück.
        
        Returns:
            Dict mit allen Ergebnissen oder None bei Fehler
        """
        video_name = video_path.stem
        
        # Video öffnen
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print(f"❌ Fehler beim Öffnen: {video_path}")
            return None
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        gt = ground_truth.get(video_name, {})
        
        print(f"\n{'='*60}")
        print(f"📹 {video_name}")
        print(f"   {width}x{height} @ {fps:.1f} FPS | {total_frames} frames")
        print(f"   GT: Skydiver={gt.get('skydiver_frame')}, Canopy={gt.get('parachute_frame')}")
        
        # Output-Setup
        mot_dir = output_dir / "mot_data"
        mot_dir.mkdir(exist_ok=True)
        mot_file = open(mot_dir / f"{video_name}.txt", 'w')
        
        events_dir = output_dir / "event_images"
        events_dir.mkdir(exist_ok=True)
        
        out = None
        if self.save_video:
            videos_dir = output_dir / "videos"
            videos_dir.mkdir(exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(
                str(videos_dir / f"{video_name}_tracked.mp4"),
                fourcc, fps, (width, height)
            )
        
        # Event-Tracking Variablen
        first_skydiver = {'frame': None, 'image': None, 'boxes': None, 'confs': None, 'classes': None}
        first_canopy = {'frame': None, 'image': None, 'boxes': None, 'confs': None, 'classes': None}
        
        frame_id = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Tracking
            results = self.model.track(
                source=frame,
                tracker='bytetrack.yaml',
                conf=self.conf_threshold,
                persist=True,
                verbose=False
            )
            
            # Daten extrahieren
            if results[0].boxes is not None and results[0].boxes.id is not None:
                boxes = results[0].boxes.xyxy.cpu().numpy()
                track_ids = results[0].boxes.id.cpu().numpy().astype(int)
                confidences = results[0].boxes.conf.cpu().numpy()
                class_ids = results[0].boxes.cls.cpu().numpy().astype(int)
                
                # MOT-Format schreiben
                for box, track_id, conf, cls_id in zip(boxes, track_ids, confidences, class_ids):
                    x1, y1, x2, y2 = box
                    w, h = x2 - x1, y2 - y1
                    mot_file.write(f"{frame_id},{track_id},{x1:.2f},{y1:.2f},{w:.2f},{h:.2f},{conf:.4f},{cls_id},-1,-1\n")
                
                # Event Detection
                if first_skydiver['frame'] is None and CLASS_SKYDIVER in class_ids:
                    first_skydiver = {
                        'frame': frame_id,
                        'image': frame.copy(),
                        'boxes': boxes.copy(),
                        'confs': confidences.copy(),
                        'classes': class_ids.copy()
                    }
                    print(f"   ✓ Skydiver @ frame {frame_id}")
                
                if first_canopy['frame'] is None and CLASS_CANOPY in class_ids:
                    first_canopy = {
                        'frame': frame_id,
                        'image': frame.copy(),
                        'boxes': boxes.copy(),
                        'confs': confidences.copy(),
                        'classes': class_ids.copy()
                    }
                    print(f"   ✓ Canopy @ frame {frame_id}")
            
            # Video Output
            if out is not None:
                out.write(results[0].plot())
            
            frame_id += 1
            
            # Progress
            if frame_id % 200 == 0:
                print(f"   Frame {frame_id}/{total_frames} ({100*frame_id/total_frames:.0f}%)")
        
        cap.release()
        mot_file.close()
        if out:
            out.release()
        
        # Event-Bilder speichern
        if first_skydiver['image'] is not None:
            save_event_image(
                first_skydiver['image'], events_dir, video_name, "skydiver",
                first_skydiver['frame'], first_skydiver['boxes'],
                first_skydiver['confs'], first_skydiver['classes']
            )
        
        if first_canopy['image'] is not None:
            save_event_image(
                first_canopy['image'], events_dir, video_name, "canopy",
                first_canopy['frame'], first_canopy['boxes'],
                first_canopy['confs'], first_canopy['classes']
            )
        
        return {
            'video_name': video_name,
            'total_frames': total_frames,
            'fps': fps,
            'predicted_skydiver_frame': first_skydiver['frame'],
            'predicted_canopy_frame': first_canopy['frame'],
            'gt_skydiver_frame': gt.get('skydiver_frame'),
            'gt_canopy_frame': gt.get('parachute_frame')
        }


# =============================================================================
# VALIDATION PIPELINE
# =============================================================================

class ValidationPipeline:
    """
    Orchestriert die gesamte Validierung:
    - Video-Processing
    - Metrik-Berechnung
    - Visualisierung
    - Report-Generierung
    """
    
    def __init__(
        self,
        model_path: Path,
        conf_threshold: float = 0.5,
        save_videos: bool = False,
        tolerances: List[int] = None,
        skydiver_tolerance: int = 30,
        canopy_tolerance: int = 30
    ):
        """
        Args:
            model_path: Pfad zum YOLO-Modell
            conf_threshold: Confidence-Schwelle für Detection
            save_videos: Annotierte Videos speichern
            tolerances: Liste von Toleranzen für P/R-Analyse
            skydiver_tolerance: Default-Toleranz für Skydiver Event
            canopy_tolerance: Default-Toleranz für Canopy Event
        """
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.save_videos = save_videos
        self.tolerances = tolerances or [5, 10, 15, 20, 30, 45, 60, 90]
        self.skydiver_tolerance = skydiver_tolerance
        self.canopy_tolerance = canopy_tolerance
        
        # Model laden
        print(f"\n📦 Lade Modell: {model_path}")
        self.model = YOLO(str(model_path))
        self.processor = VideoProcessor(self.model, conf_threshold, save_videos)
    
    def run(
        self,
        video_dir: Path,
        ground_truth_path: Path,
        output_dir: Path,
        limit: int = None
    ) -> Dict:
        """
        Führt die komplette Validierung durch.
        
        Args:
            video_dir: Verzeichnis mit Videos
            ground_truth_path: Pfad zur Ground Truth CSV
            output_dir: Ausgabeverzeichnis
            limit: Optional - nur erste N Videos verarbeiten
            
        Returns:
            Dict mit allen Ergebnissen und Metriken
        """
        # Setup
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Ground Truth laden
        ground_truth = load_ground_truth(ground_truth_path)
        if not ground_truth:
            raise ValueError("Keine Ground Truth Daten gefunden!")
        
        # Videos finden
        video_files = get_video_files(video_dir)
        if not video_files:
            raise ValueError(f"Keine Videos gefunden in: {video_dir}")
        
        if limit:
            video_files = video_files[:limit]
        
        # Konfiguration ausgeben
        print(f"\n{'='*80}")
        print(f"🎬 VALIDATION PIPELINE")
        print(f"{'='*80}")
        print(f"   Videos: {len(video_files)}")
        print(f"   Ground Truth Einträge: {len(ground_truth)}")
        print(f"   Confidence Threshold: {self.conf_threshold}")
        print(f"   Toleranzen: {self.tolerances}")
        print(f"   Skydiver-Toleranz (default): ±{self.skydiver_tolerance} frames")
        print(f"   Canopy-Toleranz (default): ±{self.canopy_tolerance} frames")
        print(f"   Output: {output_dir}")
        
        # Videos verarbeiten
        results = []
        start_time = datetime.now()
        
        for i, video_path in enumerate(video_files, 1):
            print(f"\n[{i}/{len(video_files)}]", end="")
            
            try:
                result = self.processor.process(video_path, output_dir, ground_truth)
                if result:
                    results.append(result)
            except Exception as e:
                print(f"❌ Fehler bei {video_path.name}: {e}")
        
        processing_time = (datetime.now() - start_time).total_seconds()
        
        # Ergebnisse als DataFrame
        results_df = pd.DataFrame(results)
        
        # EventResults erstellen
        skydiver_events = [
            EventResult(
                video_name=r['video_name'],
                predicted_frame=r['predicted_skydiver_frame'],
                gt_frame=r['gt_skydiver_frame']
            )
            for r in results
        ]
        
        canopy_events = [
            EventResult(
                video_name=r['video_name'],
                predicted_frame=r['predicted_canopy_frame'],
                gt_frame=r['gt_canopy_frame']
            )
            for r in results
        ]
        
        # Metriken berechnen
        print(f"\n\n{'='*80}")
        print("📊 BERECHNE METRIKEN...")
        print(f"{'='*80}")
        
        metrics = self._calculate_all_metrics(
            skydiver_events, canopy_events, output_dir
        )
        
        # Visualisierungen erstellen
        print("\n📈 Erstelle Visualisierungen...")
        viz_paths = self._create_visualizations(
            skydiver_events, canopy_events, metrics, output_dir
        )
        
        # Report generieren
        print("📝 Generiere Report...")
        report_path = self._generate_report(metrics, output_dir)
        
        # CSVs speichern
        self._save_csv_outputs(results_df, skydiver_events, canopy_events, metrics, output_dir)
        
        # Zusammenfassung
        self._print_summary(metrics, processing_time, len(results))
        
        return {
            'results_df': results_df,
            'metrics': metrics,
            'visualization_paths': viz_paths,
            'report_path': report_path,
            'processing_time': processing_time
        }
    
    def _calculate_all_metrics(
        self,
        skydiver_events: List[EventResult],
        canopy_events: List[EventResult],
        output_dir: Path
    ) -> Dict:
        """Berechnet alle Metriken."""
        
        metrics = {}
        
        # Error Statistics
        skydiver_stats_calc = ErrorStatisticsCalculator(skydiver_events)
        canopy_stats_calc = ErrorStatisticsCalculator(canopy_events)
        
        metrics['skydiver_error_stats'] = skydiver_stats_calc.calculate()
        metrics['canopy_error_stats'] = canopy_stats_calc.calculate()
        
        # Cumulative Accuracy
        metrics['skydiver_cumulative'] = skydiver_stats_calc.get_cumulative_accuracy(max_tolerance=100)
        metrics['canopy_cumulative'] = canopy_stats_calc.get_cumulative_accuracy(max_tolerance=100)
        
        # Precision/Recall für verschiedene Toleranzen
        skydiver_metrics_calc = EventMetricsCalculator(skydiver_events)
        canopy_metrics_calc = EventMetricsCalculator(canopy_events)
        
        metrics['skydiver_tolerance_metrics'] = skydiver_metrics_calc.calculate_for_multiple_tolerances(self.tolerances)
        metrics['canopy_tolerance_metrics'] = canopy_metrics_calc.calculate_for_multiple_tolerances(self.tolerances)
        
        metrics['skydiver_tolerance_df'] = skydiver_metrics_calc.to_dataframe(self.tolerances)
        metrics['canopy_tolerance_df'] = canopy_metrics_calc.to_dataframe(self.tolerances)
        
        # Tracking Analysis (ID Switches)
        mot_dir = output_dir / "mot_data"
        if mot_dir.exists():
            batch_analyzer = BatchTrackingAnalyzer(mot_dir)
            metrics['tracking_details'] = batch_analyzer.analyze_all()
            metrics['tracking_summary'] = batch_analyzer.get_id_switch_summary()
        else:
            metrics['tracking_details'] = pd.DataFrame()
            metrics['tracking_summary'] = pd.DataFrame()
        
        # Signed Errors für Histogramme
        metrics['skydiver_signed_errors'] = [e.error for e in skydiver_events if e.error is not None]
        metrics['canopy_signed_errors'] = [e.error for e in canopy_events if e.error is not None]
        
        return metrics
    
    def _create_visualizations(
        self,
        skydiver_events: List[EventResult],
        canopy_events: List[EventResult],
        metrics: Dict,
        output_dir: Path
    ) -> Dict[str, Path]:
        """Erstellt alle Visualisierungen."""
        
        viz_dir = output_dir / "visualizations"
        visualizer = ValidationVisualizer(viz_dir)
        
        paths = {}
        
        # Error Histogramme
        if metrics['skydiver_signed_errors']:
            paths['skydiver_histogram'] = visualizer.plot_error_histogram(
                metrics['skydiver_signed_errors'], "Skydiver Exit"
            )
        
        if metrics['canopy_signed_errors']:
            paths['canopy_histogram'] = visualizer.plot_error_histogram(
                metrics['canopy_signed_errors'], "Canopy Opening"
            )
        
        # Kombiniertes Histogramm
        if metrics['skydiver_signed_errors'] or metrics['canopy_signed_errors']:
            paths['combined_histogram'] = visualizer.plot_combined_histograms(
                metrics['skydiver_signed_errors'],
                metrics['canopy_signed_errors']
            )
        
        # Kumulative Accuracy
        if not metrics['skydiver_cumulative'].empty:
            paths['skydiver_cumulative'] = visualizer.plot_cumulative_accuracy(
                metrics['skydiver_cumulative'], "Skydiver Exit",
                highlight_tolerances=[self.skydiver_tolerance, 15, 60]
            )
        
        if not metrics['canopy_cumulative'].empty:
            paths['canopy_cumulative'] = visualizer.plot_cumulative_accuracy(
                metrics['canopy_cumulative'], "Canopy Opening",
                highlight_tolerances=[self.canopy_tolerance, 15, 60]
            )
        
        # Precision/Recall vs Tolerance
        if not metrics['skydiver_tolerance_df'].empty:
            paths['skydiver_pr_curve'] = visualizer.plot_precision_recall_vs_tolerance(
                metrics['skydiver_tolerance_df'], "Skydiver Exit"
            )
        
        if not metrics['canopy_tolerance_df'].empty:
            paths['canopy_pr_curve'] = visualizer.plot_precision_recall_vs_tolerance(
                metrics['canopy_tolerance_df'], "Canopy Opening"
            )
        
        # ID Switches Summary
        if not metrics['tracking_summary'].empty:
            paths['id_switches'] = visualizer.plot_id_switches_summary(
                metrics['tracking_summary']
            )
        
        return paths
    
    def _generate_report(self, metrics: Dict, output_dir: Path) -> Path:
        """Generiert den Validierungsreport."""
        
        generator = ValidationReportGenerator(output_dir)
        
        config = {
            'Model': str(self.model_path),
            'Confidence Threshold': self.conf_threshold,
            'Tolerances Analyzed': self.tolerances,
            'Skydiver Default Tolerance': f"±{self.skydiver_tolerance} frames",
            'Canopy Default Tolerance': f"±{self.canopy_tolerance} frames",
            'Timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        
        return generator.generate_report(
            skydiver_stats=metrics['skydiver_error_stats'],
            canopy_stats=metrics['canopy_error_stats'],
            skydiver_tolerance_metrics=metrics['skydiver_tolerance_metrics'],
            canopy_tolerance_metrics=metrics['canopy_tolerance_metrics'],
            tracking_summary=metrics['tracking_summary'],
            config=config
        )
    
    def _save_csv_outputs(
        self,
        results_df: pd.DataFrame,
        skydiver_events: List[EventResult],
        canopy_events: List[EventResult],
        metrics: Dict,
        output_dir: Path
    ):
        """Speichert alle CSV-Dateien."""
        
        csv_dir = output_dir / "csv_data"
        csv_dir.mkdir(exist_ok=True)
        
        # Haupt-Ergebnisse
        results_df.to_csv(csv_dir / "raw_results.csv", index=False)
        
        # Detaillierte Ergebnisse mit Errors
        detailed_data = []
        for se, ce in zip(skydiver_events, canopy_events):
            detailed_data.append({
                'video_name': se.video_name,
                'skydiver_predicted': se.predicted_frame,
                'skydiver_gt': se.gt_frame,
                'skydiver_error': se.error,
                'skydiver_abs_error': se.absolute_error,
                'canopy_predicted': ce.predicted_frame,
                'canopy_gt': ce.gt_frame,
                'canopy_error': ce.error,
                'canopy_abs_error': ce.absolute_error
            })
        pd.DataFrame(detailed_data).to_csv(csv_dir / "detailed_results.csv", index=False)
        
        # Tolerance Metrics
        metrics['skydiver_tolerance_df'].to_csv(csv_dir / "skydiver_tolerance_metrics.csv", index=False)
        metrics['canopy_tolerance_df'].to_csv(csv_dir / "canopy_tolerance_metrics.csv", index=False)
        
        # Cumulative Accuracy
        metrics['skydiver_cumulative'].to_csv(csv_dir / "skydiver_cumulative_accuracy.csv", index=False)
        metrics['canopy_cumulative'].to_csv(csv_dir / "canopy_cumulative_accuracy.csv", index=False)
        
        # Tracking Details
        if not metrics['tracking_details'].empty:
            metrics['tracking_details'].to_csv(csv_dir / "tracking_details.csv", index=False)
        if not metrics['tracking_summary'].empty:
            metrics['tracking_summary'].to_csv(csv_dir / "tracking_summary.csv", index=False)
    
    def _print_summary(self, metrics: Dict, processing_time: float, n_videos: int):
        """Gibt eine Zusammenfassung aus."""
        
        print(f"\n\n{'='*80}")
        print("✅ VALIDATION COMPLETE")
        print(f"{'='*80}")
        
        print(f"\n📊 ERROR STATISTICS:")
        print(f"   {'Metric':<20} {'Skydiver':>12} {'Canopy':>12}")
        print(f"   {'-'*44}")
        
        sky = metrics['skydiver_error_stats']
        can = metrics['canopy_error_stats']
        
        if sky and can:
            print(f"   {'MAE (frames)':<20} {sky.mae:>12.1f} {can.mae:>12.1f}")
            print(f"   {'Std Dev':<20} {sky.std:>12.1f} {can.std:>12.1f}")
            print(f"   {'Median':<20} {sky.median:>12.1f} {can.median:>12.1f}")
            print(f"   {'Bias':<20} {sky.mean_signed:>+12.1f} {can.mean_signed:>+12.1f}")
        
        print(f"\n📈 PRECISION/RECALL @ Default Tolerances:")
        
        # Finde Metriken für Default-Toleranzen
        sky_default = next((m for m in metrics['skydiver_tolerance_metrics'] 
                           if m.tolerance == self.skydiver_tolerance), None)
        can_default = next((m for m in metrics['canopy_tolerance_metrics'] 
                           if m.tolerance == self.canopy_tolerance), None)
        
        if sky_default:
            print(f"   Skydiver (±{self.skydiver_tolerance}f): P={sky_default.precision:.1%}, R={sky_default.recall:.1%}, F1={sky_default.f1_score:.1%}")
        if can_default:
            print(f"   Canopy (±{self.canopy_tolerance}f): P={can_default.precision:.1%}, R={can_default.recall:.1%}, F1={can_default.f1_score:.1%}")
        
        print(f"\n🔗 ID SWITCHES:")
        if not metrics['tracking_summary'].empty:
            for _, row in metrics['tracking_summary'].iterrows():
                print(f"   {row['class_name']}: {int(row['videos_with_switches'])}/{int(row['total_videos'])} videos with extra IDs")
        
        print(f"\n⏱️ Processing: {processing_time/60:.1f} min ({processing_time/n_videos:.1f}s/video)")
        print(f"{'='*80}\n")


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Erweiterte Validierungs-Pipeline für Skydiving Event-Detection',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Beispiel:
    python run_tracking_validation_v2.py \\
        --model runs/baseline_model/weights/best.pt \\
        --input-dir "data/videos" \\
        --ground-truth "data/ground_truth.csv" \\
        --tolerances 10 15 30 60 \\
        --skydiver-tolerance 30 \\
        --canopy-tolerance 45
        """
    )
    
    # Pflicht-Argumente
    parser.add_argument('--model', type=str, required=True,
                        help='Pfad zum YOLO-Modell (.pt)')
    parser.add_argument('--input-dir', type=str, required=True,
                        help='Verzeichnis mit Videos')
    parser.add_argument('--ground-truth', type=str, required=True,
                        help='Pfad zur Ground Truth CSV')
    
    # Optionale Argumente
    parser.add_argument('--output-dir', type=str, default=None,
                        help='Output-Verzeichnis (default: results/validation_TIMESTAMP)')
    parser.add_argument('--conf', type=float, default=0.5,
                        help='Confidence Threshold für Detection (default: 0.5)')
    parser.add_argument('--tolerances', type=int, nargs='+', 
                        default=[5, 10, 15, 20, 30, 45, 60, 90],
                        help='Toleranz-Werte für P/R-Analyse (default: 5 10 15 20 30 45 60 90)')
    parser.add_argument('--skydiver-tolerance', type=int, default=30,
                        help='Default-Toleranz für Skydiver Event in Frames (default: 30)')
    parser.add_argument('--canopy-tolerance', type=int, default=30,
                        help='Default-Toleranz für Canopy Event in Frames (default: 30)')
    parser.add_argument('--save-video', action='store_true',
                        help='Annotierte Tracking-Videos speichern')
    parser.add_argument('--limit', type=int, default=None,
                        help='Nur erste N Videos verarbeiten')
    
    args = parser.parse_args()
    
    # Pfade validieren
    model_path = Path(args.model)
    if not model_path.exists():
        print(f"❌ Modell nicht gefunden: {model_path}")
        sys.exit(1)
    
    input_dir = Path(args.input_dir)
    if not input_dir.exists():
        print(f"❌ Video-Verzeichnis nicht gefunden: {input_dir}")
        sys.exit(1)
    
    gt_path = Path(args.ground_truth)
    if not gt_path.exists():
        print(f"❌ Ground Truth nicht gefunden: {gt_path}")
        sys.exit(1)
    
    # Output-Verzeichnis
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = Path("results") / f"validation_{timestamp}"
    
    # Pipeline ausführen
    pipeline = ValidationPipeline(
        model_path=model_path,
        conf_threshold=args.conf,
        save_videos=args.save_video,
        tolerances=args.tolerances,
        skydiver_tolerance=args.skydiver_tolerance,
        canopy_tolerance=args.canopy_tolerance
    )
    
    results = pipeline.run(
        video_dir=input_dir,
        ground_truth_path=gt_path,
        output_dir=output_dir,
        limit=args.limit
    )
    
    print(f"\n📁 Alle Ergebnisse in: {output_dir.absolute()}")


if __name__ == "__main__":
    main()