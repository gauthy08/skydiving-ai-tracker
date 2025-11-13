#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
YOLOv8n Training mit manuellem W&B Logging
"""

import os
import argparse
import torch
from ultralytics import YOLO
import wandb
from pathlib import Path
import pandas as pd

def log_results_to_wandb(results_csv: Path):
    """Liest results.csv und loggt alle Metriken zu W&B"""
    if not results_csv.exists():
        return
    
    df = pd.read_csv(results_csv)
    df = df.apply(pd.to_numeric, errors='ignore')  # Convert to numbers
    
    for idx, row in df.iterrows():
        epoch = int(row.get('epoch', idx))
        
        # Erstelle dict mit allen Metriken
        metrics = {}
        for col in df.columns:
            if col != 'epoch' and pd.notna(row[col]):
                # W&B mag keine Leerzeichen in Metric-Namen
                clean_name = col.strip().replace(' ', '_')
                metrics[clean_name] = float(row[col])
        
        wandb.log(metrics, step=epoch)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default="datasets/first_yolo/data.yaml")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=-1)
    ap.add_argument("--model", type=str, default="yolov8n.pt")
    ap.add_argument("--project", type=str, default="runs")
    ap.add_argument("--name", type=str, default="first_yolo")
    ap.add_argument("--wandb-project", type=str, default="masterarbeit-skydiving")
    ap.add_argument("--wandb-name", type=str, default=None)
    args = ap.parse_args()

    # W&B manuell initialisieren
    wandb.init(
        project=args.wandb_project,
        name=args.wandb_name or args.name,
        config={
            "model": args.model,
            "epochs": args.epochs,
            "imgsz": args.imgsz,
            "batch": args.batch,
            "architecture": "YOLOv8n"
        }
    )
    
    # Device detection
    device = 0 if torch.cuda.is_available() else "cpu"
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"Training on: {device_name}", flush=True)
    
    model = YOLO(args.model)
    
    # Training OHNE W&B (wir loggen manuell)
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=max(2, os.cpu_count()//2),
        #cache="disk",
        cache=False,
        device=device,
        project=args.project,
        name=args.name,
        plots=True,
        save_period=5
    )
    
    # Nach Training: CSV zu W&B hochladen
    results_csv = Path(results.save_dir) / "results.csv"
    print(f"\n📊 Logging results from {results_csv} to W&B...")
    log_results_to_wandb(results_csv)
    
    # Plots als Images hochladen
    plots_dir = Path(results.save_dir)
    for plot_file in plots_dir.glob("*.png"):
        wandb.log({f"plots/{plot_file.stem}": wandb.Image(str(plot_file))})
    
    # Confusion Matrix
    confusion_matrix = plots_dir / "confusion_matrix.png"
    if confusion_matrix.exists():
        wandb.log({"confusion_matrix": wandb.Image(str(confusion_matrix))})
    
    wandb.finish()
    print("✅ W&B logging completed!")

if __name__ == "__main__":
    main()