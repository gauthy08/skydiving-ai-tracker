#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Lieste CVAT YOLO 1.1 Export aus source_dir ein, findet Bild/Label-Paare,
splittet in train/val und erzeugt datasets/first_yolo + data.yaml.

Aufruf:
  python scripts/prepare_cvat_yolo11.py \
    --source data/13_manuell_annotated_videos_20251108 \
    --dest datasets/first_yolo \
    --val-ratio 0.2
"""

from pathlib import Path
import shutil
import random
import argparse
import yaml

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

def read_class_names(source: Path):
    candidates = [source / "obj.names", source / "classes.txt"]
    for c in candidates:
        if c.exists():
            names = [ln.strip() for ln in c.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if names:
                return names
    # fallback: data.yaml im Export
    dy = source / "data.yaml"
    if dy.exists():
        data = yaml.safe_load(dy.read_text(encoding="utf-8"))
        names = data.get("names")
        if isinstance(names, dict):
            # in dict-Form {id: name} -> in Liste überführen
            names = [names[k] for k in sorted(names.keys(), key=lambda x: int(x))]
        return names
    raise FileNotFoundError("Klassennamen nicht gefunden (obj.names / classes.txt / data.yaml).")

def collect_pairs(source: Path):
    """
    Sucht YOLO-Labeldateien überall (nicht nur unter 'labels') und matched case-insensitive
    nach Dateistamm auf vorhandene Bilddateien. Ignoriert bekannte Metadateien.
    """
    ignore_exact = {"classes.txt", "obj.names", "data.yaml", "train.txt", "val.txt", "test.txt"}
    label_files = []
    for p in source.rglob("*.txt"):
        name = p.name.lower()
        if name in ignore_exact or name.startswith("readme"):
            continue
        label_files.append(p)

    # Bilder case-insensitive finden (egal ob .jpg/.JPG usw.)
    image_files = [p for p in source.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS]

    # Maps nach Dateistamm (ohne Endung). Bei Doppelungen gewinnt die erste gefundene Datei.
    lbl_map = {}
    for p in label_files:
        lbl_map.setdefault(p.stem, p)
    img_map = {}
    for p in image_files:
        img_map.setdefault(p.stem, p)

    stems = sorted(set(lbl_map.keys()) & set(img_map.keys()))
    pairs = [(img_map[s], lbl_map[s]) for s in stems]
    print(f"Gefundene Labeldateien: {len(label_files)}, Bilder: {len(image_files)}, Paare: {len(pairs)}")
    # Optionale Diagnose: zeige ein paar nicht gematchte Beispiele
    if not pairs:
        some_lbl = [str(p) for p in label_files[:5]]
        some_img = [str(p) for p in image_files[:5]]
        print("Beispiele Labels:", some_lbl)
        print("Beispiele Bilder:", some_img)
    return pairs


def copy_pairs(pairs, dest_images_dir: Path, dest_labels_dir: Path):
    dest_images_dir.mkdir(parents=True, exist_ok=True)
    dest_labels_dir.mkdir(parents=True, exist_ok=True)
    for img, lbl in pairs:
        shutil.copy2(img, dest_images_dir / img.name)
        shutil.copy2(lbl, dest_labels_dir / lbl.name)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=str, required=True, help="Pfad zum CVAT YOLO 1.1 Export")
    ap.add_argument("--dest", type=str, default="datasets/first_yolo", help="Zielbasisordner")
    ap.add_argument("--val-ratio", type=float, default=0.2, help="Anteil Validierung")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    source = Path(args.source).resolve()
    dest = Path(args.dest).resolve()

    assert source.exists(), f"Quelle existiert nicht: {source}"
    random.seed(args.seed)

    names = read_class_names(source)
    print(f"Gefundene Klassen ({len(names)}): {names}")

    pairs = collect_pairs(source)
    if not pairs:
        raise RuntimeError("Keine Bild/Label-Paare gefunden. Prüfe, ob 'labels' und Bilder vorhanden sind.")

    random.shuffle(pairs)
    n = len(pairs)
    n_val = max(1, int(n * args.val_ratio))
    val_pairs = pairs[:n_val]
    train_pairs = pairs[n_val:]
    print(f"Paare gesamt: {n} -> train: {len(train_pairs)} | val: {len(val_pairs)}")

    # Ordnerstruktur
    (dest / "images" / "train").mkdir(parents=True, exist_ok=True)
    (dest / "images" / "val").mkdir(parents=True, exist_ok=True)
    (dest / "labels" / "train").mkdir(parents=True, exist_ok=True)
    (dest / "labels" / "val").mkdir(parents=True, exist_ok=True)

    copy_pairs(train_pairs, dest / "images" / "train", dest / "labels" / "train")
    copy_pairs(val_pairs, dest / "images" / "val", dest / "labels" / "val")

    data_yaml = {
        "path": str(dest),            # Basis-Pfad
        "train": "images/train",
        "val": "images/val",
        "names": names                # Liste oder Dict beides ok
    }
    (dest / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print(f"Fertig. data.yaml geschrieben nach: {dest / 'data.yaml'}")

if __name__ == "__main__":
    main()
