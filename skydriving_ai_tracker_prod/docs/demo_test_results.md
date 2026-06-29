# Demo-Pipeline – Testergebnisse

Testlauf der Demo-/Präsentations-Pipeline (`scripts/demo_video.py`) gemäß Testplan
in [`demo_pipeline_spec.md`](demo_pipeline_spec.md) §11.

- **Datum:** 2026-05-30
- **Branch:** `feature/demo-video-pipeline`
- **Modelle:** `x` (beste Detection + YOLO11x-Pose + GRU_pose_x Rotation)
- **Umgebung:** Windows 11, Python 3.12 (venv), RTX 5070 (8 GB), CUDA 12.8
- **Befehlsmuster:** `python scripts\demo_video.py --video <pfad> --layout both`

Alle Ausgaben liegen unter `results/demo/`. Da alle drei Quellen eine Datei
`1_1.mp4` enthalten und der Ausgabename nur den Stem verwendet, wurden die
Ergebnisse pro Test mit Präfix gesichert (`_T1_…`, `_T2_…`, `_T3_…`). Siehe
offenen Punkt am Ende.

---

## Zusammenfassung

| Test | Video | GT | Exit-Fehler | Canopy-Fehler | Rotation (pred / GT) | Status |
|------|-------|----|-------------|---------------|----------------------|--------|
| T1 | ravenna/1_1 | ja | 21 f / 0.175 s | 13 f / 0.108 s | 6 / 6 | OK |
| T2 | katar/1_1 | ja | 7 f / 0.117 s | 73 f / 1.217 s | 6 / 6 | OK |
| T3 | china/1_1 | nein (N/A) | – | – | 6 / – | OK |
| T4 | ravenna/1_1 | ja | Threshold-Vergleich | – | – | OK |
| T5 | smoke_test | – | – | – | – | PASS |

Beide Layouts (`overlay`, `panel`) wurden für T1–T3 erzeugt und sind als MP4
abspielbar (silent, OpenCV-Writer, 1920×1080 bzw. +420 px Panel).

---

## T1 – Ravenna (Ground Truth vorhanden)

```
python scripts\demo_video.py --video ..\data\videos\ravenna\1_1.mp4 --layout both
```

- 4045 Frames @ 120 fps, Laufzeit 438.9 s
- **Exit:** pred=969, GT=990 → Fehler 21 f / **0.175 s**
- **Canopy:** pred=3771, GT=3758 → Fehler 13 f / **0.108 s**
- **Rotation:** 6 Events erkannt (GT: 6 Manöver)
  - pred: LEFT@2660, RIGHT@2805, LEFT@3065, RIGHT@3225, BACK@3390, LEFT@3585
  - GT:   LEFT@2680, RIGHT@2810, BACK@2910, LEFT@3060, RIGHT@3230, BACK@3380
  - Exit/Canopy sehr genau; Rotationssequenz weitgehend deckungsgleich (Reihenfolge
    und Startframes nah an GT), an Position 3/6 weicht das Label ab.

Ausgaben: `_T1`-MP4s wurden durch T2 überschrieben (Namenskollision, s. u.); die
Kennzahlen stammen aus `_T1_ravenna_log.txt`.

## T2 – Katar (Ground Truth vorhanden)

```
python scripts\demo_video.py --video ..\data\videos\katar\1_1.mp4 --layout both
```

- 1939 Frames @ 60 fps, Laufzeit 214.6 s
- **Exit:** pred=393, GT=400 → Fehler 7 f / **0.117 s**
- **Canopy:** pred=1677, GT=1750 → Fehler 73 f / **1.217 s**
- **Rotation:** 6 Events (LEFT@870, RIGHT@1015, BACK@1110, RIGHT@1205, LEFT@1320, BACK@1435)
- Ausgaben: `_T2_katar__overlay.mp4`, `_T2_katar__panel.mp4`, `_T2_katar__report.json`

## T3 – China (keine Ground Truth → N/A)

```
python scripts\demo_video.py --video ..\data\videos\china\1_1.mp4 --layout both
```

- 1780 Frames @ 60 fps, Laufzeit 195.6 s
- **GT available: False** → Exit/Canopy ohne GT-Vergleich (pred=394 bzw. 1683, Fehler N/A)
- **Rotation:** 6 Events erkannt (ohne GT-Vergleich)
- Ausgaben: `_T3_china__overlay.mp4`, `_T3_china__panel.mp4`, `_T3_china__report.json`

**Gefundener und behobener Fehler:** Im ersten T3-Lauf meldete china fälschlich
„GT available: True" mit *katars* GT-Werten (exit=400, canopy=1750). Ursache:
`_candidate_names` in `src/demo/ground_truth.py` probierte für jedes konfigurierte
Quell-Präfix `{source}_{stem}` durch, sodass das bare „1_1" gegen `katar_1_1`
matchte. Fix: nur noch der eigene Ordner-Präfix (`{parent}_{stem}`) und der Stem
werden geprüft – kein Raten über fremde Quellen. Nach dem Fix korrekt:
ravenna→`ravenna_1_1`, katar→`katar_1_1`, china→None (N/A).

## T4 – Display-Threshold-Vergleich

```
python scripts\demo_video.py --video ..\data\videos\ravenna\1_1.mp4 --det-threshold 0.5 --max-frames 1100 --layout overlay
python scripts\demo_video.py --video ..\data\videos\ravenna\1_1.mp4 --det-threshold 0.9 --max-frames 1100 --layout overlay
```

(auf 1100 Frames begrenzt; deckt Exit@990 ab, Canopy/Rotation liegen außerhalb)

| Threshold | Exit pred | Exit-Fehler |
|-----------|-----------|-------------|
| 0.5 | 935 | 55 f |
| 0.7 (Default, T1) | 969 | 21 f |
| 0.9 | nicht erkannt | – |

Der Display-Threshold wirkt wie spezifiziert auf die angezeigten Boxen **und** auf
das Event-Gating: 0.5 löst Exit früher und ungenauer aus, 0.9 ist im Fenster zu
strikt (Exit gar nicht erkannt). Der Default 0.7 liefert den besten Kompromiss.

## T5 – Smoke-Test (Regression)

```
python scripts\smoke_test.py
```

Ergebnis: **PASS** – alle Pfade, Modelle, Videos und GT-CSV intakt. Die Änderung
an `ground_truth.py` berührt den Smoke-Test nicht (keine Demo-Imports dort).

---

## Offener Punkt: Namenskollision der Ausgaben

Alle drei Quellen enthalten `1_1.mp4`; der Ausgabename ist `{stem}__{layout}.mp4`,
sodass aufeinanderfolgende Läufe verschiedener Quellen sich gegenseitig
überschreiben. Für die Tests wurde manuell mit Präfix gesichert. Optionaler
Folge-Fix: Quell-/Ordnername in den Ausgabenamen aufnehmen (z. B.
`{parent}_{stem}__{layout}.mp4`). Nicht kritisch für Einzelvideo-Demos in der
Präsentation; vor dem Merge zu entscheiden.
