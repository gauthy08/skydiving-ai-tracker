# Spezifikation – Demo / Presentation Video Pipeline

**Status:** FINAL v1.0 (eingefroren – Implementierung kann beginnen)
**Autor:** Thomas Gaube
**Zweck:** Werkzeug für die Masterarbeits-Präsentation, das ein einzelnes Video durch
alle „besten" Modelle der Pipeline schickt und die Ergebnisse visuell überlagert.

> Dieses Dokument wird zuerst finalisiert. Erst danach beginnt die Implementierung
> auf einem eigenen Branch (`feature/demo-video-pipeline`). Alle Änderungen sind
> **additiv** – bestehender Experiment-1/2-Code wird nicht verändert oder gebrochen.

---

## 1. Ziel

Ein CLI-Werkzeug, das

1. ein Video per Pfad entgegennimmt,
2. das beste YOLO-**Detection**-Modell anwendet und erkannte Klassen im Bild anzeigt,
3. **Events** (exit / canopy) erkennt, einblendet und – falls Ground-Truth vorhanden –
   den Fehler gegenüber GT zeigt,
4. das YOLO-**Pose**-Modell anwendet und Keypoints einblendet,
5. das beste **Rotation**-Modell anwendet, Rotationen einblendet und gegen GT vergleicht,
6. das Ergebnis als annotiertes **MP4** rendert (+ kurzer JSON-Report).

## 2. Scope

**In Scope**
- Einzelvideo-Verarbeitung (offline, gerendertes MP4).
- Zwei Visualisierungs-Layouts (siehe §6) zum direkten Vergleich.
- Beliebige Videos; Ground-Truth-Vergleich optional (nur wo GT existiert).
- Wiederverwendung bestehender Module (EventDetector, Rotation-Features + Postprocessing).

**Out of Scope**
- Echtzeit-Verarbeitung / Live-Kamera.
- Neutraining oder Änderung von Modellen.
- Änderungen an Experiment-1/2-Code, Configs, Ground-Truth-CSVs.
- Audio im Output (Render ist stumm – siehe Offene Punkte).

## 3. Eingabe (CLI)

```
python scripts/demo_video.py --video <pfad> [optionen]
```

| Option | Default | Beschreibung |
|---|---|---|
| `--video PATH` | (Pflicht) | Eingabevideo. |
| `--output PATH` | `results/demo/<name>__<layout>.mp4` | Ausgabepfad (Verzeichnis wird angelegt). |
| `--det-threshold FLOAT` | `0.7` | Anzeige-Schwelle für Detection-Klassen (anpassbar). |
| `--models {x,n}` | `x` | `x` = beste Genauigkeit (Default), `n` = schneller. |
| `--layout {overlay,panel,both}` | `both` | Welche Visualisierung(en) gerendert werden. |
| `--ground-truth PATH` | auto | GT-CSV; wird sonst aus Videoname/Quelle automatisch ermittelt. |
| `--max-frames INT` | (alle) | Optionales Limit für schnelle Tests. |
| `--no-pose` / `--no-rotation` | aus | Einzelne Stufen abschaltbar (für Debug/Tempo). |

## 4. Modelle (Default = „best" = x)

| Aufgabe | Default (x) | Alternative (n) | Quelle |
|---|---|---|---|
| Detection | `models/yolo_detection_x.pt` | `models/yolo_detection_n.pt` | experiment1.yaml |
| Pose | `models/yolo11x-pose.pt` | `models/yolo11n-pose.pt` | experiment2.yaml |
| Rotation | `GRU` (auf pose_x-Features) | `GRU` (pose_n) | experiment2.yaml, bestes Ergebnis lt. Thesis (~88 %) |

Modellpfade & Parameter werden aus einer neuen `configs/demo.yaml` geladen (verweist auf
dieselben Gewichte/Schwellen wie experiment1/2 – keine Hardcodes).

## 5. Verarbeitung (Zwei-Pass-Design)

Da die Rotation erst nach Betrachtung des ganzen Videos pro Frame ein Label liefern kann,
wird das Video zweimal durchlaufen:

**Pass 1 – Analyse (sammelt pro Frame Annotationen):**
1. **Detection + Tracking (Anzeige + Events):** `model.track(frame, conf=0.1, iou=0.7,
   imgsz=1280, tracker=bytetrack, persist=True)` mit dem gewählten Modellset (Default x)
   → `FrameDetections.from_yolo_results(...)`.
   - Anzeige-Filter: Boxen pro Klasse erst ab `--det-threshold` (Default 0.7) zeigen.
2. **Events:** `EventDetector.process_frame(...)` → exit-/canopy-Frame.
3. **Pose (Crop-Detection separat):** Für die Rotations-Pose-Crop läuft ein **zweiter,
   fixer** Detektor `yolo_detection_n` via `predict(frame, ...)` (frame-weise, **nicht**
   track) – exakt wie in Experiment 2. → `find_skydiver_box` → Crop (Padding 0.3) →
   Pose-Modell → Keypoints, zurückgerechnet auf Vollbild-Koordinaten (Logik aus
   `extract_features.py`). Dadurch sieht der Rotations-Klassifikator unabhängig vom
   Anzeige-Modellset identische Eingaben wie im Experiment. Die Pose-Inferenz speist
   zugleich das Overlay und die Rotations-Features (kein doppelter Pose-Forward-Pass).
   Begründung und Details siehe §13.
4. **Rotation:** 57-dim Features → Sliding Windows (size=30, stride=5), eingegrenzt auf
   die erkannte Freifall-Phase **Exit→Canopy** (kein GT, siehe §13.3) → GRU →
   5-stufiges Postprocessing → Rotationsevents (Typ + Frame-Bereich).

**Zwischen den Pässen – GT-Abgleich:**
- Events: `|Δframes|` und `|Δsekunden|` (fps aus Video) gegen GT-exit/-canopy.
- Rotation: erkannte Event-Sequenz vs. GT-Rotationsevents.

**Pass 2 – Render:** Frames erneut iterieren, gesammelte Annotationen einzeichnen,
als MP4 schreiben (ein File pro Layout).

## 6. Visualisierung (beide Layouts, danach vergleichen)

**A) Kombiniertes Overlay** – alles direkt auf dem Frame:
- Detection-Boxen + Klassenname + Conf.
- Pose-Skelett auf dem Skydiver.
- Event-Banner bei exit/canopy (inkl. GT-Fehler, falls vorhanden).
- Aktuelles Rotations-Label (z. B. „ROTATION: LEFT").

**B) Haupt-Frame + Info-Panel** – Frame links (Boxen + Keypoints), Panel rechts/unten:
- Frame-Nr. / Zeit.
- Liste erkannter Klassen.
- Event-Status: exit/canopy + GT-Fehler.
- Aktuelle Rotation + Rotationszähler; GT-Rotations-Zusammenfassung.

Beide werden gerendert; nach Sichtung entscheiden wir, welches Layout final ist.

## 7. Ground-Truth-Handling

- GT existiert nur für **katar** und **ravenna** (CSV-Dateien). Quelle/ID wird aus dem
  Videonamen abgeleitet (`katar_x_y`, `ravenna_x_y`) und die GT-Zeile nachgeschlagen
  (Wiederverwendung der bestehenden GT-Ladelogik aus `src/detection` / `src/rotation`).
- **Keine GT gefunden:** Tool läuft normal, zeigt Overlays, blendet beim Vergleich „GT: N/A".

## 8. Ausgabe

- `results/demo/<name>__overlay.mp4`
- `results/demo/<name>__panel.mp4`
- `results/demo/<name>__report.json` – Konfiguration, erkannte Events + Fehler,
  Rotationsevents, verwendete Modelle. (`results/` ist gitignored → keine Binär-Artefakte im Repo.)

## 9. Nicht-funktionale Anforderungen

- **Additiv & nicht-destruktiv:** nur neue Dateien (`src/demo/`, `scripts/demo_video.py`,
  `configs/demo.yaml`). Bestehende Module werden nur importiert, nicht geändert.
- `python scripts/smoke_test.py` bleibt grün.
- Konventionen: Englischer Code, Type-Hints, `pathlib`, alles config-getrieben, seed=42.
- Performance: x-Modelle sind langsam – akzeptabel, da Offline-Render.

## 10. Vorgeschlagene Datei-/Modulstruktur

```
configs/demo.yaml                 # Modellpfade, Schwellen, Viz-Parameter
scripts/demo_video.py             # CLI-Entry
src/demo/__init__.py
src/demo/pipeline.py              # Orchestrierung (Pass 1 Analyse → Annotationen + Summary)
src/demo/pose_overlay.py          # Pose-Crop-Inferenz + Rückprojektion (reuse extract_features-Logik)
src/demo/rotation_infer.py        # Einzelvideo-Rotationsinferenz (reuse Features + Postprocess)
src/demo/ground_truth.py          # GT-Lookup/Normalisierung (reuse vorhandener Loader)
src/demo/render.py                # Overlay- + Panel-Renderer
```

## 11. Testplan (gemeinsam, dokumentiert in `docs/demo_test_results.md`)

| # | Test | Erwartung |
|---|---|---|
| T1 | 1 ravenna-Video (GT vorhanden) | Beide MP4s rendern; Events mit GT-Fehler; Rotation sichtbar. |
| T2 | 1 katar-Video (Heli, GT vorhanden) | Verhalten inkl. bekannter Heli-Canopy-Verwechslung dokumentiert. |
| T3 | 1 china-Video (keine GT) | Läuft, „GT: N/A", rendert trotzdem. |
| T4 | `--det-threshold 0.5` vs `0.9` | Mehr / weniger angezeigte Boxen. |
| T5 | `smoke_test.py` | Bleibt grün (keine Regression). |

Test-Evidenz (Frame-Grabs + `report.json`) wird in `docs/demo_test_results.md` festgehalten.

## 12. Entscheidungen (eingefroren)

1. **Fehler-Terminologie:** Im Overlay „Fehler vs. GT" (absoluter Fehler `|Δ|` in
   Frames + Sekunden), **nicht** „MAE".
2. **GT-Rotationsformat:** Es werden die **Startframes** der Rotationen verwendet
   (Sequenz-Match nach Startframe). Detail-Abgleich am CSV beim Coden.
3. **Pose nur auf dem Skydiver** (Freefall-Phase) – Canopy bekommt keine Keypoints.
4. **Audio:** Output ist **stumm** (OpenCV-Writer) – für die Präsentation ausreichend.
5. **Sprache der Beschriftungen:** **Englisch** (Overlay + Panel).

## 13. Addendum (v1.1) – Experiment-Parität der Rotations-Pipeline

> Ergänzung nach v1.0. Ziel: Die Demo soll im Setup „möglichst gleich an den
> Experimenten" sein, damit dieselbe Pipeline später produktiv auf mehrere Videos
> angewendet werden kann. Rein additiv, keine Änderung an Experiment-1/2-Code.

### 13.1 Problem
In v1.0 wurde der Skydiver-Crop für die Pose-/Rotations-Features aus **demselben**
`.track()`-Lauf des gewählten Anzeige-Modellsets gezogen. Beim Set `x` heißt das:
Crop-Detection = `yolo_detection_x` + ByteTrack. Das beste Rotations-Modell
(`GRU_pose_x`) wurde in **Experiment 2** jedoch auf Features trainiert/evaluiert, die
mit einem **fixen** `yolo_detection_n` via `predict()` (frame-weise, kein Tracking) und
auf 1280 px extrahiert wurden. Detektor *und* Inferenz-Modus unterschieden sich also –
sichtbar als Abweichung zwischen gerendertem Demo-Video und
`visualize_predictions`-HTML-Report desselben Videos (z. B. `ravenna_3_7`).

### 13.2 Lösung – getrennte Crop-Detection (saubere Variante)
Die Crop-Detection für die Rotation wird vom Anzeige-/Event-Detektor **entkoppelt**:

| Zweck | Modell | Modus | Quelle der Werte |
|---|---|---|---|
| Anzeige-Boxen + Events (exit/canopy) | gewähltes Set (`x`/`n`), `.track()` | ByteTrack, `persist=True` | Experiment 1 |
| Rotations-Pose-Crop | **fix** `yolo_detection_n`, `predict()` | frame-weise, kein Tracking | Experiment 2 |

Damit ist die komplette Rotations-Feature-Strecke (Detektor → `find_skydiver_box` →
Fallback-Tracker → Crop+Padding → Pose → 57-dim Features) **bit-gleich** zu
`extract_features.py`. Pro Frame laufen jetzt zwei Detection-Pässe; der Mehraufwand ist
für einen Offline-Render akzeptabel und für Produktions-Parität gewollt.

Konfiguration (neu in `configs/demo.yaml`, Abschnitt `extraction`, spiegelt
`experiment2.yaml`):

```yaml
extraction:
  detection_model: "skydriving_ai_tracker_prod/models/yolo_detection_n.pt"  # fix
  detection_iou: 0.7
  detection_imgsz: 1280
  detection_tta: false
```

Die `det_kwargs` (`conf=min_detection_conf`, `iou`, `augment=detection_tta`, optional
`imgsz`) sind identisch zu `extract_features.process_video`.

### 13.3 Fenster-Bereich – Eingrenzung über erkannte Events (statt GT)
Experiment 2 beschränkt die Sliding-Windows auf den GT-Manöverbereich
(`buffer_before=60`, `buffer_after=30`). Die Demo kennt zur Inferenzzeit **keine GT**
(Produktionsfall), darf also nicht über GT eingrenzen.

**Diagnose (ravenna_3_7):** Mit *identischen* Experiment-2-Features (cached `.npz`,
`detection_n`+`pose_x`) liefert die Rotations-Inferenz über das **ganze Video** 5 Events
(inkl. eines Phantom-`RIGHT@3310` nach GT-Stop @3190), über den **GT-Bereich** dagegen
exakt die 6 Report-Events. Der gesamte Unterschied Demo↔Report ist also der
**Fenster-Bereich**, nicht der Detektor oder die Pose-Features. Ursache: Über die längere
Sequenz greifen `max_events=6` und der Same-Type-Merge des 5-stufigen Postprocessings
anders.

**Lösung (produktionsnah):** Die Demo grenzt die Rotations-Windows auf die **erkannte
Freifall-Phase** ein – `start_frame = erkannter Exit`, `end_frame = erkanntes Canopy`
(Fallback auf das ganze Video, falls ein Event fehlt). Das nutzt **nur erkannte Events**,
keine GT, und entspricht dem realen Deployment (Manöver passieren zwischen Absprung und
Schirmöffnung). Phantom-Events **außerhalb** der Freifall-Phase werden dadurch
unterdrückt. Liegt ein Phantom-Event – wie bei ravenna_3_7 (`RIGHT@3310` ∈ [855, 3438]) –
*innerhalb* der erkannten Freifall-Phase, bleibt es bestehen; eine vollständige
Reproduktion des GT-eingegrenzten Reports ist ohne GT bewusst **nicht** das Ziel.
