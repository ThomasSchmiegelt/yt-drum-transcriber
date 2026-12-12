# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Projekt

YouTube-URL oder Audiodatei → MP3 + Schlagzeugnoten (Kick, Snare, Hi-Hat offen/zu, Tom tief/mittel, Crash) als .txt, MusicXML, MIDI, LilyPond und PDF. Optional Liedtext per Whisper und gesungene Melodie als eigenes Notenblatt (`*_text_melodie.*`).

Sprache: Code-Kommentare, UI-Texte und Ausgaben sind durchgehend deutsch — neue Texte ebenso.

Das Verzeichnis ist **kein Git-Repo**. Vor größeren Umbauten den Ist-Zustand sichern (insbesondere `drum_model.joblib`).

## Befehle

Alles läuft im lokalen venv (`python3 -m venv venv && ./venv/bin/pip install -r requirements.txt`). Systemtools: `ffmpeg`, `yt-dlp` (per pipx installiert, nicht im venv — Update mit `pipx upgrade yt-dlp`), LilyPond (gefunden über env `LILYPOND`, `PATH` oder `LILYPOND_FALLBACK_PATHS` in `pipeline.py`).

```bash
./start.sh                                   # Streamlit-UI auf :8501 (PORT/HOST per env)
./venv/bin/python cli.py <youtube-url> --output-dir out
./venv/bin/python cli.py --audio-file bespielmusik/short.mp3 --name test --limit-sec 60
./venv/bin/python cli.py --audio-file ... --lyrics            # + Text und Melodie
./venv/bin/python cli.py --audio-file ... --lyrics-file text.txt  # bekannter Liedtext statt Whisper-Wortlaut
./venv/bin/python cli.py --audio-file ... --no-ml             # nur Heuristik, zum Vergleich
./venv/bin/python cli.py --selftest          # synthetische Trommelspur klassifizieren
./venv/bin/python evaluate.py                # Benchmark: P/R/F1 je Instrument
```

`--output-dir` ist standardmäßig das aktuelle Verzeichnis — für Testläufe ein eigenes Verzeichnis angeben, sonst landen alle Ausgabedateien im Projektordner.

Es gibt keine Test-Suite und keinen Linter. `evaluate.py` ist der Qualitätsmaßstab mit drei Benchmarks (Groove pur / im Mix / unter verzerrter Gitarrenwand — der Metal-Fall ist der aussagekräftigste). Zusätzlich an einem echten Song aus `bespielmusik/` die Instrumentenverteilung auf Plausibilität prüfen (ein Rocksong ohne Kicks ist ein Fehler, egal was der Benchmark sagt). Nach Änderungen an der Notenausgabe das gerenderte PDF tatsächlich ansehen, nicht nur prüfen, ob LilyPond durchläuft.

## Architektur

- `pipeline.py` — gesamte Kernlogik: Download (`probe_url`/`download` via yt-dlp, gibt automatisch `--js-runtimes node` mit), Transcode (ffmpeg → Analyse-WAV mit 22050 Hz + MP3, Kopie nach `bespielmusik/`), `analyze` (Onsets + Klassifikation), `quantize` (Beat-Raster, 16tel-Slots, Downbeat-Ausrichtung), alle Exporter (`write_text`, `write_musicxml`, `write_midi`, `write_lilypond`, `render_lilypond_pdf`) sowie Lyrics (`transcribe_lyrics`, faster-whisper) und Melodie (`extract_pitch_curve`, `write_melody_lilypond`).
- `drum_ml.py` — Multi-Label-Klassifikator (StandardScaler + LogisticRegression), trainiert ausschließlich auf **synthetisch erzeugten** Trommelsamples (`gen_*`), Grooves, Musikbetten und Gitarrenwänden. Merkmale werden auf dem perkussiven HPSS-Anteil berechnet (`analysis_stft`). `label_frames` darf pro Onset mehrere Trommeln oder gar keine („kein Schlagzeug") liefern.
- `cli.py` und `app.py` (Streamlit) orchestrieren **jeweils eigenständig** dieselbe Schrittfolge über `pipeline` — Änderungen am Ablauf (neue Optionen, Ausgabedateien) müssen in beiden nachgezogen werden. `analyze` bekommt ein `args`-Objekt mit `delta`, `bpm`, `ml`; die UI baut dafür ein Ad-hoc-Objekt.
- Handkorrektur in der UI: `render_editor` zeigt Raster und Wörter als `st.data_editor` in einem Formular; „Noten neu setzen“ baut über `pipeline.grid_from_cells`/`words_from_rows` neu auf und ruft `write_outputs` (dieselbe Funktion wie nach der Analyse), ohne erneut zu analysieren. Kontext der Analyse (Taktart, Dateiname, Originalschläge) liegt in `st.session_state.ctx`. Jede Korrektur wird mit Original und korrigierter Fassung als JSON in `korrekturen/` abgelegt — gedacht als künftige echte Trainingsdaten (bisher nur synthetisch).
- `main.py` — nur Kompatibilitäts-Shim (re-exportiert `pipeline`, ruft `cli`). `evaluate.py` importiert `pipeline as main`.

Wichtige Zusammenhänge in `analyze`:
- Onset-Zeiten ohne Backtrack (sonst ~40 ms zu früh, Raster passt nicht), Klangmerkmale aber am zurückverfolgten Frame — darauf ist das Modell trainiert.
- Die Heuristik `classify_one` ist Fallback, wenn sklearn fehlt oder das Modell alle Onsets verwirft.

Modell-Lebenszyklus: `drum_ml.get_model()` lädt `drum_model.joblib` (oder env `DRUM_MODEL_PATH`) und trainiert automatisch neu (~3 min), wenn `bundle["version"] != MODEL_VERSION`. **`MODEL_VERSION` hochzählen, sobald sich Merkmale oder Trainingsdaten ändern.** Klassenschwellen werden beim Training auf Validierungsdaten kalibriert (`_calibrate_thresholds`), nicht von Hand gesetzt. Danach filtert `label_frames` noch unkalibriert: höchstens `MAX_LABELS` Trommeln je Onset, und jede muss mindestens `REL_GATE` (env `DRUM_REL_GATE`, Vorgabe 0.5) × die stärkste Wahrscheinlichkeit erreichen. Ist der Wert zu streng, fällt die leise Hi-Hat unter Kick oder Snare weg.

## Bekannte Fallstricke (gemessen)

- Kick wird über den Schlegel-Anschlag (1–5 kHz) erkannt, nicht über den Tiefton-Körper — den sortiert HPSS als harmonisch aus. Bereits verworfene Ansätze stehen als Kommentar in `drum_ml.py` (z. B. Transienten-Merkmal); nicht erneut versuchen.
- Vorgegebener Liedtext (`apply_known_lyrics`, UI-Textfeld bzw. `--lyrics-file`): Whisper läuft trotzdem und liefert die Zeitpunkte; beide Wortfolgen werden per Needleman-Wunsch abgeglichen. Kurze Wörter (≤ 3 Buchstaben) zählen nur bei exakter Gleichheit, sonst passt ein falscher Text zufällig. Fehlt ein Wort in Whispers Erkennung direkt vor einem langen Instrumentalteil, landet es womöglich hinter der Pause (das ist nicht eindeutig zu entscheiden). Zeilen und Abschnitte des Textes (`line_start`/`section` je Wort) steuern Zeilenumbrüche und `\sectionLabel` in beiden LilyPond-Blättern (`_line_breaks` → `_lily_staff_lines(breaks=…)`), nicht im MusicXML.
- Whisper läuft mit `use_vad=False`: der VAD-Filter verwirft gesungenen Text über lauter Band komplett. Vorgabemodell `medium` (`LYRICS_MODEL_DEFAULT`). Stimmentrennung nur für die Tonhöhe, nicht vor Whisper.
- Tonhöhensuche (pyin) nie unter C3 beginnen (`VOCAL_FMIN_NOTE`), sonst rastet sie auf dem Bass ein.
- Notenbild: Pausen werden metrisch zusammengefasst und leere Takte zu Mehrtaktpausen (`_split_duration`/`_bar_body`/`_lily_staff_lines`, für LilyPond und MusicXML gleich). Tiefe Melodien im Bassschlüssel. Im Melodie-Blatt braucht jede Note eine eigene Silbe bzw. `_`, und Wörter ohne Tonhöhe erben den Nachbarton (in Klammern), damit der Text zur .txt passt.
- YouTube-Downloads mit HTTP 403: zuerst yt-dlp aktualisieren, bevor am Code gesucht wird.
