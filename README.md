# yt-drum-transcriber

YouTube-URL oder Audiodatei → MP3 + Schlagzeugnoten (Kick, Snare, Hi-Hat offen/zu,
Tom tief/mittel, Crash) als `.txt`, MusicXML, MIDI, LilyPond und PDF.
Optional: Liedtext per Whisper und die gesungene Melodie als eigenes Notenblatt
(`*_text_melodie.*`).

![Beispiel](https://img.shields.io/badge/output-txt%20%7C%20musicxml%20%7C%20midi%20%7C%20ly%20%7C%20pdf-blue)

## Funktionen

- **Trommelabgleich**: Onset-Erkennung + Multi-Label-Klassifikation (Kick, Snare,
  Hi-Hat offen/zu, Tomme, Crash), trainiert als Logistic Regression auf
  synthetisch erzeugten Trommelsamples – auch im Mix und unter verzerrten
  Gitarrenwänden belastbar (Benchmark: `evaluate.py`).
- **Quantisierung** auf ein Beat-Raster mit Sechzehntel-Slots und
  Downbeat-Ausrichtung; Taktzahlen, Taktarten-Erkennung.
- **Notenausgaben**: Text-Notenblatt, MusicXML (für MuseScore/Ableton/…);
  MIDI-Drumkit (GM Channel 9); LilyPond-Quelltext und gerendertes PDF.
- **Liedtext & Melodie**: Whisper transkribiert den Gesang, die Tonhöhenkurve
  (pyin) wird zur Vokal-Melodie als eigenes Blatt gesetzt; Wortzeiten steuern
  Silben und Zeilenumbrüche.
- **Handkorrektur in der UI**: Raster und Wörter im Formular bearbeiten,
  Notaten neu setzen; Korrekturen werden als JSON gesammelt (künftige
  Trainingsdaten).
- **Zwei Oberflächen**: Streamlit-UI (`app.py`) und CLI (`cli.py`).

## Installation

```bash
python3 -m venv venv
./venv/bin/pip install -r requirements.txt
```

Systemwerkzeuge:

- `ffmpeg` (Transcode)
- `yt-dlp` (Download; per pipx installieren, Update mit `pipx upgrade yt-dlp`)
- LilyPond (PDF-Rendering; wird über Env `LILYPOND`, `PATH` oder
  `LILYPOND_FALLBACK_PATHS` gesucht)

## Benutzung

```bash
./start.sh                                        # Streamlit-UI auf :8501

./venv/bin/python cli.py <youtube-url> --output-dir out
./venv/bin/python cli.py --audio-file lied.mp3 --name test --limit-sec 60
./venv/bin/python cli.py --audio-file lied.mp3 --lyrics            # + Text & Melodie
./venv/bin/python cli.py --audio-file lied.mp3 --lyrics-file text.txt  # bekannter Liedtext
./venv/bin/python cli.py --audio-file lied.mp3 --no-ml             # nur Heuristik
./venv/bin/python cli.py --selftest                  # synthetische Trommelspur
./venv/bin/python evaluate.py                        # Benchmark P/R/F1 je Instrument
```

`--output-dir` ist standardmäßig das aktuelle Verzeichnis – für Testläufe ein
eigenes Verzeichnis angeben.

## Ausgaben

| Datei               | Inhalt                                              |
|---------------------|-----------------------------------------------------|
| `*.mp3`             | Transcodierte Analyse-Audiospur                      |
| `*_trommel_noten.txt` | Notenblatt als Text + Liste der Schläge           |
| `*_trommel_noten.musicxml` | Trommel-Clef für Notenprogramme             |
| `*_trommel_noten.mid` | MIDI-Drumkit (GM Channel 9)                      |
| `*_trommel_noten.ly` / `.pdf` | LilyPond-Quelltext / gerendertes Blatt   |
| `*_text_melodie.*` | optional: Liedtext + gesungene Melodie als eigenes Blatt |

## Wie es funktioniert

1. `pipeline.py`: Download (yt-dlp), Transcode (ffmpeg → 22,05 kHz
   Analyse-WAV), Onset-Erkennung, Klassifikation, Quantisierung, Exporte,
   Whisper-Lyrics, Melodie-Extraktion (pyin).
2. `drum_ml.py`: Merkmale werden auf dem perkussiven HPSS-Anteil berechnet;
   der Klassifikator (StandardScaler + Logistic Regression) trainiert
   automatisch neu (~3 min), wenn sich `MODEL_VERSION` ändert. Klassenschwellen
   werden beim Training kalibriert.
3. `app.py` / `cli.py`: orchestrieren dieselbe Schrittfolge; die UI bietet
   zusätzlich das Korrektur-Formular.

## Wichtige Einstellungen (Env)

| Variable           | Wirkung                                        |
|--------------------|------------------------------------------------|
| `DRUM_MODEL_PATH`  | Modelldatei ablegen/laden                       |
| `DRUM_REL_GATE`    | relative Klassenschwelle (Vorgabe 0.5)           |
| `LILYPOND`         | Pfad zum LilyPond-Binary                        |
| `PORT`, `HOST`     | Streamlit-UI-Adresse                             |

## Bekannte Fallstricke

- Kick wird über den Schlegel-Anschlag (1–5 kHz) erkannt, nicht über den
  Tiefton-Körper (der sortiert HPSS als harmonisch aus).
- Whisper läuft mit `use_vad=False`: der VAD-Filter verwirft gesungenen Text
  über lauter Band komplett.
- Tonhöhensuche (pyin) beginnt nie unter C3, sonst rastet sie auf dem Bass ein.
- YouTube-Downloads mit HTTP 403: zuerst yt-dlp aktualisieren.