#!/usr/bin/env python3
"""Kompatibilitäts-Shim.

Die Pipeline wurde in Module aufgeteilt:
  pipeline.py -> Kernlogik (Download, Transcode, Analyse, Exporte, LilyPond)
  cli.py      -> Kommandozeilen (python cli.py <url> ...)

Dieser Dateiname bleibt für Aufrufe wie `python main.py ...` erhalten.
Neuer Code sollte `pipeline` (Kern) bzw. `cli` (CLI) importieren.
"""

# Kern-API weiterhin über `import main` verfügbar (z. B. für alter Code):
from pipeline import *  # noqa: F401,F403
from pipeline import (  # noqa: F401  (explizit für Typer-Tools/IDE)
    SR, HOP, N_FFT, DIV, SUB_PER_BEAT,
    EVENT_ORDER, NAMES_DE, MIDI_NOTES, XML_PITCH, LILY_NOTES, CHARS,
    find_tool, download, ffprobe_duration, to_wav, to_mp3, load_audio,
    band_ratios, classify_one, analyze, quantize,
    write_musicxml, write_lilypond, write_midi, write_text, selftest,
    find_lilypond, render_lilypond_pdf,
)


def main():
    from cli import main as cli_main
    cli_main()


if __name__ == "__main__":
    main()
