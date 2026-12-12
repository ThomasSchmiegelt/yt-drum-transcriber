#!/usr/bin/env python3
"""Kommandozeilen-Interface: YouTube-URL oder Datei -> MP3 + Trommelnoten.

Beispiel:  python cli.py https://youtu.be/dQw4w9WgXcQ --bpm 128 --output-dir out
           python cli.py --audio-file test.mp3 --name test
           python cli.py --selftest
"""

import argparse
from pathlib import Path

import pipeline as p


def main():
    ap = argparse.ArgumentParser(
        description="YouTube-Video laden, als MP3 speichern und Trommelnoten (Kick/Snare/Hi-Hat) extrahieren.",
        epilog="Beispiel:  python cli.py https://youtu.be/dQw4w9WgXcQ --bpm 128 --output-dir out",
    )
    ap.add_argument("url", nargs="?", help="YouTube-URL (oder --audio-file statt Url)")
    ap.add_argument("--audio-file", help="Lokale Audiodatei nehmen (statt YouTube-Download)")
    ap.add_argument("--output-dir", default=".", help="Zielordner (default: aktueller Ordner)")
    ap.add_argument("--name", default=None, help="Dateibasisname (default: Videotitel bzw. song)")
    ap.add_argument("--bpm", type=float, default=None, help="Tempo setzen (default: automatisch geschätzt)")
    ap.add_argument("--beats", type=int, default=4, help="Taktart: x/4 (default: 4)")
    ap.add_argument("--delta", type=float, default=0.06, help="Anschlag-Empfindlichkeit (kleiner = mehr Schläge, default: 0.06)")
    ap.add_argument("--limit-sec", type=float, default=None, help="Nur die ersten N Sekunden verarbeiten")
    ap.add_argument("--no-ml", action="store_true", help="Nur Heuristik nutzen (kein ML-Klassifikator)")
    ap.add_argument("--no-pdf", action="store_true", help="Kein LilyPond-PDF rendern")
    ap.add_argument("--lyrics", action="store_true", help="Text (Lyrics) per Speech-to-Text extrahieren und den Noten zuordnen")
    ap.add_argument("--lyrics-model", default=p.LYRICS_MODEL_DEFAULT,
                    choices=["tiny", "base", "small", "medium"],
                    help=f"Whisper-Modell (default: {p.LYRICS_MODEL_DEFAULT}; kleiner = schneller, aber "
                         f"bei Gesang über einer Band deutlich ungenauer)")
    ap.add_argument("--lyrics-lang", default=None, help="Sprache erzwingen, z. B. de, en (default: automatische Erkennung)")
    ap.add_argument("--lyrics-file", default=None,
                    help="Bekannten Liedtext aus dieser Textdatei nehmen (schaltet --lyrics ein). Whisper "
                         "liefert dann nur noch die Zeitpunkte, der Wortlaut kommt aus der Datei.")
    ap.add_argument("--text-melodie", action="store_true",
                    help="(nicht mehr nötig – Melodie läuft mit --lyrics automatisch mit)")
    ap.add_argument("--no-text-melodie", action="store_true",
                    help="Keine Melodie-Noten (Text + Tonhöhen) erzeugen")
    ap.add_argument("--no-copy-mp3", action="store_true",
                    help=f"MP3 nicht zusätzlich nach {p.MUSIC_DIR} kopieren")
    ap.add_argument("--selftest", action="store_true", help="Selbsttest mit synthetischer Trommelspur")
    args = ap.parse_args()
    args.ml = not args.no_ml
    lyrics_text = None
    if args.lyrics_file:
        lf = Path(args.lyrics_file).expanduser()
        if not lf.exists():
            raise SystemExit(f"Fehler: Textdatei nicht gefunden: {lf}")
        lyrics_text = lf.read_text(encoding="utf-8", errors="replace")
        args.lyrics = True
    # Die Melodie gehört zum Text dazu – sie läuft mit, sobald Lyrics erkannt werden.
    args.text_melodie = args.lyrics and not args.no_text_melodie

    if args.selftest:
        p.selftest()
        return

    if not args.url and not args.audio_file:
        ap.error("YouTube-URL oder --audio-file angeben (siehe --help).")

    outdir = Path(args.output_dir).expanduser()
    outdir.mkdir(parents=True, exist_ok=True)

    if args.audio_file:
        source = Path(args.audio_file).expanduser()
        if not source.exists():
            raise SystemExit(f"Fehler: Datei nicht gefunden: {source}")
        base = Path(args.name or source.stem).name
        print("[1/4] Lokale Audiodatei: " + str(source))
    else:
        print("[1/4] Lade Audio vom YouTube-Video ...")
        meta = p.probe_url(args.url)
        base = Path(args.name or p._safe_name(meta.get("title"), "song")).name
        source = p.download(args.url, outdir, progress_cb=lambda s: print("      " + s[:120]),
                            meta=meta)
        print("      heruntergeladen: " + str(source))
    source_duration = p.ffprobe_duration(source)

    wav_path = outdir / f".{base}_analyze.wav"
    mp3_path = outdir / f"{base}.mp3"
    print("[2/4] Erstelle MP3 + Analyse-Datei (ffmpeg) ...")
    if source.resolve() == mp3_path.resolve():
        # ffmpeg würde die Quelle beim Schreiben abschneiden – hier ist nichts zu tun
        print("      MP3: " + str(mp3_path) + " (ist bereits die Quelldatei)")
    else:
        p.to_mp3(source, mp3_path, args.limit_sec)
        print("      MP3: " + str(mp3_path))
    p.to_wav(source, wav_path, args.limit_sec)
    library_mp3 = None
    if not args.no_copy_mp3:
        library_mp3 = p.save_to_library(mp3_path)
        if library_mp3.resolve() != mp3_path.resolve():
            print("      Kopie in der Sammlung: " + str(library_mp3))

    print("[3/4] Analysiere Audio (Onset-Erkennung + Instrumenten-Klassifikation) ...")
    y = p.load_audio(wav_path, args.limit_sec)
    result = p.analyze(y, args)
    if result is None:
        raise SystemExit("Fehler: Keine Trommelanschläge erkannt. Versuche kleineres --delta (z.B. 0.04) oder anderes --bpm.")
    grid = p.quantize(result, args.beats)
    print("      " + p.coverage_text(result, source_duration))
    warn = p.coverage_warning(result, source_duration)
    if warn:
        print("      ACHTUNG: " + warn)

    lyrics, lyrics_info = None, None
    words_raw = None
    if args.lyrics:
        print(f"[+ ] Extrahiere Lyrics via Whisper (Modell: {args.lyrics_model}) ...")
        lyr = p.transcribe_lyrics(
            wav_path, model_name=args.lyrics_model,
            language=args.lyrics_lang, progress_cb=lambda s: print("      " + s))
        words_raw = lyr["words"]
        print(f"      {len(words_raw)} Wörter erkannt ({lyr['language']} {lyr['language_probability']:.0%})")
        lyrics_info = (f"Sprache: {lyr['language']} ({lyr['language_probability']:.0%})  ·  "
                       f"Whisper-Modell: {args.lyrics_model}")
        if lyrics_text:
            words_raw, known = p.apply_known_lyrics(words_raw, lyrics_text)
            print("      " + ("" if known["ok"] else "ACHTUNG: ") + p.known_lyrics_info(known))
            lyrics_info += "  ·  " + p.known_lyrics_info(known)
        lyrics = p.align_words_to_notes(words_raw, result, args.beats)

    words_melody, melodie_info = None, None
    if args.text_melodie and words_raw:
        print("[+ ] Bestimme die gesungenen Tonhöhen (Stimmentrennung + Pyin) ...")
        pitch = p.extract_pitch_curve(y, progress_cb=lambda s: print("      " + s))
        words_melody = p.align_words_to_melody(words_raw, pitch)
        n_ok = sum(1 for w in words_melody if w["note"])
        melodie_info = f"{n_ok}/{len(words_melody)} Wörter mit Tonhöhe (Bereich C3–C6)"
        print("      " + melodie_info)

    print("[4/4] Schreibe Noten-Dateien ...")
    txt_path = outdir / f"{base}_trommel_noten.txt"
    xml_path = outdir / f"{base}_trommel_noten.musicxml"
    mid_path = outdir / f"{base}_trommel_noten.mid"
    ly_path = outdir / f"{base}_trommel_noten.ly"
    p.write_text(txt_path, args.url or str(source), result, grid, args.beats,
                 lyrics=lyrics, lyrics_info=lyrics_info)
    p.write_musicxml(xml_path, grid, args.beats, result["bpm"])
    p.write_midi(mid_path, grid, args.beats, result["bpm"])
    p.write_lilypond(ly_path, grid, args.beats, result["bpm"], lyrics=lyrics)

    mel_txt, mel_ly, mel_pdf = None, None, None
    if words_melody:
        mel_txt = outdir / f"{base}_text_melodie.txt"
        mel_ly = outdir / f"{base}_text_melodie.ly"
        p.write_text_melody(mel_txt, args.url or str(source), words_melody,
                            result["bpm"], args.beats, info=melodie_info)
        if p.write_melody_lilypond(mel_ly, words_melody, result, args.beats, result["bpm"]):
            if not args.no_pdf:
                mel_pdf = p.render_lilypond_pdf(mel_ly, outdir / f"{base}_text_melodie.pdf")
        else:
            mel_ly.unlink(missing_ok=True)
            mel_ly = None

    pdf_path = None if args.no_pdf else p.render_lilypond_pdf(ly_path, outdir / f"{base}_trommel_noten.pdf")
    if not args.no_pdf and not pdf_path:
        print(f"      Hinweis: PDF übersprungen "
              f"({'LilyPond nicht gefunden' if not p.find_lilypond() else '(Render fehlgeschlagen)'})")
    wav_path.unlink(missing_ok=True)

    counts = {}
    for evs in grid.values():
        for ev in evs:
            counts[ev["label"]] = counts.get(ev["label"], 0) + 1
    summary = ", ".join(f"{p.NAMES_DE[k]}: {v}" for k, v in counts.items())
    print()
    print("=" * 60)
    print("FERTIG")
    print(f"  Tempo: {result['bpm']:.0f} BPM" + (" (geschätzt)" if result["bpm_estimated"] else ""))
    print(f"  Schläge: {summary}")
    print()
    print("  Dateien:")
    files = (mp3_path, txt_path, xml_path, mid_path, ly_path)
    if pdf_path:
        files = files + (pdf_path,)
    if mel_txt:
        files = files + (mel_txt,)
        if mel_ly:
            files = files + (mel_ly,)
        if mel_pdf:
            files = files + (mel_pdf,)
    for fpath in files:
        print("    " + str(fpath))
    print()
    if library_mp3:
        print("    " + str(library_mp3) + "   (Kopie in der Sammlung)")
    print()
    print("  MP3         -> anhören")
    print("  .txt        -> Notenblatt + Schläge-Liste")
    print("  .musicxml   -> öffnen in MuseScore/Ableton (Trommel-Clef)")
    print("  .mid        -> MIDI-Drumkit (GM Channel 9)")
    print("  .ly         -> LilyPond-Quelltext (Drum-Staff)")
    if pdf_path:
        print("  .pdf        -> gerendertes Notenblatt (LilyPond)")
    if mel_txt:
        print("  _text_melodie* -> Zusatz: nur Text + Tonhöhen-Melodie (Vokalnoten)")
    print("=" * 60)


if __name__ == "__main__":
    main()
