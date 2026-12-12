#!/usr/bin/env python3
"""Streamlit-UI fuer den YouTube-Trommelnoten-Transkriptor."""

import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

import pipeline as drum

st.set_page_config(page_title="Trommelnoten-Transkriptor", page_icon="🥁", layout="wide")

st.title("🥁 YouTube → Trommelnoten")
st.caption("Lade ein Video oder eine Audiodatei, erhalte MP3 + Noten (MusicXML / MIDI / Text) mit Kick, Snare, Hi-Hat, Toms und Crash.")

# ---------------------------------------------------------------- Eingabe
col_src, col_opts = st.columns([3, 2])

with col_src:
    mode = st.radio("Quelle", ["YouTube-URL", "Datei-Upload"], horizontal=True)
    if mode == "YouTube-URL":
        url = st.text_input("YouTube-URL", placeholder="https://youtu.be/...")
        uploaded = None
    else:
        url = None
        uploaded = st.file_uploader("Audio-/Videodatei", type=["mp3", "wav", "m4a", "ogg", "flac", "mp4", "mkv", "webm"])

with col_opts:
    name = st.text_input("Dateiname (ohne Endung)", value="song")
    bpm_mode = st.radio("Tempo", ["Automatisch schätzen", "Manuell"], horizontal=True)
    if bpm_mode == "Manuell":
        bpm = st.number_input("BPM", min_value=40, max_value=220, value=120, step=1)
    else:
        bpm = None
    beats = st.selectbox("Taktart", [2, 3, 4, 6], index=2, format_func=lambda b: f"{b}/4")
    delta = st.slider("Empfindlichkeit (kleiner = mehr Schläge)", min_value=0.02, max_value=0.15, value=0.06, step=0.01)
    limit_sec = st.number_input("Nur erste N Sekunden (0 = ganzes Lied)", min_value=0, value=0, step=5)
    ml = st.toggle("ML-Klassifikator nutzen (empfohlen)", value=True,
                   help="Multi-Label-ML (Trainiert) statt reiner Heuristik")
    lyrics_on = st.toggle("📝 Lyrics extrahieren (Whisper)", value=False,
                          help="Erkennt den Text per Speech-to-Text und ordnet die Wörter den Trommelnoten in ihrem Zeitfenster zu (läuft lokal auf der CPU)")
    if lyrics_on:
        lyrics_model = st.selectbox("Whisper-Modell", ["tiny", "base", "small", "medium"], index=3,
                                    help="medium ist bei Gesang über einer Band etwa doppelt so genau wie small "
                                         "(gemessene Wortfehlerrate 8 % statt 16 %) und braucht auf der CPU ungefähr "
                                         "ein Viertel der Liedlänge.")
        lyrics_lang = st.selectbox("Sprache", ["automatisch", "de", "en"], index=0,
                                   help="Bei dichten Aufnahmen lieber fest einstellen – die automatische Erkennung "
                                        "kann sich bei lauter Band vertun.")
        lyrics_lang = None if lyrics_lang == "automatisch" else lyrics_lang
        known_text = st.text_area(
            "Liedtext (optional)", height=150,
            placeholder="Text einfügen, z. B. von einer Songtext-Seite …",
            help="Wenn du den Text kennst, hier einfügen: Whisper bestimmt dann nur noch, wann welches Wort "
                 "gesungen wird, der Wortlaut kommt von dir. Abschnittsmarken wie [Refrain] oder (2x) "
                 "werden ignoriert. Gesungene Stellen, die im Text fehlen (z. B. ein wiederholter "
                 "Refrain), bleiben mit Whispers Wörtern erhalten.")

        melodie_on = st.toggle("🎵 Melodie: Text + Tonhöhen (gesungene Noten) + PDF", value=True,
                               help="Läuft automatisch mit, sobald Lyrics aktiv sind: die gesungenen Tonhöhen zu jedem "
                                    "Wort (Gesang wird dafür von der Begleitung getrennt) – als eigene Dateien inkl. PDF, "
                                    "unabhängig von den Schlagzeugnoten.")
    else:
        lyrics_model, lyrics_lang, melodie_on, known_text = None, None, False, ""
    if not lyrics_on:
        st.caption("💡 Für Melodie-Noten (Text + Tonhöhen + PDF) zuerst „Lyrics extrahieren“ aktivieren.")


def _render_pdf(ly_path, out_path, log_path=None):
    """pipeline.render_lilypond_pdf aufrufen – toleriert alte In-Memory-Versionen des Moduls
    (ohne log_path-Parameter), falls die App seit der Änderung nicht neu gestartet wurde."""
    try:
        import inspect
        if "log_path" in inspect.signature(drum.render_lilypond_pdf).parameters:
            return drum.render_lilypond_pdf(ly_path, out_path, log_path=log_path)
    except Exception:
        pass
    return drum.render_lilypond_pdf(ly_path, out_path)


def _make_progress_cb(bar, label):
    """Streamlit-Fortschrittsbalken-Factory für ffmpeg (progress_cb-Protokoll).

    progress_cb(percent, out_sec, total_sec) -> Balken + Caption aktualisieren.
    """
    def cb(pct, out_s, tot_s):
        try:
            frac = max(0.0, min(1.0, pct / 100.0))
            bar.progress(frac)
            txt = f"{label}  ·  {out_s:.0f}s"
            if tot_s:
                txt += f" / {tot_s:.0f}s"
            txt += f"  ·  {pct:.0f}%"
            st.caption(txt)
        except Exception:
            pass

    return cb


def write_outputs(ctx, result, grid, lyrics, lyrics_info, words_melody):
    """Alle Ausgabedateien (txt, MusicXML, MIDI, LilyPond, PDFs) aus dem aktuellen
    Stand schreiben – nach der Analyse und erneut nach jeder Handkorrektur."""
    tmpdir, base, beats = ctx["tmpdir"], ctx["base"], ctx["beats"]
    src_name = ctx["src_name"]
    files = {"mp3": ctx["mp3"], "txt": tmpdir / f"{base}_trommel_noten.txt",
             "xml": tmpdir / f"{base}_trommel_noten.musicxml", "mid": tmpdir / f"{base}_trommel_noten.mid",
             "ly": tmpdir / f"{base}_trommel_noten.ly"}

    drum.write_text(files["txt"], src_name, result, grid, beats,
                    lyrics=lyrics, lyrics_info=lyrics_info)
    drum.write_musicxml(files["xml"], grid, beats, result["bpm"])
    drum.write_midi(files["mid"], grid, beats, result["bpm"])
    drum.write_lilypond(files["ly"], grid, beats, result["bpm"], lyrics=lyrics)

    if words_melody is not None and any(w["note"] for w in words_melody):
        mel_txt = tmpdir / f"{base}_text_melodie.txt"
        mel_ly = tmpdir / f"{base}_text_melodie.ly"
        drum.write_text_melody(mel_txt, src_name, words_melody, result["bpm"], beats,
                               info=f"{sum(1 for w in words_melody if w['note'])}/{len(words_melody)} Wörter mit Tonhöhe (Bereich C3–C6)")
        if drum.write_melody_lilypond(mel_ly, words_melody, result, beats, result["bpm"]):
            files["mel_txt"] = mel_txt
            files["mel_ly"] = mel_ly
            mel_log = tmpdir / f"{base}_melodie_lily.log"
            mel_pdf = _render_pdf(mel_ly, tmpdir / f"{base}_text_melodie.pdf", mel_log)
            if mel_pdf:
                files["mel_pdf"] = mel_pdf
            else:
                hint = ""
                try:
                    logtxt = mel_log.read_text(encoding="utf-8", errors="replace")
                    for line in reversed(logtxt.splitlines()):
                        if "Fehler" in line or "error" in line.lower():
                            hint = f" – {line.strip()[:160]}"
                            break
                except Exception:
                    pass
                st.warning("Melodie-PDF konnte nicht gerendert werden (LilyPond)" + hint + " – Text und .ly-Datei sind vorhanden.")
        else:
            mel_ly.unlink(missing_ok=True)
    elif ctx["melodie_on"] and st.session_state.get("lyr_words"):
        st.warning("Melodie-Tonhöhen konnten nicht berechnet werden (Pyin-Problem).")

    with st.status("LilyPond-PDF rendern …", state="running") as s3:
        pdf_path = drum.render_lilypond_pdf(files["ly"], tmpdir / f"{base}_trommel_noten.pdf")
        if pdf_path:
            files["pdf"] = pdf_path
            s3.update(label=f"✓ PDF gerendert: {pdf_path.name}", state="complete")
        else:
            s3.update(label="⚠️ PDF übersprungen (LilyPond nicht verfügbar)", state="complete")
    return files


def run_pipeline(source_path: Path | None):
    tmpdir = Path(tempfile.mkdtemp(prefix="yt-drum-ui-"))
    base = name

    with st.status("MP3 + Analyse-Audio erstellen …", state="running") as s1:
        if mode == "YouTube-URL":
            st.caption("⬇️ YouTube-Download läuft … (yt-dlp-Ausgabe, live):")
            dl_box = st.empty()

            def _dl(line):
                try:
                    dl_box.text(line.strip()[:160])
                except Exception:
                    pass

            meta = drum.probe_url(url)
            if base.strip() in ("", "song") and meta.get("title"):
                base = drum._safe_name(meta["title"], "song")
            source_path = drum.download(url, tmpdir, progress_cb=_dl, meta=meta)
        mp3_path = tmpdir / f"{base}.mp3"
        wav_path = tmpdir / f".{base}_analyze.wav"
        bar1 = st.progress(0.0, text="Erstelle MP3 …")
        drum.to_mp3(source_path, mp3_path, limit_sec or None, _make_progress_cb(bar1, "MP3"))
        bar2 = st.progress(0.0, text="Erstelle Analyse-WAV …")
        drum.to_wav(source_path, wav_path, limit_sec or None, _make_progress_cb(bar2, "WAV"))
        bar1.progress(1.0, text="MP3 fertig ✓")
        bar2.progress(1.0, text="Analyse-WAV fertig ✓")
        try:
            library_mp3 = drum.save_to_library(mp3_path)
            st.caption(f"🎧 MP3 abgelegt unter: `{library_mp3}`")
        except Exception as e:
            library_mp3 = None
            st.warning(f"MP3 konnte nicht nach {drum.MUSIC_DIR} kopiert werden: {e}")
        s1.update(label=f"✓ MP3 erstellt: {mp3_path.name}", state="complete")

    with st.status("Onset-Erkennung + Klassifikation …", state="running") as s2:
        y = drum.load_audio(wav_path, limit_sec or None)
        args = type("A", (), {"delta": delta, "bpm": bpm, "ml": ml})()
        result = drum.analyze(y, args)
        if result is None:
            raise RuntimeError("Keine Trommelanschläge erkannt. Lege die Empfindlichkeit höher (z. B. 0.03) oder wähle ein anderes Tempo.")
        grid = drum.quantize(result, beats)
        src_dur = drum.ffprobe_duration(source_path)
        st.caption("Abgedeckt: " + drum.coverage_text(result, src_dur))
        s2.update(label=f"✓ {len(result['events'])} Schläge erkannt ({result['bpm']:.0f} BPM)", state="complete")
    warn = drum.coverage_warning(result, src_dur)
    if warn:
        st.warning(warn)

    lyrics = None
    if lyrics_on:
        with st.status(f"Lyrics mit Whisper extrahieren (Modell: {lyrics_model}) …", state="running") as s2b:
            lyr = drum.transcribe_lyrics(
                wav_path, model_name=lyrics_model, language=lyrics_lang,
                progress_cb=lambda s: st.caption(s))
            words = lyr["words"]
            info = f"Sprache: {lyr['language']} ({lyr['language_probability']:.0%})"
            known = None
            if known_text.strip():
                words, known = drum.apply_known_lyrics(words, known_text)
                info += "  ·  " + drum.known_lyrics_info(known)
            lyrics = drum.align_words_to_notes(words, result, beats)
            s2b.update(label=f"✓ {len(lyrics)} Wörter — {info}", state="complete")
            st.session_state["lyrics"] = lyrics
            st.session_state["lyrics_info"] = info
            st.session_state["lyr_words"] = words
        if known is not None and not known["ok"]:
            st.warning(drum.known_lyrics_info(known) + ". Stimmt der Text zum Lied?")
        if not lyrics:
            st.info("Kein Sprechtext im Audio erkannt (instrumental oder leiser Gesang?).")
    else:
        st.session_state["lyrics"] = None
        st.session_state["lyrics_info"] = None
        st.session_state["lyr_words"] = None

    words_melody = None
    if melodie_on and st.session_state.get("lyr_words"):
        with st.status("Gesungene Tonhöhen bestimmen (Stimmentrennung + Pyin) …", state="running") as s2c:
            pitch = drum.extract_pitch_curve(y, progress_cb=lambda s: st.caption(s))
            words_melody = drum.align_words_to_melody(st.session_state["lyr_words"], pitch)
            n_ok = sum(1 for w in words_melody if w["note"])
            s2c.update(label=f"✓ {n_ok}/{len(words_melody)} Wörter mit Tonhöhe (Bereich C3–C6)", state="complete")
            st.session_state["words_melody"] = words_melody
        if not any(w["note"] for w in words_melody):
            st.info("Keine Tonhöhen erkannt (kaum Gesang oder zu undeutlich?).")
    else:
        st.session_state["words_melody"] = None

    ctx = {"tmpdir": tmpdir, "base": base, "beats": beats, "mp3": mp3_path,
           "src_name": uploaded.name if uploaded else (url or "Upload"),
           "melodie_on": melodie_on, "library_mp3": library_mp3,
           "original_events": [dict(e) for e in result["events"]]}
    st.session_state["ctx"] = ctx
    files = write_outputs(ctx, result, grid, lyrics, st.session_state.get("lyrics_info"), words_melody)
    return result, grid, files


def _pdf_preview(pdf_path, tag, max_pages=40, dpi=80):
    """PDF als Vorschau-Bilder anzeigen (alle Seiten bis max_pages).

    Benötigt poppler-utils/pdftoppm."""
    import shutil as _sh
    import subprocess as _sp
    pdf_path = Path(pdf_path)
    if pdf_path is None or not pdf_path.exists():
        st.caption("(keine PDF vorhanden)")
        return
    if not _sh.which("pdftoppm"):
        st.caption("Vorschau hier nicht verfügbar (pdftoppm fehlt) – PDF ist als Download vorhanden.")
        return
    base = pdf_path.parent / f"__pv_{tag}"
    for old in pdf_path.parent.glob(f"__pv_{tag}*.png"):
        try:
            old.unlink()
        except Exception:
            pass
    try:
        _sp.run(["pdftoppm", "-png", "-r", str(dpi), "-f", "1", "-l", str(max_pages),
                 str(pdf_path), str(base)], check=True, capture_output=True, timeout=120)
    except Exception as e:
        st.caption(f"Vorschau fehlgeschlagen: {e}")
        return
    pngs = sorted(pdf_path.parent.glob(f"__pv_{tag}*.png"))
    if not pngs:
        st.caption("Vorschau leer? – PDF ist als Download vorhanden.")
        return
    st.caption(f"Vorschau: {len(pngs)} Seite(n)"
               + (f" (mehr als {max_pages} – Rest nur im PDF)" if len(pngs) >= max_pages else "")
               + " – das vollständige PDF gibt es im Download-Bereich.")
    for p in pngs:
        st.image(str(p), width="stretch")


LEGENDE = "K=Kick  S=Snare  H=Hi-Hat (zu)  O=Hi-Hat (auf)  L=Tom tief  M=Tom mittel  C=Crash  ·=Pause"


def _slot_label(slot):
    """Zählweise wie beim Üben: 1 e + a 2 e + a …"""
    beat, sub = divmod(slot, drum.SUB_PER_BEAT)
    return f"{beat + 1}" if sub == 0 else f"{beat + 1}{'e+a'[sub - 1]}"


def _current_words():
    """Wörter mit Tonhöhe, falls vorhanden – sonst die reinen Whisper-/Textwörter."""
    words = st.session_state.get("words_melody") or st.session_state.get("lyr_words") or []
    return sorted(words, key=lambda w: w["start"])


def _apply_corrections(result, grid, drum_df, words_df):
    """Bearbeitete Tabellen übernehmen und alle Dateien neu schreiben."""
    import copy
    ctx = st.session_state["ctx"]
    beats = ctx["beats"]
    slots_per_bar = beats * drum.SUB_PER_BEAT
    cols = [_slot_label(s) for s in range(slots_per_bar)]
    new_result = copy.deepcopy(result)
    cells = drum_df[cols].fillna("").astype(str).values.tolist()
    new_grid, errors = drum.grid_from_cells(cells, new_result, beats)

    def v(x):  # leere Zellen angefügter Zeilen kommen als NA/NaN
        return None if x is None or (not isinstance(x, str) and pd.isna(x)) else x

    rows = [{"text": v(r["Wort"]), "start": v(r["Start (s)"]), "end": v(r["Ende (s)"]),
             "note": v(r["Ton"]), "line_start": bool(v(r["Neue Zeile"])),
             "section": v(r["Abschnitt"]), "f0_hz": v(r["f0_hz"])}
            for r in words_df.to_dict("records")]
    words, werr = drum.words_from_rows(rows)
    errors += werr
    if errors:
        st.error("Nicht übernommen – bitte korrigieren:\n\n" + "\n".join(f"- {e}" for e in errors[:15])
                 + (f"\n- … und {len(errors) - 15} weitere" if len(errors) > 15 else ""))
        return

    lyrics = drum.align_words_to_notes(words, new_result, beats) if words else None
    with_notes = any(w["note"] for w in words)
    words_melody = words if (ctx["melodie_on"] or with_notes) and words else None
    info = st.session_state.get("lyrics_info") or ""
    if "von Hand korrigiert" not in info:
        info = (info + "  ·  " if info else "") + "von Hand korrigiert"
    st.session_state.update(result=new_result, grid=new_grid, lyrics=lyrics or None,
                            lyrics_info=info, lyr_words=words or None, words_melody=words_melody)
    with st.spinner("Noten werden neu gesetzt …"):
        st.session_state.files = write_outputs(ctx, new_result, new_grid, lyrics, info, words_melody)
    try:
        saved = drum.save_corrections(ctx["base"], ctx.get("library_mp3") or ctx["mp3"], new_result, beats,
                                      ctx["original_events"], words)
        st.session_state["korrektur_msg"] = f"Noten neu gesetzt. Korrektur gespeichert: `{saved}`"
    except Exception as e:
        st.session_state["korrektur_msg"] = f"Noten neu gesetzt (Korrektur nicht gespeichert: {e})"
    st.rerun()


def render_editor(result, grid):
    ctx = st.session_state.get("ctx")
    if not ctx:
        st.info("Zum Korrigieren bitte einmal neu analysieren (Ergebnis stammt aus einer älteren Programmversion).")
        return
    beats = ctx["beats"]
    slots_per_bar = beats * drum.SUB_PER_BEAT
    max_bar = max(b for b, _ in grid) if grid else 0
    cols = [_slot_label(s) for s in range(slots_per_bar)]

    st.subheader(":material/edit_note: Noten und Text korrigieren")
    st.caption("Zellen und Wörter direkt ändern, dann **Noten neu setzen** – alle Dateien und PDFs "
               "werden aus dem korrigierten Stand neu erzeugt, ohne die Analyse zu wiederholen.")
    if msg := st.session_state.pop("korrektur_msg", None):
        st.success(msg)

    rows = []
    for bar in range(max_bar + 1):
        row = {"Takt": bar + 1}
        for slot, col in enumerate(cols):
            evs = grid.get((bar, slot))
            row[col] = " ".join(drum.CHARS[e["label"]] for e in evs) if evs else "·"
        rows.append(row)
    drum_df = pd.DataFrame(rows)

    words = _current_words()
    shown = drum.align_words_to_notes(words, result, beats) if words else []
    words_df = pd.DataFrame({
        "Takt": pd.Series([w["bar"] + 1 for w in shown], dtype="Int64"),
        "Wort": pd.Series([w["text"] for w in words], dtype="string"),
        "Start (s)": pd.Series([round(w["start"], 2) for w in words], dtype="float"),
        "Ende (s)": pd.Series([round(w["end"], 2) for w in words], dtype="float"),
        "Ton": pd.Series([w.get("note") or "" for w in words], dtype="string"),
        "Neue Zeile": pd.Series([bool(w.get("line_start")) for w in words], dtype="bool"),
        "Abschnitt": pd.Series([w.get("section") or "" for w in words], dtype="string"),
        "Beim Wort": pd.Series([" ".join(w["notes"]) or "—" for w in shown], dtype="string"),
        "f0_hz": pd.Series([w.get("f0_hz") for w in words], dtype="float"),
    })

    with st.form("korrektur", border=False):
        tab_drum, tab_text = st.tabs([":material/grid_on: Schlagzeug", ":material/lyrics: Text & Melodie"])
        with tab_drum:
            st.caption(LEGENDE + " · Mehrere Trommeln gleichzeitig mit Leerzeichen, z. B. `K H`.")
            edited_drum = st.data_editor(
                drum_df, key="edit_drum", hide_index=True, num_rows="fixed", width="stretch",
                height=min(600, 36 * (max_bar + 1) + 40), disabled=["Takt"],
                column_config={"Takt": st.column_config.NumberColumn(pinned=True, width="small"),
                               **{c: st.column_config.TextColumn(width="small") for c in cols}},
            )
        with tab_text:
            st.caption("Wörter ändern, löschen oder unten neue Zeilen anfügen. Ton z. B. `A3`, `F#4` "
                       "oder `fis4`; leer = Ton vom Nachbarwort (im Notenblatt in Klammern). "
                       "„Neue Zeile“ und „Abschnitt“ steuern die Zeilen im Notenblatt.")
            edited_words = st.data_editor(
                words_df, key="edit_words", hide_index=True, num_rows="dynamic", width="stretch",
                height=min(600, 36 * (len(words_df) + 2) + 40), disabled=["Takt", "Beim Wort"],
                column_config={
                    "Takt": st.column_config.NumberColumn(width="small"),
                    "Start (s)": st.column_config.NumberColumn(format="%.2f", step=0.01, min_value=0.0),
                    "Ende (s)": st.column_config.NumberColumn(format="%.2f", step=0.01, min_value=0.0),
                    "Ton": st.column_config.TextColumn(width="small"),
                    "Neue Zeile": st.column_config.CheckboxColumn(width="small"),
                    "Beim Wort": st.column_config.TextColumn("Schläge beim Wort"),
                    "f0_hz": None,
                },
            )
        submitted = st.form_submit_button("Noten neu setzen", icon=":material/refresh:", type="primary")
    if submitted:
        _apply_corrections(result, grid, edited_drum, edited_words)


if st.button("🎵 Analysieren", type="primary", width="stretch",
             disabled=(mode == "YouTube-URL" and not url.strip()) or (mode == "Datei-Upload" and uploaded is None)):
    if mode == "Datei-Upload" and uploaded is not None:
        tmp_in = Path(tempfile.mkdtemp(prefix="yt-drum-in-")) / uploaded.name
        tmp_in.write_bytes(uploaded.getvalue())
    else:
        tmp_in = None  # YouTube-Zweig: run_pipeline() lädt selbst via url
    try:
        st.session_state.result, st.session_state.grid, st.session_state.files = run_pipeline(tmp_in)
    except Exception as e:
        st.error(str(e))

result = st.session_state.get("result")
grid = st.session_state.get("grid")
files = st.session_state.get("files")
lyrics = st.session_state.get("lyrics")
words_melody = st.session_state.get("words_melody")

if result and grid:
    import numpy as np

    counts = {}
    for evs in grid.values():
        for ev in evs:
            counts[ev["label"]] = counts.get(ev["label"], 0) + 1
    max_bar = max(b for b, _ in grid)

    st.divider()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Tempo", f"{result['bpm']:.0f} BPM" + (" (geschätzt)" if result["bpm_estimated"] else ""))
    c2.metric("Takte", max_bar + 1)
    c3.metric("Schläge gesamt", sum(counts.values()))
    c4.metric("Instrumente", ", ".join(drum.NAMES_DE[k].split(" ")[0] for k in sorted(counts, key=counts.get, reverse=True)))

    st.subheader("📋 Aufteilung je Instrument")
    order = sorted(counts, key=counts.get, reverse=True)
    st.bar_chart(pd.Series({drum.NAMES_DE[k]: counts[k] for k in order}, name="Schläge").sort_values(ascending=False))

    render_editor(result, grid)

    st.divider()
    st.subheader("📈 Schläge über Zeit")
    df = pd.DataFrame(result["events"]).copy()
    df["Instrument"] = df["label"].map(drum.NAMES_DE)
    df["Takt.Schlag"] = [f"{b + 1}.{s // drum.SUB_PER_BEAT + 1}"
                         for b, s in zip(df["bar"], df["slot"])]
    plot_df = df[["time", "velocity"]].set_index("time").sort_index()
    st.line_chart(plot_df, y_label="Lautstärke", height=300)

    st.subheader("📄 Schläge-Liste")
    df_out = (df[["Instrument", "Takt.Schlag", "time", "velocity"]]
              .sort_values("time")
              .rename(columns={"time": "Zeit (s)", "velocity": "Lautstärke"}))
    st.dataframe(df_out, width="stretch", hide_index=True, height=400)

    st.divider()
    st.subheader("📄 Gerenderte PDFs (Vorschau + Download)")
    pv1, pv2 = st.columns(2)
    with pv1:
        st.markdown("**🥁 Trommelnoten**")
        if "pdf" in files:
            _pdf_preview(files["pdf"], "trommel")
        else:
            st.caption("(nicht gerendert – LilyPond fehlt?)")
    with pv2:
        st.markdown("**🎵 Melodie + Text**")
        if "mel_pdf" in files:
            _pdf_preview(files["mel_pdf"], "melodie")
        elif "mel_txt" in files:
            st.caption("Melodie vorhanden, PDF nicht gerendert – siehe Warnung oben.")
        else:
            st.caption("(keine Melodie – „Lyrics extrahieren“ + Melodie-Toggle aktivieren)")
    st.divider()
    st.subheader("⬇️ Dateien herunterladen")
    if "mel_pdf" in files:
        dl1, dl2, dl3, dl4, dl5, dl6 = st.columns(6)
        with dl1:
            st.download_button("🎹 Klaviernoten: Text + Melodie (PDF)", files["mel_pdf"].read_bytes(), file_name=files["mel_pdf"].name, mime="application/pdf", type="primary", width="stretch", key="dl_mel_pdf")
        with dl2:
            st.download_button("🥁 Schlagzeugnoten (PDF)", files["pdf"].read_bytes() if "pdf" in files else b"", file_name=files["pdf"].name if "pdf" in files else "trommel.pdf", mime="application/pdf", width="stretch", key="dl_trom_pdf")
        with dl3:
            st.download_button("🎧 MP3 (Audio)", files["mp3"].read_bytes(), file_name=files["mp3"].name, mime="audio/mpeg", width="stretch", key="dl_mp3")
        with dl4:
            st.download_button("🎼 MusicXML", files["xml"].read_bytes(), file_name=files["xml"].name, mime="application/xml", width="stretch", key="dl_xml")
        with dl5:
            st.download_button("🎹 MIDI", files["mid"].read_bytes(), file_name=files["mid"].name, mime="audio/midi", width="stretch", key="dl_mid")
        with dl6:
            st.download_button("🎼 LilyPond (.ly) Trommeln", files["ly"].read_text(), file_name=files["ly"].name, mime="text/plain", width="stretch", key="dl_ly")
    else:
        dl1, dl2, dl3, dl4, dl5, dl6 = st.columns(6)
        with dl1:
            st.download_button("🎧 MP3 (Audio)", files["mp3"].read_bytes(), file_name=files["mp3"].name, mime="audio/mpeg", width="stretch", key="dl_mp3")
        with dl2:
            if "pdf" in files:
                st.download_button("🥁 Schlagzeugnoten (PDF)", files["pdf"].read_bytes(), file_name=files["pdf"].name, mime="application/pdf", type="primary", width="stretch", key="dl_trom_pdf")
            else:
                st.caption("(PDF nicht gerendert – LilyPond?)")
        with dl3:
            st.download_button("📝 Text + Trommelnoten (.txt)", files["txt"].read_text(), file_name=files["txt"].name, mime="text/plain", width="stretch", key="dl_txt")
        with dl4:
            st.download_button("🎼 MusicXML", files["xml"].read_bytes(), file_name=files["xml"].name, mime="application/xml", width="stretch", key="dl_xml")
        with dl5:
            st.download_button("🎹 MIDI", files["mid"].read_bytes(), file_name=files["mid"].name, mime="audio/midi", width="stretch", key="dl_mid")
        with dl6:
            st.download_button("🎼 LilyPond (.ly) Trommeln", files["ly"].read_text(), file_name=files["ly"].name, mime="text/plain", width="stretch", key="dl_ly")
    if "mel_txt" in files:
        dm1, dm2 = st.columns(2)
        with dm1:
            st.download_button("📝 Text + Melodie (.txt)", files["mel_txt"].read_text(), file_name=files["mel_txt"].name, mime="text/plain", width="stretch", key="dl_mel_txt")
        with dm2:
            if "mel_ly" in files:
                st.download_button("🎼 LilyPond (.ly) Melodie", files["mel_ly"].read_text(), file_name=files["mel_ly"].name, mime="text/plain", width="stretch", key="dl_mel_ly")
    st.caption("MusicXML öffnet sich in MuseScore/Ableton (Trommel-Clef) · MIDI nutzt das GM-Drumkit (Kanal 9) · LilyPond (.ly) mit LilyPond rendern")
