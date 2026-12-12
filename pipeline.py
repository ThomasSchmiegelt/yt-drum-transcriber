#!/usr/bin/env python3
"""Kern-Pipeline: YouTube URL/Datei -> MP3 -> Trommelnoten (Kick/Snare/Hi-Hat/Tom/Crash).

Modul-Split:
  pipeline.py  -> Kernlogik (Download, Transcode, Analyse, Exporte, LilyPond-Render)
  cli.py       -> Kommandozeilen-Interface (python cli.py <url> ...)
  app.py       -> Streamlit-UI
  main.py      -> Thin-Compatibility-Shim (ruft cli auf)
"""

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

SR = 22050
HOP = 512
N_FFT = 2048
DIV = 960
SUB_PER_BEAT = 4

EVENT_ORDER = ["kick", "snare", "hat_closed", "hat_open", "tom_low", "tom_mid", "crash"]

NAMES_DE = {
    "kick": "Kick",
    "snare": "Snare",
    "hat_closed": "Hi-Hat (zu)",
    "hat_open": "Hi-Hat (auf)",
    "tom_low": "Tom tief",
    "tom_mid": "Tom mittel",
    "crash": "Crash",
}

MIDI_NOTES = {
    "kick": 36, "snare": 38, "hat_closed": 42, "hat_open": 46,
    "tom_low": 41, "tom_mid": 43, "crash": 49,
}

XML_PITCH = {
    "kick": ("G", 3), "snare": ("A", 3),
    "hat_closed": ("E", 4), "hat_open": ("F", 4),
    "tom_low": ("C", 4), "tom_mid": ("D", 4), "crash": ("A", 4),
}

# LilyPond (DrumStaff + \drummode) – gültige Kurznamen aus drumpitch-init.ly:
# bd=bassdrum, sn=snare, hh=hihat, hho=openhihat, toml=lowtom,
# tommh=himidtom, cymc=crashcymbal
LILY_NOTES = {
    "kick": "bd",
    "snare": "sn",
    "hat_closed": "hh",
    "hat_open": "hho",
    "tom_low": "toml",
    "tom_mid": "tommh",
    "crash": "cymc",
}
CHARS = {
    "kick": "K", "snare": "S", "hat_closed": "H", "hat_open": "O",
    "tom_low": "L", "tom_mid": "M", "crash": "C",
}


def find_tool(name, fallbacks=()):
    path = shutil.which(name)
    if path:
        return path
    for fb in fallbacks:
        if Path(fb).exists():
            return str(fb)
    raise SystemExit(f"Fehler: '{name}' nicht gefunden. Bitte installieren (yt-dlp: pip install yt-dlp).")


def _safe_name(text, fallback="audio"):
    """Videotitel -> dateisystemtauglicher Name (ohne Pfadanteile)."""
    text = (text or "").strip()
    text = re.sub(r"[\\/\x00-\x1f]", " ", text)
    text = re.sub(r"\s+", " ", text).strip(" .")
    return text[:120] or fallback


_JS_ARGS_CACHE = {}


def _js_runtime_args(ytdlp):
    """yt-dlp braucht für YouTube eine JavaScript-Laufzeit (sonst HTTP 403).

    Standardmäßig nutzt es nur Deno; ist stattdessen Node/Bun installiert, wird
    das hier explizit mitgegeben."""
    if ytdlp in _JS_ARGS_CACHE:
        return _JS_ARGS_CACHE[ytdlp]
    args = []
    if not shutil.which("deno"):
        runtime = next((r for r in ("node", "bun") if shutil.which(r)), None)
        if runtime:
            try:
                helptext = subprocess.run([ytdlp, "--help"], capture_output=True,
                                          text=True, timeout=30).stdout
                if "--js-runtimes" in helptext:
                    args = ["--js-runtimes", runtime]
            except Exception:
                pass
    _JS_ARGS_CACHE[ytdlp] = args
    return args


def probe_url(url, timeout=120):
    """Metadaten des Videos holen (Titel, Dauer, Live-Status) – ohne Download.

    Die Dauer dient als Soll-Wert: nach dem Download wird geprüft, ob die Datei
    wirklich das ganze Lied enthält."""
    ytdlp = find_tool("yt-dlp", [str(Path.home() / ".local/bin/yt-dlp")])
    try:
        r = subprocess.run(
            [ytdlp, "--no-playlist", "--skip-download", "--no-warnings"]
            + _js_runtime_args(ytdlp)
            + ["--print", "%(title)s\n%(duration)s\n%(is_live)s", url],
            capture_output=True, text=True, timeout=timeout)
    except Exception:
        return {}
    if r.returncode != 0:
        return {}
    parts = (r.stdout or "").strip().splitlines()
    if len(parts) < 3:
        return {}
    try:
        duration = float(parts[1])
    except ValueError:
        duration = None
    return {"title": parts[0].strip(), "duration": duration,
            "is_live": parts[2].strip().lower() == "true"}


def download(url, outdir, progress_cb=None, meta=None):
    """Lädt die beste Tonspur via yt-dlp nach `outdir` und prüft die Vollständigkeit.

    - Die Datei landet in `outdir` (nach Videotitel benannt), bleibt also erhalten.
    - Nach dem Download wird die Länge gegen die Video-Dauer geprüft; fehlt mehr
      als 2 % (bzw. 3 s), wird der Download einmal fortgesetzt (yt-dlp -c) und
      danach hart abgebrochen – lieber ein klarer Fehler als ein halbes Lied.
    - progress_cb(line) meldet jede yt-dlp-Ausgabe (Live-Anzeige in der UI).
    """
    ytdlp = find_tool("yt-dlp", [str(Path.home() / ".local/bin/yt-dlp")])
    find_tool("ffmpeg")
    outdir = Path(outdir) if outdir else Path(tempfile.mkdtemp(prefix="yt-drum-"))
    outdir.mkdir(parents=True, exist_ok=True)

    def _report(line):
        if progress_cb:
            try:
                line = line.strip()
                if line:
                    progress_cb(line)
            except Exception:
                pass

    if meta is None:
        _report("yt-dlp: Video-Infos abfragen …")
        meta = probe_url(url)
    expected = meta.get("duration")
    title = _safe_name(meta.get("title"))
    if meta.get("is_live"):
        _report("Achtung: Live-Stream – es wird nur ab dem aktuellen Zeitpunkt aufgenommen.")
    if expected:
        _report(f"„{title}“ · Länge laut YouTube: {expected / 60:.1f} min")

    target_tmpl = str(outdir / (title + ".%(ext)s"))
    base_cmd = ([ytdlp, "--no-playlist", "--newline", "-c",
                 "--retries", "10", "--fragment-retries", "10",
                 "--concurrent-fragments", "4",
                 "-f", "bestaudio/best", "-o", target_tmpl]
                + _js_runtime_args(ytdlp))

    def _run(cmd):
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True)
        lines, last_sig = [], ""
        try:
            for line in proc.stdout or []:
                line = line.strip()
                if not line:
                    continue
                lines.append(line)
                sig = line[:60]
                if sig != last_sig:
                    last_sig = sig
                    _report(line)
        except Exception:
            pass
        return proc.wait(), lines

    _report("yt-dlp: Download starten …")
    before = {p for p in outdir.iterdir()} if outdir.exists() else set()
    rc, log = _run(base_cmd + [url])
    if rc != 0:
        hint = ""
        if any("JavaScript runtime" in ln for ln in log):
            hint = ("\n\nHinweis: yt-dlp findet keine JavaScript-Laufzeit – dadurch fehlen "
                    "Formate und Downloads brechen ab. Abhilfe: Deno installieren "
                    "(curl -fsSL https://deno.land/install.sh | sh).")
        raise SystemExit("yt-dlp-Fehler:\n" + "\n".join(log)[-3000:] + hint)

    def _newest_audio():
        cands = [p for p in outdir.iterdir()
                 if p.is_file() and p.suffix.lower() not in (".part", ".ytdl", ".json")]
        new = [p for p in cands if p not in before] or cands
        return max(new, key=lambda p: p.stat().st_mtime) if new else None

    raw = _newest_audio()
    if raw is None or not raw.exists():
        raise SystemExit("Fehler: yt-dlp hat keine Audiodatei produziert.")

    got = ffprobe_duration(raw)
    if expected and got and got < expected - max(3.0, 0.02 * expected):
        _report(f"Nur {got / 60:.1f} von {expected / 60:.1f} min geladen – setze fort …")
        rc, log = _run(base_cmd + [url])
        raw = _newest_audio() or raw
        got = ffprobe_duration(raw)
        if got and got < expected - max(3.0, 0.02 * expected):
            raise SystemExit(
                f"Download unvollständig: {got / 60:.1f} min statt {expected / 60:.1f} min "
                f"({raw.name}). Nochmal versuchen oder yt-dlp aktualisieren "
                f"(pip install -U yt-dlp).")
    if got:
        _report(f"Download vollständig: {got / 60:.1f} min ({raw.name})")
    return raw


def ffprobe_duration(path):
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return None
    try:
        r = subprocess.run(
            [ffprobe, "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
            capture_output=True, text=True, timeout=20)
        val = float(r.stdout.strip())
        return val if val > 0 else None
    except Exception:
        return None


def _run_ffmpeg_progress(cmd, progress_cb, total_ms=None):
    """Führt ffmpeg aus und meldet Fortschritt an progress_cb(percent, out_sec, total_sec).

    liest die Zeilen aus `-progress pipe:1` (out_time_ms), bestimmt den
    Prozentwert aus der Ziel-Dauer (ffprobe / limit_sec) und ruft den
    Callback gedrosselt (≈ 2×/s) auf. stderr läuft parallel in einem Thread
    (damit kein Pipe-Deadlock entsteht und der Fortschritt nicht blockiert).
    """
    import threading
    import time
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    err_lines = []

    def drain_err():
        try:
            for line in proc.stderr:
                err_lines.append(line)
        except Exception:
            pass

    e_thread = threading.Thread(target=drain_err, daemon=True)
    e_thread.start()

    last_int, last_report = -1, 0.0
    for line in proc.stdout or []:
        line = line.strip()
        if line.startswith("out_time_ms="):
            raw = line.split("=", 1)[1].strip()
            try:
                out_ms = int(raw)
            except ValueError:
                continue
            if out_ms <= 0:
                continue
            out_ms += 1
            now = time.monotonic()
            if total_ms:
                pct = min(100.0, out_ms / total_ms * 100.0)
                pct = min(pct, 99.0)  # nie „fertig" bevor der Prozess wirklich endet
                tot_s = total_ms / 1000.0
            else:
                pct = min(90.0, min(100.0, out_ms / 1000.0))  # ohne Total: Zeitbasiert begrenzt
                tot_s = out_ms / 1000.0
            ip = int(pct)
            if ip != last_int or now - last_report > 0.5:
                last_int, last_report = ip, now
                if progress_cb:
                    try:
                        progress_cb(pct, out_ms / 1000.0, tot_s)
                    except Exception:
                        pass
        elif line == "progress=end":
            break
    rc = proc.wait()
    e_thread.join(timeout=5)
    return rc, "".join(err_lines)


def _transcode(ffmpeg, source, target, extra, limit_sec, progress_cb, stage):
    cmd = [ffmpeg, "-y", "-i", str(source)] + extra
    if limit_sec:
        cmd += ["-t", str(limit_sec)]
    cmd += ["-progress", "pipe:1", str(target)]

    dur = ffprobe_duration(source) if Path(source).exists() else None
    total_ms = int(dur * 1000) if dur else (int(limit_sec * 1000) if limit_sec else None)

    def cb(pct, out_s, tot_s):
        if progress_cb:
            try:
                progress_cb(pct, out_s, tot_s)
            except Exception:
                pass

    if progress_cb:
        try:
            progress_cb(0.0, 0.0, (total_ms or 0) / 1000.0 if total_ms else 0.0)
        except Exception:
            pass

    rc, err = _run_ffmpeg_progress(cmd, cb, total_ms)
    if rc != 0:
        raise SystemExit(f"ffmpeg-Fehler ({stage}):\n{err[-2000:]}")


def to_wav(source, target_wav, limit_sec=None, progress_cb=None):
    ffmpeg = find_tool("ffmpeg")
    _transcode(ffmpeg, source, target_wav,
               ["-vn", "-ac", "1", "-ar", str(SR), "-c:a", "pcm_s16le"],
               limit_sec, progress_cb, "WAV")


def to_mp3(source, target_mp3, limit_sec=None, progress_cb=None):
    ffmpeg = find_tool("ffmpeg")
    _transcode(ffmpeg, source, target_mp3,
               ["-vn", "-ar", "44100", "-b:a", "192k"],
               limit_sec, progress_cb, "MP3")


# Ablage für die fertigen MP3s (neben dem Projekt, damit sie auffindbar bleiben)
MUSIC_DIR = Path(__file__).parent / "bespielmusik"


def save_to_library(mp3_path, target_dir=None):
    """Fertige MP3 in die Musiksammlung kopieren. Gibt den Zielpfad zurück."""
    target = Path(target_dir) if target_dir else MUSIC_DIR
    target.mkdir(parents=True, exist_ok=True)
    dest = target / Path(mp3_path).name
    if Path(mp3_path).resolve() == dest.resolve():
        return dest
    shutil.copy2(mp3_path, dest)
    return dest


def _isolate_chunk(y, sr):
    """Gesang aus einem Abschnitt herauslösen (REPET-SIM).

    Begleitung wiederholt sich (Riffs, Beat), Gesang nicht – ähnliche Frames im
    Spektrum sind also Begleitung und werden abgezogen.

    nn_filter verlangt width < (n_Frames-1)//2 – bei sehr kurzen Abschnitten
    (<~1,5 s) ist die Trennung unmöglich; dann unverändert zurückgeben."""
    import librosa
    S_full, phase = librosa.magphase(librosa.stft(y))
    n_frames = S_full.shape[-1]
    max_width = (n_frames - 1) // 2 - 1  # streng kleiner als (n-1)//2
    if max_width < 3:
        return np.asarray(y, dtype=np.float32)
    width = min(max(3, int(librosa.time_to_frames(2.0, sr=sr))), max_width)
    S_filter = librosa.decompose.nn_filter(S_full, aggregate=np.min, metric="cosine",
                                           width=width)
    S_filter = np.minimum(S_full, S_filter)
    mask_v = librosa.util.softmask(S_full - S_filter, 10.0 * S_filter, power=2.0)
    return librosa.istft(mask_v * S_full * phase, length=len(y))


def isolate_vocals(y, sr=SR, chunk_sec=45.0, progress_cb=None):
    """Gesangsspur schätzen. Lange Lieder werden abschnittsweise verarbeitet,
    weil der Ähnlichkeitsvergleich quadratisch mit der Länge wächst."""
    n_chunk = int(chunk_sec * sr)
    if len(y) <= n_chunk:
        return _isolate_chunk(y, sr)
    fade = int(0.3 * sr)
    out = np.zeros(len(y), dtype=np.float32)
    weight = np.zeros(len(y), dtype=np.float32)
    pos = 0
    while pos < len(y):
        end = min(len(y), pos + n_chunk)
        if progress_cb:
            try:
                progress_cb(f"Stimme trennen … {end / sr:.0f}s / {len(y) / sr:.0f}s")
            except Exception:
                pass
        seg = _isolate_chunk(y[pos:end], sr).astype(np.float32)
        win = np.ones(len(seg), dtype=np.float32)
        ramp = min(fade, len(seg) // 2)
        if ramp > 0:
            if pos > 0:
                win[:ramp] = np.linspace(0, 1, ramp)
            if end < len(y):
                win[-ramp:] = np.linspace(1, 0, ramp)
        out[pos:end] += seg * win
        weight[pos:end] += win
        if end >= len(y):
            break
        pos = end - fade
    return out / np.maximum(weight, 1e-6)


def load_audio(wav_path, limit_sec=None):
    import librosa
    y, _ = librosa.load(str(wav_path), sr=SR, mono=True)
    if limit_sec:
        y = y[: int(limit_sec * SR)]
    return y


def band_ratios(D, freqs, frame):
    win = D[:, frame:frame + 3].mean(axis=1)
    bands = [(30, 100), (100, 250), (250, 500), (500, 2000), (2000, 5000), (5000, 10000), (10000, 1e9)]
    r = []
    for lo, hi in bands:
        m = (freqs >= lo) & (freqs < hi)
        r.append(float(win[m].sum()))
    total = sum(r) + 1e-9
    return [x / total for x in r]


def classify_one(frame, D, freqs, onset_strength_value, strengths_pct90):
    r = band_ratios(D, freqs, frame)
    kick_score = r[0] * 2.5 + r[1]
    tom_score = r[1] * 2.5 + r[2]
    snare_score = r[3] + r[4] * 1.2 + r[2] * 0.5
    hat_score = r[5] * 2 + r[6] * 3

    if kick_score > 0.35 and kick_score >= snare_score:
        return "kick"

    hi_onset = float(D[(freqs >= 4000), frame:frame + 6].sum()) + 1e-9
    hi_later = float(D[(freqs >= 4000), frame + 6:frame + 20].sum())
    sustain = hi_later / hi_onset

    if hat_score > 0.30:
        if r[6] > 0.25 and onset_strength_value >= strengths_pct90:
            return "crash"
        if sustain > 0.35:
            return "hat_open"
        return "hat_closed"

    if snare_score > 0.30:
        return "snare"

    if tom_score > 0.25:
        return "tom_low" if r[1] > r[2] else "tom_mid"

    scores = {"kick": kick_score, "snare": snare_score, "hat_closed": hat_score, "tom_low": tom_score}
    return max(scores, key=scores.get)


def analyze(y, args):
    import librosa
    D = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP))
    freqs = np.fft.rfftfreq(N_FFT, 1 / SR)
    env = librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP)
    # backtrack=False: der erkannte Frame ist der Anschlag selbst. (Mit backtrack
    # liegen die Zeiten ~40 ms zu früh – das Raster passt dann im ganzen Lied nicht.)
    peak_frames = librosa.onset.onset_detect(
        onset_envelope=env, delta=args.delta, wait=2, backtrack=False,
        units="frames", hop_length=HOP, sr=SR,
    )
    if len(peak_frames) == 0:
        return None
    # Für die Klangmerkmale wird trotzdem der zurückverfolgte Frame (Beginn des
    # Anstiegs) genutzt – darauf ist der Klassifikator trainiert.
    feat_frames = librosa.onset.onset_backtrack(peak_frames, env)

    times = librosa.frames_to_time(peak_frames, sr=SR, hop_length=HOP).astype(float)
    strengths = env[peak_frames].astype(float)

    # Doppelerkennungen zusammenfassen – Zeiten, Frames und Stärken bleiben dabei
    # zwingend gekoppelt (sonst verrutschen Labels bzw. fällt das Songende weg).
    min_gap_sec = 0.06
    kept_f, kept_t, kept_s = [], [], []
    for f, t, s in zip(feat_frames, times, strengths):
        if kept_f and t - kept_t[-1] < min_gap_sec:
            if s > kept_s[-1]:
                kept_f[-1], kept_t[-1], kept_s[-1] = f, t, s
        else:
            kept_f.append(int(f)); kept_t.append(float(t)); kept_s.append(float(s))
    kept_t = np.asarray(kept_t, dtype=float)
    kept_s = np.asarray(kept_s, dtype=float)

    p90 = float(np.percentile(kept_s, 90))
    heur_labels = [classify_one(f, D, freqs, s, p90) for f, s in zip(kept_f, kept_s)]
    label_lists = [[lab] for lab in heur_labels]
    if getattr(args, "ml", True):
        try:
            import drum_ml
            bundle = drum_ml.get_model()
            if bundle:
                # Ab Modellversion 4 werden die Merkmale auf dem perkussiven
                # Anteil berechnet (gehaltene Gitarren/Bässe stören sonst).
                D_ml = drum_ml.analysis_stft(y) if str(bundle.get("features", "")).startswith("percussive") else D
                label_lists = drum_ml.label_frames(kept_f, D_ml, freqs, bundle)
        except Exception:
            pass

    beat_times, bpm_est = _beat_grid(y, env)
    if args.bpm:
        bpm = float(args.bpm)
        beat_times = _uniform_beats(bpm, kept_t, len(y) / SR)
    else:
        bpm = max(40.0, min(300.0, bpm_est))

    vmin, vmax = float(kept_s.min()), float(kept_s.max())
    span = max(vmax - vmin, 1e-6)
    velocities = np.round(60 + 58 * (kept_s - vmin) / span).astype(int)
    velocities = np.clip(velocities, 48, 120)

    # Das ML-Modell darf Onsets als „kein Schlagzeug" verwerfen (Gitarre, Bass,
    # Gesang). Verwirft es alles, ist die Heuristik das kleinere Übel – ein leeres
    # Notenblatt hilft niemandem.
    if not any(label_lists):
        label_lists = [[lab] for lab in heur_labels]

    events = []
    for t, v, labs in zip(kept_t, velocities, label_lists):
        for lab in labs:
            events.append({"time": float(t), "label": lab, "velocity": int(v)})

    result = {
        "bpm": float(bpm),
        "bpm_estimated": bool(not args.bpm),
        "t0": float(beat_times[0]) if len(beat_times) else float(kept_t[0]),
        "beat_times": [float(t) for t in beat_times],
        "duration": float(len(y) / SR),
        "events": events,
    }
    # Konstanter Versatz zwischen Anschlägen und Beat-Raster (Kreismittel).
    result["slot_offset"] = _phase_offset(_raw_slots(result, kept_t))
    return result


def coverage_text(result, source_duration=None):
    """Kurzbericht: wie viel vom Lied wurde wirklich analysiert?"""
    dur = result.get("duration") or 0.0
    last = max((e["time"] for e in result["events"]), default=0.0)
    txt = f"{dur:.0f} s analysiert, letzter Schlag bei {last:.0f} s"
    if source_duration and dur and source_duration - dur > 2.0:
        txt += f" – ACHTUNG: Quelle ist {source_duration:.0f} s lang"
    return txt


def coverage_warning(result, source_duration=None):
    """Warntext, wenn das Ende des Liedes offenbar fehlt – sonst None."""
    dur = result.get("duration") or 0.0
    last = max((e["time"] for e in result["events"]), default=0.0)
    if source_duration and dur and source_duration - dur > 2.0:
        return (f"Es wurden nur {dur:.0f} s von {source_duration:.0f} s verarbeitet "
                f"(Limit gesetzt oder Download unvollständig?).")
    if dur and last < 0.8 * dur:
        return (f"Nach {last:.0f} s wurden keine Schläge mehr erkannt (Lied ist {dur:.0f} s lang) – "
                f"evtl. Empfindlichkeit verringern.")
    return None


def _beat_grid(y, env):
    """Beat-Zeiten + Tempo. Das Raster folgt dem echten Tempo (auch wenn es schwankt)."""
    import librosa
    try:
        tempo, beats_f = librosa.beat.beat_track(
            onset_envelope=env, sr=SR, hop_length=HOP, units="frames", trim=False)
        beat_times = librosa.frames_to_time(beats_f, sr=SR, hop_length=HOP).astype(float)
        bpm = float(np.atleast_1d(tempo)[0])
        if len(beat_times) >= 2:
            bpm = 60.0 / float(np.median(np.diff(beat_times)))
            return beat_times, bpm
    except Exception:
        pass
    return np.asarray([], dtype=float), 120.0


def _uniform_beats(bpm, times, duration):
    """Gleichmäßiges Beat-Raster für ein fest vorgegebenes Tempo."""
    per = 60.0 / bpm
    start = float(times[0]) if len(times) else 0.0
    n = int(max(2, (duration - start) / per + 2))
    return start + np.arange(n, dtype=float) * per


def _beat_phase(times, beat_times):
    """Zeit -> Beat-Position (Bruchteile erlaubt), außerhalb linear fortgesetzt."""
    bt = np.asarray(beat_times, dtype=float)
    t = np.atleast_1d(np.asarray(times, dtype=float))
    idx = np.arange(len(bt), dtype=float)
    per = float(np.median(np.diff(bt)))
    ph = np.interp(t, bt, idx)
    ph = np.where(t < bt[0], (t - bt[0]) / per, ph)
    ph = np.where(t > bt[-1], len(bt) - 1 + (t - bt[-1]) / per, ph)
    return ph


def _raw_slots(result, times):
    """Zeit -> Sechzehntel-Position auf dem Beat-Raster (float, ohne Taktversatz)."""
    bt = result.get("beat_times")
    t = np.atleast_1d(np.asarray(times, dtype=float))
    if bt is not None and len(bt) >= 2:
        return _beat_phase(t, bt) * SUB_PER_BEAT - result.get("slot_offset", 0.0)
    sub_dur = 60.0 / result["bpm"] / SUB_PER_BEAT
    return (t - result["t0"]) / sub_dur


def slot_indices(result, times):
    """Zeit -> ganzzahliger Sechzehntel-Index (inkl. Takt-Versatz aus quantize)."""
    k = np.round(_raw_slots(result, times)).astype(int) - int(result.get("slot_shift", 0))
    return np.maximum(k, 0)


def _phase_offset(slots):
    """Mittlerer Versatz der Anschläge zum Raster (Kreismittel über die Sechzehntel)."""
    if len(slots) == 0:
        return 0.0
    ang = 2 * np.pi * np.asarray(slots, dtype=float)
    return float(np.angle(np.mean(np.exp(1j * ang))) / (2 * np.pi))


_DOWNBEAT_WEIGHT = {"crash": 3.0, "kick": 2.0, "snare": 1.5}


def _downbeat_shift(k, events, slots_per_bar):
    """Takt-Eins so legen, dass Kick/Crash/Snare möglichst darauf fallen."""
    scores = np.zeros(slots_per_bar)
    for idx, ev in zip(k, events):
        scores[int(idx) % slots_per_bar] += _DOWNBEAT_WEIGHT.get(ev["label"], 0.3) * ev["velocity"]
    beat_slots = scores.reshape(-1, SUB_PER_BEAT)[:, 0]  # nur ganze Zählzeiten
    return int(np.argmax(beat_slots)) * SUB_PER_BEAT


def quantize(result, beats_per_bar):
    slots_per_bar = beats_per_bar * SUB_PER_BEAT
    events = result["events"]
    result["slot_shift"] = 0
    if not events:
        return {}
    k = np.round(_raw_slots(result, [e["time"] for e in events])).astype(int)
    shift = _downbeat_shift(k, events, slots_per_bar)
    # Versatz auf einen ganzen Takt runden, damit der erste Schlag in Takt 1 liegt
    shift += int(np.floor((k - shift).min() / slots_per_bar)) * slots_per_bar
    result["slot_shift"] = int(shift)

    grid = {}
    for ev, idx in zip(events, np.maximum(k - shift, 0)):
        bar, slot = int(idx) // slots_per_bar, int(idx) % slots_per_bar
        ev["bar"], ev["slot"] = bar, slot
        grid.setdefault((bar, slot), []).append(ev)
    for v in grid.values():
        v.sort(key=lambda e: e["label"] != "kick")
    return grid


def _xml_type(d):
    for dd, name in ((3840, "whole"), (1920, "half"), (960, "quarter"), (480, "eighth"),
                     (240, "16th"), (120, "32nd"), (60, "64th")):
        if d == dd:
            return name
    return "16th"


def write_musicxml(path, grid, beats_per_bar, tempo):
    note_dur = DIV // SUB_PER_BEAT
    max_bar = max(b for b, _ in grid) if grid else 0
    lines = []
    lines.append('<?xml version="1.0" encoding="UTF-8"?>')
    lines.append('<!DOCTYPE score-partwise PUBLIC')
    lines.append('  "-//Recordare//DTD MusicXML 3.1 Partwise Duration Encoded//EN"')
    lines.append('  "http://www.musicxml.org/dtds/partwise-duration.dtd">')
    lines.append('<score-partwise version="3.1">')
    lines.append('  <work><work-title>Trommelnoten (automatisch)</work-title></work>')
    lines.append('  <part-list>')
    lines.append('    <score-part id="P1"><part-name>Trommel</part-name></score-part>')
    lines.append('  </part-list>')
    lines.append('  <part id="P1">')
    lines.append('    <attributes>')
    lines.append(f'      <divisions>{DIV}</divisions>')
    lines.append('      <key><fifths>0</fifths></key>')
    lines.append(f'      <time><beats>{beats_per_bar}</beats><beat-type>4</beat-type></time>')
    lines.append('      <clef><sign>drum</sign></clef>')
    lines.append('    </attributes>')
    slots_per_bar = beats_per_bar * SUB_PER_BEAT
    bars = [{} for _ in range(max_bar + 1)]
    for (bar, slot), evs in grid.items():
        bars[bar][slot] = evs

    def rest(sixteenths):
        d = sixteenths * note_dur
        lines.append(f'      <note><rest/><duration>{d}</duration>'
                     f'<type>{_xml_type(d)}</type></note>')

    for bar in range(max_bar + 1):
        lines.append(f'    <measure number="{bar + 1}">')
        occupied = sorted(bars[bar])
        if not occupied:
            # Ganztaktpause statt sechzehn einzelner Pausen
            rest(slots_per_bar)
        else:
            for tok in _split_duration(0, occupied[0]):
                rest(_TOK_SIXTEENTHS[tok])
            for i, slot in enumerate(occupied):
                end = occupied[i + 1] if i + 1 < len(occupied) else slots_per_bar
                pieces = _split_duration(slot, end - slot)
                d = _TOK_SIXTEENTHS[pieces[0]] * note_dur
                first = True
                for ev in bars[bar][slot]:
                    step, octave = XML_PITCH[ev["label"]]
                    chord = "<chord/>" if not first else ""
                    lines.append(f"      <note>{chord}<pitch><step>{step}</step>"
                                 f"<octave>{octave}</octave></pitch>")
                    lines.append(f"        <duration>{d}</duration>")
                    lines.append(f"        <type>{_xml_type(d)}</type>")
                    lines.append(f'        <velocity>{ev["velocity"]}</velocity></note>')
                    first = False
                for tok in pieces[1:]:
                    rest(_TOK_SIXTEENTHS[tok])
        lines.append('    </measure>')
    lines.append('  </part>')
    lines.append('</score-partwise>')
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


# Notenwerte in Sechzehnteln. Ohne Punktierungen – dadurch gilt immer die
# einfache Regel „ein Wert darf nur an einer durch ihn teilbaren Stelle stehen",
# und das Ergebnis ist metrisch korrekt.
_DUR_TOKENS = ((16, "1"), (8, "2"), (4, "4"), (2, "8"), (1, "16"))
_TOK_SIXTEENTHS = {tok: n for n, tok in _DUR_TOKENS}
_FULL_BAR_TOKEN = {2: "2", 3: "2.", 4: "1", 6: "1."}


def _split_duration(start, length):
    """Länge (in Sechzehnteln) ab Position `start` in notierbare Werte zerlegen."""
    out = []
    pos, rest = start, length
    while rest > 0:
        for n, tok in _DUR_TOKENS:
            if n <= rest and pos % n == 0:
                out.append(tok)
                pos += n
                rest -= n
                break
        else:
            out.append("16")
            pos += 1
            rest -= 1
    return out


def _bar_body(occupied, slots_per_bar, render):
    """Einen Takt setzen: jede Note reicht bis zum nächsten Anschlag.

    `occupied` bildet Slot -> Inhalt ab, `render(inhalt, wert)` liefert das
    LilyPond-Token. Der Rest einer Note wird als Pause ausgegeben, statt jede
    Sechzehntel einzeln hinzuschreiben."""
    slots = sorted(occupied)
    parts = []
    if not slots:
        return None                      # leerer Takt -> Ganztaktpause
    if slots[0] > 0:
        parts += ["r" + t for t in _split_duration(0, slots[0])]
    for i, slot in enumerate(slots):
        end = slots[i + 1] if i + 1 < len(slots) else slots_per_bar
        pieces = _split_duration(slot, end - slot)
        parts.append(render(occupied[slot], pieces[0]))
        parts += ["r" + t for t in pieces[1:]]
    return parts


def _lily_staff_lines(bars, slots_per_bar, beats_per_bar, render, breaks=None):
    """Alle Takte setzen; aufeinanderfolgende leere Takte werden zusammengefasst.

    breaks: {Takt: Abschnittsname oder None} – vor diesen Takten beginnt eine
    neue Notenzeile (aus den Zeilen des vorgegebenen Liedtexts)."""
    full_bar = _FULL_BAR_TOKEN.get(beats_per_bar, "1")
    breaks = breaks or {}
    lines, empty_run, have_bar = [], 0, False

    def flush_rests():
        nonlocal empty_run, have_bar
        if empty_run:
            lines.append(f"     | R{full_bar}" + (f"*{empty_run}" if empty_run > 1 else ""))
            empty_run, have_bar = 0, True

    for bar in range(len(bars)):
        if bar in breaks:
            flush_rests()
            if have_bar:
                lines.append("     \\break")
            if breaks[bar]:
                lines.append(f'     \\sectionLabel "{_lily_quote(breaks[bar])}"')
        parts = _bar_body(bars[bar], slots_per_bar, render)
        if parts is None:
            empty_run += 1
            continue
        flush_rests()
        lines.append("     " + ("| " if have_bar else "  ") + " ".join(parts))
        have_bar = True
    flush_rests()
    return lines


def _lily_quote(t):
    return t.replace("\\", "").replace('"', "'")


def _line_breaks(starts, slots_per_bar):
    """Zeilenanfänge des Liedtexts -> {Takt: Abschnittsname oder None}.

    starts: [(Takt, Slot, Abschnitt)] der ersten Wörter jeder Textzeile. Fällt
    ein Zeilenanfang auf den letzten Schlag (Auftakt), beginnt die neue
    Notenzeile erst mit dem folgenden Takt – wie im gedruckten Notensatz."""
    out = {}
    for bar, slot, section in sorted(starts, key=lambda x: (x[0], x[1])):
        b = bar + 1 if slot >= slots_per_bar - SUB_PER_BEAT else bar
        if b not in out or (section and not out[b]):
            out[b] = section
    return out


_LAYOUT_RAGGED = "  \\layout { ragged-right = ##t }"


def _lily_paper_lines() -> list:
    """Gemeinsamer Seitenaufbau für beide Blätter.

    - between-system-space größer: Zeilen mit Text darunter sollen sich nicht
      berühren (Silben überlappen sonst mit dem System darunter).
    - top-margin größer: Kopfzeile (Titel/Untertitel) überlappt sonst das
      erste System bzw. die Tempo-Angabe.
    - Silbenschrift etwas kleiner: viele Silben pro Note (u. a. geschätzte
      Tonhöhen in Klammern) pressen sich sonst zusammen."""
    return [
        r"\paper {",
        r"  top-margin = 2\cm",
        r"  bottom-margin = 1.5\cm",
        r"  between-system-space = 1.8\cm",
        r"}",
        r"\override LyricText.font-size = #-1",
    ]


def _lily_escape(t):
    """LilyPond-Sonderzeichen in Lyric-Syllaben escapen; Leerzeichen -> Bindestrich."""
    t = "-".join(t.split())
    t = t.replace("\\", "\\\\")
    for ch in ("&", "~", "{", "}", ":", "%", '"', ";", "[", "]"):
        t = t.replace(ch, "\\" + ch)
    return t


def _lyric_tokens(note_positions, lyrics, slots_per_bar):
    """Silben den Noten zuordnen: je Note eine Silbe, Noten ohne Wort bekommen '_'.

    Sonst rutschen die Wörter gegenüber den Noten, weil LilyPond die Silben
    einfach der Reihe nach auf die Noten verteilt."""
    if not note_positions:
        return []
    flat = [b * slots_per_bar + s for b, s in note_positions]
    by_note = {}
    for w in lyrics:
        k = w["bar"] * slots_per_bar + w["slot"]
        idx = min(range(len(flat)), key=lambda i: abs(flat[i] - k))
        by_note.setdefault(idx, []).append(w["text"])
    return ["--".join(_lily_escape(t) for t in by_note[i]) if i in by_note else "_"
            for i in range(len(flat))]


def write_lilypond(path, grid, beats_per_bar, tempo, lyrics=None):
    max_bar = max(b for b, _ in grid) if grid else 0
    slots_per_bar = beats_per_bar * SUB_PER_BEAT
    bars = [{} for _ in range(max_bar + 1)]
    for (bar, slot), evs in grid.items():
        bars[bar][slot] = evs

    def render(evs, dur):
        if len(evs) == 1:
            return LILY_NOTES[evs[0]["label"]] + dur
        return "< " + " ".join(LILY_NOTES[e["label"]] for e in evs) + " >" + dur

    lines = []
    lines.append('\\version "2.24.0"')
    lines.append("\\header {")
    lines.append('  title = "Trommelnoten (automatisch)"')
    lines.append("}")
    lines += _lily_paper_lines()
    lines.append("")
    lines.append("\\score {")
    lines.append(r"  \new DrumStaff \drummode {")
    lines.append(r"    \set Score.skipBars = ##t")
    lines.append(r"    \time " + _lily_time(beats_per_bar) + r" \tempo 4 = " + _lily_int(tempo))
    breaks = _line_breaks([(w["bar"], w["slot"], w.get("section")) for w in lyrics or []
                           if w.get("line_start")], slots_per_bar)
    lines += _lily_staff_lines(bars, slots_per_bar, beats_per_bar, render, breaks)
    lines.append("  }")
    if lyrics:
        note_positions = [(bar, slot) for bar in range(max_bar + 1) for slot in sorted(bars[bar])]
        tokens = _lyric_tokens(note_positions, lyrics, slots_per_bar)
        if tokens:
            lines.append("  \\addlyrics {")
            lines.append("    % Texte (Whisper); '_' = Schlag ohne Wort")
            lines.append("     " + " ".join(tokens))
            lines.append("  }")
    if breaks:
        lines.append(_LAYOUT_RAGGED)
    lines.append("}")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _lily_time(beats):
    return str(beats) + "/4"


def _lily_int(x):
    n = int(round(x))
    if abs(x - n) < 0.05:
        return str(n)
    return str(int(x))


def write_midi(path, grid, beats_per_bar, tempo):
    import mido
    mid = mido.MidiFile(ticks_per_beat=DIV)
    track = mido.MidiTrack()
    mid.tracks.append(track)
    track.append(mido.MetaMessage("set_tempo", tempo=int(60_000_000 / tempo), time=0))
    track.append(mido.MetaMessage("track_name", name="Trommel", time=0))
    track.append(mido.Message("program_change", channel=9, program=9, time=0))
    note_dur = DIV // SUB_PER_BEAT
    max_bar = max(b for b, _ in grid) if grid else 0
    prev_k = 0
    for bar in range(max_bar + 1):
        for slot in range(beats_per_bar * SUB_PER_BEAT):
            evs = grid.get((bar, slot))
            if not evs:
                prev_k = bar * (beats_per_bar * SUB_PER_BEAT) + slot
                continue
            k = bar * (beats_per_bar * SUB_PER_BEAT) + slot
            dticks = max(0, (k - prev_k) * note_dur)
            for i, ev in enumerate(evs):
                pitch = MIDI_NOTES[ev["label"]]
                track.append(mido.Message("note_on", note=pitch, velocity=int(ev["velocity"]), channel=9, time=dticks if i == 0 else 0))
                track.append(mido.Message("note_off", note=pitch, velocity=0, channel=9, time=max(1, note_dur // 2)))
            prev_k = k
    track.append(mido.MetaMessage("end_of_track", time=0))
    mid.save(str(path))


# ---------------------------------------------------------------- Lyrics (Whisper)
# Text (Speech-to-Text) mit Wort-Zeitstempeln via faster-whisper und
# anschließendes Alignment der Wörter in Trommel-Ereignisse/Slots.

_WHISPER_CACHE = {}


def _get_whisper(model_name="small", compute_type="int8"):
    key = (model_name, compute_type)
    if key not in _WHISPER_CACHE:
        try:
            from faster_whisper import WhisperModel
        except ImportError as e:
            raise SystemExit(
                "faster-whisper ist nicht installiert. "
                "Installation:  pip install faster-whisper  "
                "(bzw. ./venv/bin/pip install faster-whisper)") from e
        _WHISPER_CACHE[key] = WhisperModel(model_name, device="cpu", compute_type=compute_type)
    return _WHISPER_CACHE[key]


LYRICS_MODEL_DEFAULT = "medium"


def _whisper_pass(model, audio_path, language, use_vad, progress_cb):
    segments, info = model.transcribe(
        str(audio_path), beam_size=5, word_timestamps=True,
        language=language, vad_filter=use_vad,
        # ohne diese Bremse verhakt sich Whisper bei langen Liedern in
        # Wiederholungsschleifen und hört vor dem Ende auf
        condition_on_previous_text=False,
        # Sprache über mehrere Stellen bestimmen, nicht nur am (oft instrumentalen) Anfang
        language_detection_segments=4,
    )
    words = []
    for seg in segments:
        # Whisper-Halluzinationen (Sprechpause -> erfundener Text) filtern
        if getattr(seg, "no_speech_prob", 0.0) > 0.75:
            continue
        for w in seg.words or []:
            t = (getattr(w, "word", None) or getattr(w, "text", "") or "").strip()
            if not t:
                continue
            words.append({"text": t, "start": float(w.start), "end": float(w.end)})
        if progress_cb:
            try:
                progress_cb(f"Lyrics: {seg.end:.1f}s erkannt …")
            except Exception:
                pass
    return words, info


def transcribe_lyrics(audio_path, model_name=LYRICS_MODEL_DEFAULT, language=None,
                      progress_cb=None, use_vad=False):
    """Erkennt Text (Speech-to-Text) inkl. Wort-Zeitstempeln.

    use_vad=False ist Absicht: Whispers Sprachfilter ist auf gesprochene Sprache
    trainiert und verwirft gesungenen Text über einer lauten Band komplett
    (gemessen: 0 statt 63 Wörter). Findet der erste Durchgang gar nichts, wird
    mit umgekehrter Einstellung ein zweites Mal versucht.

    Gibt {words: [{text, start, end}], language, language_probability} zurück.
    progress_cb(text) wird pro Segment aufgerufen (z. B. Live-Anzeige in der UI).
    """
    model = _get_whisper(model_name)
    words, info = _whisper_pass(model, audio_path, language, use_vad, progress_cb)
    if not words:
        if progress_cb:
            try:
                progress_cb("Kein Text gefunden – zweiter Versuch mit anderer Einstellung …")
            except Exception:
                pass
        words, info = _whisper_pass(model, audio_path, language, not use_vad, progress_cb)
    return {
        "words": words,
        "language": info.language,
        "language_probability": float(info.language_probability or 0.0),
    }


# ---------------------------------------------------------------- vorgegebener Liedtext
# Whisper verhört sich bei Gesang über lauter Band. Kennt der Nutzer den Text,
# liefert Whisper nur noch die Zeitpunkte: beide Wortfolgen werden abgeglichen
# (Needleman-Wunsch), passende Wörter übernehmen Whispers Zeit, die übrigen
# werden in den Lücken dazwischen verteilt.

_KNOWN_MATCH_SIM = 0.6        # ab dieser Ähnlichkeit gilt ein Wortpaar als Treffer (Zeitanker)
_KNOWN_KEEP_EXTRA = 4         # so viele Whisper-Wörter am Stück ohne Gegenstück im Text bleiben
                              # erhalten (z. B. ein wiederholter Refrain, der nur einmal im Text steht)
_KNOWN_MIN_MATCH_FRAC = 0.3   # Anteil der längeren Textwörter (≥ 4 Buchstaben), die wiedergefunden
                              # werden müssen – sonst passt der Text offenbar nicht zur Aufnahme


def _norm_word(t):
    return re.sub(r"[^\w]", "", t.lower().replace("’", "'"))


def parse_lyrics_text(text):
    """Liedtext (wie aus dem Internet kopiert) -> Wortliste mit Struktur.

    Je Wort {text, line_start, section}: line_start markiert das erste Wort
    einer Textzeile, section trägt beim ersten Wort eines Abschnitts dessen
    Namen („Refrain“ aus „[Refrain]“ oder „Refrain:“). Wiederholungshinweise
    wie „(2x)“ fallen weg; Zeichensetzung bleibt am Wort, damit das Notenblatt
    den Text so zeigt, wie er eingegeben wurde."""
    words = []
    section = None
    for line in (text or "").splitlines():
        for m in re.finditer(r"\[([^\]]*)\]", line):
            section = m.group(1).strip() or section
        line = re.sub(r"\[[^\]]*\]|\{[^}]*\}", " ", line)
        line = re.sub(r"\(\s*(\d+\s*[x×]|[x×]\s*\d+)\s*\)", " ", line, flags=re.I)
        s = line.strip()
        if s.endswith(":") and len(s.split()) <= 3:
            section = s[:-1].strip() or section
            continue
        toks = [w for w in s.split() if _norm_word(w)]
        for i, w in enumerate(toks):
            words.append({"text": w, "line_start": i == 0, "section": section if i == 0 else None})
            if i == 0:
                section = None
    return words


def _word_sim(a, b):
    if a == b:
        return 1.0
    # kurze Wörter nur exakt, sonst passt „the“ zu „Entchen“ und „I“ zu „in“
    if min(len(a), len(b)) <= 3:
        return 0.0
    import difflib
    sm = difflib.SequenceMatcher(None, a, b)
    if sm.real_quick_ratio() < _KNOWN_MATCH_SIM:
        return 0.0
    return sm.ratio()


def _align_sequences(given, heard):
    """Globale Ausrichtung zweier normalisierter Wortfolgen.

    Gibt die Paare (i, j) zurück, die als Treffer gelten (Ähnlichkeit ≥ _KNOWN_MATCH_SIM)."""
    n, m = len(given), len(heard)
    gap = -1.0
    score = np.zeros((n + 1, m + 1))
    score[:, 0] = np.arange(n + 1) * gap
    score[0, :] = np.arange(m + 1) * gap
    sims = {}
    for i in range(1, n + 1):
        gi = given[i - 1]
        for j in range(1, m + 1):
            s = _word_sim(gi, heard[j - 1])
            if s >= _KNOWN_MATCH_SIM:
                sims[(i - 1, j - 1)] = s
                diag = 1.0 + s
            else:
                diag = -1.0
            score[i, j] = max(score[i - 1, j - 1] + diag, score[i - 1, j] + gap, score[i, j - 1] + gap)
    pairs = []
    i, j = n, m
    while i > 0 and j > 0:
        s = sims.get((i - 1, j - 1))
        diag = (1.0 + s) if s is not None else -1.0
        if score[i, j] == score[i - 1, j - 1] + diag:
            if s is not None:
                pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif score[i, j] == score[i - 1, j] + gap:
            i -= 1
        else:
            j -= 1
    return pairs[::-1]


def _spread(texts, t0, t1):
    """Verteilt Wörter nach Buchstabenzahl gleichmäßig über [t0, t1]."""
    if t1 - t0 < 0.12 * len(texts):
        t1 = t0 + 0.12 * len(texts)
    weights = [len(_norm_word(t)) + 1 for t in texts]
    total = float(sum(weights))
    out, t = [], t0
    for txt, wgt in zip(texts, weights):
        d = (t1 - t0) * wgt / total
        out.append({"text": txt, "start": t, "end": t + d})
        t += d
    return out


def apply_known_lyrics(heard_words, lyrics_text):
    """Ersetzt Whispers Wörter durch den vorgegebenen Liedtext, behält die Zeitpunkte.

    Gibt (words, stats) zurück. stats: given, matched, extra (behaltene
    Whisper-Wörter ohne Gegenstück im Text), ok (False = Text passt nicht zur
    Aufnahme; dann bleibt die Whisper-Erkennung unverändert)."""
    parsed = parse_lyrics_text(lyrics_text)
    given = [g["text"] for g in parsed]
    stats = {"given": len(given), "matched": 0, "extra": 0, "ok": False}
    if not given or not heard_words:
        return heard_words, stats
    pairs = _align_sequences([_norm_word(t) for t in given],
                             [_norm_word(w["text"]) for w in heard_words])
    stats["matched"] = len(pairs)
    long_given = sum(1 for t in given if len(_norm_word(t)) >= 4)
    long_matched = sum(1 for gi, _ in pairs if len(_norm_word(given[gi])) >= 4)
    if long_matched < max(1, _KNOWN_MIN_MATCH_FRAC * long_given):
        return heard_words, stats
    stats["ok"] = True

    out = []

    def tag(w, gi):
        w["line_start"] = parsed[gi]["line_start"]
        w["section"] = parsed[gi]["section"]
        return w

    def keep_extra(h):
        if len(h) >= _KNOWN_KEEP_EXTRA:
            # eigene Notenzeile, meist ein wiederholter Abschnitt
            out.extend(dict(w, line_start=(i == 0), section=None) for i, w in enumerate(h))
            stats["extra"] += len(h)

    def fill_gap(g0, g1, h0, h1, t_lo, t_hi, leading=False):
        # given[g0:g1] ohne Anker, heard[h0:h1] ohne Anker, zeitlich zwischen t_lo und t_hi.
        # Die Textwörter schließen an den vorigen Anker an (am Liedanfang: an den
        # nächsten) und belegen höchstens so viele gehörte Wörter, wie sie selbst
        # zählen – der Rest ist Gesang, der nicht im Text steht.
        g_txt = given[g0:g1]
        h = heard_words[h0:h1]
        if leading:
            # Vor dem ersten Textwort ist „gehörter Gesang" fast immer eine
            # Whisper-Erfindung im Intro („Music", „Thanks for watching")
            k = min(len(h), len(g_txt))
            h = h[len(h) - k:]
        if not g_txt:
            keep_extra(h)
            return
        k = min(len(h), len(g_txt))
        if leading:
            rest, used = h[:len(h) - k], h[len(h) - k:]
        else:
            used, rest = h[:k], h[k:]
        if used:
            t0, t1 = used[0]["start"], used[-1]["end"]
        else:
            t0, t1 = t_lo, t_hi
        out.extend(tag(w, g0 + i) for i, w in enumerate(_spread(g_txt, t0, t1)))
        keep_extra(rest)

    prev_g, prev_h = 0, 0
    first = heard_words[pairs[0][1]]
    lead = 0.4 * pairs[0][0]
    prev_end = max(0.0, first["start"] - lead)
    for gi, hj in pairs:
        w = heard_words[hj]
        fill_gap(prev_g, gi, prev_h, hj, prev_end, w["start"], leading=(prev_g == 0 and prev_h == 0))
        out.append(tag({"text": given[gi], "start": w["start"], "end": w["end"]}, gi))
        prev_g, prev_h, prev_end = gi + 1, hj + 1, w["end"]
    tail = 0.4 * (len(given) - prev_g)
    fill_gap(prev_g, len(given), prev_h, len(heard_words), prev_end, prev_end + tail)
    out.sort(key=lambda x: x["start"])
    return out, stats


def known_lyrics_info(stats):
    """Kurzer Satz für Kopfzeile/Fortschritt."""
    if not stats["ok"]:
        return (f"Vorgegebener Text passt nicht zur Aufnahme (nur {stats['matched']} von "
                f"{stats['given']} Wörtern wiedergefunden) – Whisper-Erkennung verwendet")
    s = f"Text vorgegeben: {stats['matched']}/{stats['given']} Wörter direkt zugeordnet"
    if stats["extra"]:
        s += f", {stats['extra']} gehörte Wörter ergänzt (nicht im Text)"
    return s


def align_words_to_notes(words, result, beats_per_bar, pad=0.15):
    """Ordnet jedem Wort Takt/Slot zu und sammelt die Schläge im Zeitfenster.

    Für jedes Wort [start-pad, end+pad] werden alle Trommel-Events in diesem
    Fenster als Kurzzeichen (K/S/H/O/L/M/C) mitgeliefert.
    """
    slots_per_bar = beats_per_bar * SUB_PER_BEAT
    events = sorted(result["events"], key=lambda e: e["time"])
    out = []
    ks = slot_indices(result, [w["start"] for w in words]) if words else []
    for w, k in zip(words, ks):
        a, b = w["start"] - pad, w["end"] + pad
        hits = [e for e in events if a <= e["time"] <= b]
        k = int(k)
        bar = k // slots_per_bar
        slot = k % slots_per_bar
        out.append({
            "text": w["text"],
            "start": float(w["start"]),
            "end": float(w["end"]),
            "bar": bar,
            "slot": slot,
            "beat": slot // SUB_PER_BEAT + 1,
            "notes": [CHARS[e["label"]] for e in hits],
            "line_start": w.get("line_start", False),
            "section": w.get("section"),
        })
    out.sort(key=lambda x: x["start"])
    return out


# ---------------------------------------------------------------- Textmelodie (gesungene Tonhöhen)
# Wählbare Zusatzfunktion: Text + die dazugehörigen Tonhöhen (f0 der Stimme),
# unabhängig von den Schlagzeugnoten.

# Suchbereich für die Singstimme. Wichtig: NICHT tiefer als C3 ansetzen – sonst
# rastet die Tonhöhenerkennung auf dem Bass ein (gemessen: Median E2 statt E3,
# über 80 % der „Melodie" lagen im Bassbereich) und man notiert die Basslinie.
VOCAL_FMIN_NOTE = "C3"
VOCAL_FMAX_NOTE = "C6"
VOCAL_RANGE_TEXT = f"{VOCAL_FMIN_NOTE}–{VOCAL_FMAX_NOTE}"


def extract_pitch_curve(y, sr=SR, progress_cb=None, isolate=True):
    """Stimmlage-Kurve (f0) der Singstimme.

    Erst wird der Gesang von der Begleitung getrennt, dann die Tonhöhe im
    Stimmbereich gesucht. Liefert (times, f0, voiced) als numpy-Arrays.
    """
    import librosa
    if isolate:
        if progress_cb:
            try:
                progress_cb("Gesang von der Begleitung trennen …")
            except Exception:
                pass
        sig = isolate_vocals(y, sr, progress_cb=progress_cb)
    else:
        sig, _ = librosa.effects.hpss(y)
    if progress_cb:
        try:
            progress_cb(f"f0-Analyse (Pyin, {VOCAL_RANGE_TEXT}) läuft …")
        except Exception:
            pass
    res = librosa.pyin(
        sig, fmin=float(librosa.note_to_hz(VOCAL_FMIN_NOTE)),
        fmax=float(librosa.note_to_hz(VOCAL_FMAX_NOTE)),
        frame_length=4096, hop_length=HOP, sr=sr)
    f0, voiced = res[0], res[1]
    times = librosa.times_like(f0, sr=sr, hop_length=HOP)
    return times, f0, voiced


def note_from_f0(f0_hz):
    """Hz -> (Notenname z. B. 'A#4', Cent-Abweichung)."""
    import librosa
    m = float(librosa.hz_to_midi(f0_hz))
    note = librosa.midi_to_note(int(round(m)))
    cents = int(round((m - round(m)) * 100))
    return note, cents


def align_words_to_melody(words, pitch):
    """Vergibt jedem Wort die Median-Tonhöhe im Wort-Zeitfenster.

    pitch = (times, f0, voiced) aus extract_pitch_curve() oder None.
    """
    out = []
    if pitch is None:
        for w in words:
            out.append({**w, "note": None, "f0_hz": None, "cents": None})
        return out
    times, f0, voiced = pitch
    for w in words:
        m = (times >= w["start"]) & (times <= w["end"]) & np.isfinite(f0)
        if voiced is not None:
            m = m & voiced
        if int(m.sum()) >= 2:
            med = float(np.median(f0[m]))
            note, cents = note_from_f0(med)
            out.append({**w, "note": note, "f0_hz": med, "cents": cents})
        else:
            out.append({**w, "note": None, "f0_hz": None, "cents": None})
    return out


def _lily_pitch(note):
    """Wissenschaftliche Notennotation (z. B. 'A#4' oder 'A♯4') -> LilyPond-Notenname.

    Diese LilyPond-Installation akzeptiert KEINE '#'/\\is-Varianten und auch kein
    'h' (deutsches B-nat). Sie verwendet: a–g, B-nat = 'b', B♭ = 'bes',
    Vorzeichen immer mit deutschen Namen (cis/dis/fis/... bzw. as/des/es/...)."""
    note = (note or "").replace("\u266f", "#").replace("\u266d", "b")
    m = re.match(r"([A-G])([#b]?)(\d+)", note)
    if not m:
        return None
    letter, acc, octv = m.group(1), m.group(2), int(m.group(3))
    base_map = {"A": "a", "B": "b", "C": "c", "D": "d", "E": "e", "F": "f", "G": "g"}
    sharp_map = {"A": "ais", "B": "bis", "C": "cis", "D": "dis", "E": "eis", "F": "fis", "G": "gis"}
    flat_map = {"A": "as", "B": "bes", "C": "ces", "D": "des", "E": "es", "F": "fes", "G": "ges"}
    if acc == "#":
        name = sharp_map[letter]
    elif acc == "b":
        name = flat_map[letter]
    else:
        name = base_map[letter]
    if octv >= 3:   # c = C3, c' = C4, c'' = C5 ...
        return name + "'" * (octv - 3)
    return name + "," * (3 - octv)  # c, = C2, c,, = C1


def write_text_melody(path, source, words, bpm, beats_per_bar, info=None):
    """Export: nur Text + dazugehörige Tonhöhen (keine Schlagzeugnoten)."""
    lines = []
    lines.append("=" * 62)
    lines.append("TEXT & MELDIE  (Vokaltxt + Tonhöhen, unabhängig von den Schlagzeugnoten)")
    lines.append("=" * 62)
    lines.append(f"Quelle        : {source}")
    lines.append(f"Tempo         : {bpm:.0f} BPM")
    lines.append(f"Taktart       : {beats_per_bar}/4")
    lines.append("")
    if info:
        lines.append(info)
        lines.append("")
    lines.append(f"{'Wort':<26}  {'Zeit (s)':<14}  {'Ton':<7}  {'Hz':>8}  {'Cent':>6}")
    lines.append("-" * 62)
    for w in words:
        note = w["note"] if w["note"] else "– (unvoiced)"
        hz = f"{w['f0_hz']:.1f}" if w["f0_hz"] else "–"
        cents = f"{w['cents']:+d}" if w["cents"] is not None else "–"
        lines.append(f"{w['text']:<26}  {w['start']:>6.2f}–{w['end']:>6.2f}  {note:<13}  {hz:>8}  {cents:>6}")
    lines.append("")
    lines.append("Hinweis: Ton = mittlerer f0-Wert im Wort-Zeitfenster (Stimmentrennung + Pyin, Bereich C3–C6).")
    lines.append("Bei dichten Arrangements kann die Erkennung auf andere Tonhöhen abdriften")
    lines.append("(z. B. Bass oder Lead). Cent = Abweichung von der nächsten Saubernote.")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _midi_of(note):
    """Wissenschaftliche Notation ('A#4', 'Bb2', ...) -> MIDI-Nummer; None wenn parsebar nicht."""
    n = (note or "").replace("\u266f", "#").replace("\u266d", "b")
    m = re.match(r"([A-G])([#b]?)(\d+)", n)
    if not m:
        return None
    semis = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}[m.group(1)]
    midi = (int(m.group(3)) + 1) * 12 + semis
    if m.group(2) == "#":
        midi += 1
    elif m.group(2) == "b":
        midi -= 1
    return midi


def _clef_for(words):
    """Schlüsselwahl nach Tonumfang: Median-Tonhoehe unter B3 -> Bassschlüssel, sonst Diskant.

    (Diese LilyPond hat kein \\autoClef – deshalb deterministische Wahl. So stehen
    tiefe Melodien im Bassschlüssel mittig statt unter dem Notensystem mit
    vielen Hilfslinien, wie es in Klaviernoten üblich ist.)"""
    midis = [m for m in (_midi_of(w.get("note")) for w in words) if m is not None]
    if not midis:
        return "treble", None
    med = sorted(midis)[len(midis) // 2]
    # Bassschlüssel statt Oktav-Diskant: notiert wird die klingende Tonhöhe, das
    # Blatt lässt sich also direkt am Instrument nachspielen.
    return ("bass" if med < 59 else "treble"), med


def _with_fallback_pitches(words):
    """Jedes Wort bekommt eine Tonhöhe: gemessene bleiben, fehlende erben die des
    nächstgelegenen gemessenen Nachbarn.

    Sonst verschwinden alle Wörter ohne messbare Tonhöhe aus dem Notenblatt und
    der Text dort liest sich anders als in der Textdatei. Geerbte Tonhöhen werden
    im Notenblatt als unsicher gekennzeichnet."""
    idx_voiced = [i for i, w in enumerate(words) if w.get("note")]
    if not idx_voiced:
        return []
    out = []
    for i, w in enumerate(words):
        if w.get("note"):
            out.append((w, w["note"], True))
        else:
            j = min(idx_voiced, key=lambda k: abs(k - i))
            out.append((w, words[j]["note"], False))
    return out


def write_melody_lilypond(path, words, result, beats_per_bar, tempo):
    """Notenblatt: Melodie (Tonhöhen) + Text darunter – ohne Trommel.

    Schlüssel wird automatisch nach dem Tonumfang gewählt."""
    slots_per_bar = beats_per_bar * SUB_PER_BEAT
    entries = _with_fallback_pitches(words)
    if not entries:
        return None
    bars_map = {}
    max_slot = -1
    starts = []
    for (w, note, sure), k in zip(entries, slot_indices(result, [w["start"] for w, _, _ in entries])):
        k = int(k)
        max_slot = max(max_slot, k)
        if w.get("line_start"):
            starts.append((k // slots_per_bar, k % slots_per_bar, w.get("section")))
        bars_map.setdefault((k // slots_per_bar, k % slots_per_bar), []).append((w, note, sure))
    max_bar = max_slot // slots_per_bar
    bars = [{} for _ in range(max_bar + 1)]
    for (bar, slot), items in bars_map.items():
        bars[bar][slot] = items

    clef, med_midi = _clef_for(words)
    clef_name = "Bass (F)" if clef == "bass" else "Diskant (G)"
    n_unsure = sum(1 for _, _, sure in entries if not sure)

    def render(items, dur):
        pitches = [p for p in (_lily_pitch(n) for _, n, _ in items) if p]
        if not pitches:
            return "r" + dur
        if len(pitches) == 1:
            return pitches[0] + dur
        return "< " + " ".join(pitches) + " >" + dur

    lines = []
    lines.append('\\version "2.24.0"')
    lines.append("\\header {")
    lines.append('  title = "Text & Melodie (automatisch)"')
    # Kurz halten und umbrechen lassen – lange Zeilen ragen sonst über den Rand hinaus
    sub = f"Schlüssel: {clef_name}"
    if med_midi is not None:
        sub += f" · Median MIDI {med_midi}"
    if n_unsure:
        sub += f" · Wörter in Klammern: Tonhöhe geschätzt ({n_unsure} von {len(entries)})"
    lines.append(f'  subtitle = \\markup \\wordwrap-string #"{sub}"')
    lines.append("}")
    lines += _lily_paper_lines()
    lines.append("")
    lines.append("\\score {")
    lines.append("  \\new Staff {")
    lines.append(f'    \\clef "{clef}"')
    lines.append(r"    \set Score.skipBars = ##t")
    lines.append(r"    \time " + _lily_time(beats_per_bar) + r" \tempo 4 = " + _lily_int(tempo))
    breaks = _line_breaks(starts, slots_per_bar)
    lines += _lily_staff_lines(bars, slots_per_bar, beats_per_bar, render, breaks)
    lines.append("  }")
    lines.append("  \\addlyrics {")
    lines.append("    % Text unter den Melodie-Noten; (Klammern) = Tonhöhe geschätzt")
    tokens = []
    for bar in range(max_bar + 1):
        for slot in sorted(bars[bar]):
            syls = []
            for w, _note, sure in bars[bar][slot]:
                if sure:
                    syls.append(_lily_escape(w["text"]))
                else:
                    plain = re.sub(r'["\\]', "", w["text"])
                    syls.append(f'"({plain})"')
            tokens.append("--".join(syls))
    lines.append("     " + (" ".join(tokens) if tokens else ""))
    lines.append("  }")
    if breaks:
        lines.append(_LAYOUT_RAGGED)
    lines.append("}")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return Path(path)


# ---------------------------------------------------------------- Handkorrektur (UI)
# Die UI zeigt Raster und Wörter als bearbeitbare Tabellen; diese Funktionen
# machen daraus wieder die Strukturen, mit denen die Exporter arbeiten.

CHAR_TO_LABEL = {c: lab for lab, c in CHARS.items()}
CORRECTIONS_DIR = Path(__file__).parent / "korrekturen"


def slot_time(result, k):
    """Umkehrung von slot_indices: Sechzehntel-Index -> Zeit in Sekunden."""
    raw = float(k) + int(result.get("slot_shift", 0))
    bt = result.get("beat_times")
    if bt is not None and len(bt) >= 2:
        bt = np.asarray(bt, dtype=float)
        ph = (raw + result.get("slot_offset", 0.0)) / SUB_PER_BEAT
        per = float(np.median(np.diff(bt)))
        if ph < 0:
            return float(bt[0] + ph * per)
        if ph > len(bt) - 1:
            return float(bt[-1] + (ph - (len(bt) - 1)) * per)
        return float(np.interp(ph, np.arange(len(bt)), bt))
    return float(result["t0"] + raw * 60.0 / result["bpm"] / SUB_PER_BEAT)


def parse_grid_cell(text):
    """Zelleninhalt wie „K H“ oder „·“ -> (Labels, unbekannte Zeichen)."""
    labels, bad = [], []
    for ch in re.sub(r"[\s·.,;+/-]", "", (text or "").upper()):
        lab = CHAR_TO_LABEL.get(ch)
        if lab is None:
            bad.append(ch)
        elif lab not in labels:
            labels.append(lab)
    return labels, bad


def grid_from_cells(cells, result, beats_per_bar):
    """Bearbeitetes Raster (je Takt eine Liste Zelltexte) -> neues grid.

    Unveränderte Schläge behalten Zeit und Lautstärke aus der Analyse; neu
    eingetragene bekommen die Rasterzeit und eine mittlere Lautstärke und sind
    mit edited=True markiert. Aktualisiert result["events"]. Gibt (grid,
    fehler) zurück; fehler ist eine Liste lesbarer Meldungen."""
    slots_per_bar = beats_per_bar * SUB_PER_BEAT
    old = {}
    for ev in result["events"]:
        old.setdefault((ev.get("bar"), ev.get("slot"), ev["label"]), ev)
    vels = [ev["velocity"] for ev in result["events"]]
    default_vel = int(np.median(vels)) if vels else 90
    grid, events, errors = {}, [], []
    for bar, row in enumerate(cells):
        for slot, text in enumerate(row[:slots_per_bar]):
            labels, bad = parse_grid_cell(text)
            if bad:
                errors.append(f"Takt {bar + 1}, Sechzehntel {slot + 1}: unbekannt „{''.join(bad)}“")
            for lab in labels:
                ev = old.get((bar, slot, lab))
                if ev is None:
                    ev = {"time": slot_time(result, bar * slots_per_bar + slot), "label": lab,
                          "velocity": default_vel, "bar": bar, "slot": slot, "edited": True}
                events.append(ev)
                grid.setdefault((bar, slot), []).append(ev)
    for v in grid.values():
        v.sort(key=lambda e: e["label"] != "kick")
    result["events"] = sorted(events, key=lambda e: e["time"])
    return grid, errors


def normalize_note(text):
    """Eingabe wie „a3“, „G#3“, „Bb2“, „H3“ -> 'G♯3'-Schreibweise; '' bleibt ''; None = ungültig."""
    t = (text or "").strip()
    if not t or t in ("–", "-"):
        return ""
    # deutsche Schreibweise: H = B, fis = F#, es/as = Eb/Ab, des = Db
    m = re.fullmatch(r"([a-hA-H])(is|es|s)?(\d)", t)
    if m and m.group(2):
        acc = "#" if m.group(2) == "is" else "b"
        t = m.group(1) + acc + m.group(3)
    t = t[0].upper() + t[1:]
    if t[0] == "H":
        t = "B" + t[1:]
    midi = _midi_of(t)
    if midi is None or not 36 <= midi <= 96:
        return None
    import librosa
    return librosa.midi_to_note(midi)


def words_from_rows(rows):
    """Bearbeitete Worttabelle -> (words, fehler).

    rows: dicts mit text, start, end, note, line_start, section, f0_hz.
    words hat dieselben Felder wie align_words_to_melody (note, f0_hz, cents)
    plus line_start/section."""
    words, errors = [], []
    for i, r in enumerate(rows):
        text = str(r.get("text") or "").strip()
        if not text:
            continue
        try:
            start = float(r.get("start"))
        except (TypeError, ValueError):
            errors.append(f"Zeile {i + 1} („{text}“): Startzeit fehlt")
            continue
        try:
            end = float(r.get("end"))
        except (TypeError, ValueError):
            end = start + 0.3
        end = max(end, start + 0.05)
        note = normalize_note(r.get("note"))
        if note is None:
            errors.append(f"Zeile {i + 1} („{text}“): Ton „{r.get('note')}“ unbekannt (Beispiel: A3, F#4, Bb3)")
            note = ""
        f0 = r.get("f0_hz")
        f0 = float(f0) if f0 not in (None, "") and np.isfinite(float(f0)) else None
        cents = None
        if note:
            if f0 is not None and note_from_f0(f0)[0] == note:
                cents = note_from_f0(f0)[1]         # Ton unverändert: Messung behalten
            else:
                import librosa
                f0, cents = float(librosa.note_to_hz(note)), 0
        else:
            f0 = None
        section = str(r.get("section") or "").strip() or None
        words.append({"text": text, "start": start, "end": end,
                      "note": note or None, "f0_hz": f0, "cents": cents,
                      "line_start": bool(r.get("line_start")) or bool(section), "section": section})
    words.sort(key=lambda w: w["start"])
    return words, errors


def save_corrections(name, audio_path, result, beats_per_bar, original_events, words=None):
    """Korrigierte Fassung als JSON ablegen – Grundlage, um das Modell später
    auch mit echten (statt nur synthetischen) Aufnahmen zu trainieren."""
    import json
    CORRECTIONS_DIR.mkdir(exist_ok=True)
    ev = lambda e: {"time": round(float(e["time"]), 4), "label": e["label"],
                    "velocity": int(e["velocity"]), "edited": bool(e.get("edited"))}
    data = {
        "audio": str(audio_path) if audio_path else None,
        "bpm": float(result["bpm"]), "beats_per_bar": beats_per_bar,
        "original": [ev(e) for e in original_events],
        "corrected": [ev(e) for e in result["events"]],
        "words": [{k: w.get(k) for k in ("text", "start", "end", "note", "line_start", "section")}
                  for w in words] if words else None,
    }
    path = CORRECTIONS_DIR / f"{_safe_name(name, 'song')}.json"
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    return path


def write_text(path, source, result, grid, beats_per_bar, lyrics=None, lyrics_info=None):
    bpm = result["bpm"]
    counts = {k: 0 for k in EVENT_ORDER}
    for evs in grid.values():
        for ev in evs:
            counts[ev["label"]] = counts.get(ev["label"], 0) + 1
    total = sum(counts.values())
    max_bar = max(b for b, _ in grid) if grid else 0
    slots_per_bar = beats_per_bar * SUB_PER_BEAT

    lines = []
    lines.append("=" * 60)
    lines.append("TROMMELNOTEN (automatisch generiert, ML-Klassifikation)")
    lines.append("=" * 60)
    lines.append(f"Quelle        : {source}")
    lines.append(f"Tempo         : {bpm:.0f} BPM" + (" (geschätzt)" if result["bpm_estimated"] else ""))
    lines.append(f"Taktart       : {beats_per_bar}/4")
    lines.append(f"Takte         : {max_bar + 1}")
    lines.append(f"Schläge gesamt: {total}")
    lines.append(f"Abgedeckt     : {coverage_text(result)}")
    lines.append("")
    lines.append("Legende:  K=Kick   S=Snare   H=Hi-Hat (zu)   O=Hi-Hat (auf)")
    lines.append("          L=Tom tief   M=Tom mittel   C=Crash   .=leer")
    lines.append("")
    for name, n in counts.items():
        if n:
            lines.append(f"  {NAMES_DE[name]:<15}: {n}")
    lines.append("")
    lines.append("-" * 60)
    lines.append("NOTENBLATT  (1 Spalte = 16tel-Note, Leerzeichen-Trennung an Taktgliedern)")
    lines.append("-" * 60)
    for bar in range(max_bar + 1):
        tokens = []
        for slot in range(slots_per_bar):
            evs = grid.get((bar, slot))
            if evs:
                toks = [CHARS[ev["label"]] for ev in evs]
                tokens.append(" ".join(toks))
            else:
                tokens.append(".")
            if (slot + 1) % SUB_PER_BEAT == 0 and slot + 1 < slots_per_bar:
                tokens.append("")
        lines.append(f"Takt {bar + 1:>3}  | " + "  ".join(
            t for t in tokens if t != ""
        ).rstrip() + " |")
    lines.append("")
    if lyrics:
        lines.append("-" * 60)
        lines.append("TEXT UND NOTEN  (Wörter aus Speech-to-Text, Noten im Zeitfenster ±0.15 s)")
        lines.append("-" * 60)
        if lyrics_info:
            lines.append(lyrics_info)
            lines.append("")
        by_bar = {}
        for w in lyrics:
            by_bar.setdefault(w["bar"], []).append(w)
        for bar in sorted(by_bar):
            parts = []
            for w in by_bar[bar]:
                notes = " ".join(w["notes"]) if w["notes"] else "·"
                parts.append(f'"{w["text"]}" {w["start"]:.2f}s  {notes}')
            lines.append(f"Takt {bar + 1:>3}  | " + "   ·   ".join(parts) + " |")
        lines.append("")
    lines.append("-" * 60)
    lines.append("ALLE SCHLÄGE  (zeitlich sortiert)")
    lines.append("-" * 60)
    lines.append(f"{'Nr':>4}  {'Zeit':>7}  {'Takt.Schlag':>11}  {'Element':<15}  {'Lautst.':>6}")
    idx = 0
    flat = []
    for ev, k in zip(result["events"], slot_indices(result, [e["time"] for e in result["events"]])):
        k = int(k)
        bar = k // slots_per_bar + 1
        beat = (k % slots_per_bar) // SUB_PER_BEAT + 1
        sixteenth = (k % SUB_PER_BEAT) + 1
        flat.append((ev, bar, beat, sixteenth))
    flat.sort(key=lambda x: x[0]["time"])
    for ev, bar, beat, sixteenth in flat:
        idx += 1
        lines.append(f"{idx:>4}  {ev['time']:>7.3f}s  {bar}.{beat}.{sixteenth:<6}  {NAMES_DE[ev['label']]:<15}  {ev['velocity']:>6}")
    lines.append("")
    lines.append("Hinweis: Klassifikation = ML (multi-Label) auf synthetischen Trommelsamples trainiert,")
    lines.append("mit Heuristik-Fallback. Prüfe die Noten gegen das Original; bei dichten Grooves")
    lines.append("können Überlappungen (Kick+Hat, Snare+Hat) vereinfacht werden.")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def selftest():
    import librosa
    print("Selbsttest: synthetische Trommelspur (alle 7 Instrumente) wird klassifiziert \u2026")
    sr = SR

    def bandpass(sig, lo, hi):
        S = np.fft.rfft(sig)
        f = np.fft.rfftfreq(len(sig), 1 / sr)
        S[(f < lo) | (f > hi)] = 0
        return np.real(np.fft.irfft(S, n=len(sig)))

    def make(len_s, fn):
        t = np.arange(int(len_s * sr)) / sr
        return fn(t)

    rng = np.random.default_rng
    # kurze, nicht ueberlappende Schläge mit unterschiedlichen Sustain
    kick     = make(0.14, lambda t: (np.sin(2 * np.pi * 50 * t) + 0.3 * np.sin(2 * np.pi * 80 * t)) * np.exp(-t / 0.06) * 2.0)
    snare    = bandpass(make(0.12, lambda t: 1.6 * np.sin(2 * np.pi * 170 * t) * np.exp(-t / 0.03) + 1.3 * rng(1).normal(size=len(t)) * np.exp(-t / 0.025)), 500, 3200)
    hat_cl   = bandpass(make(0.07, lambda t: 1.7 * rng(2).normal(size=len(t)) * np.exp(-t / 0.013)), 5000, 11000)
    hat_op   = bandpass(make(0.28, lambda t: 1.5 * rng(3).normal(size=len(t)) * np.exp(-t / 0.075)), 5000, 11000)
    tom_low  = make(0.30, lambda t: 1.8 * (np.sin(2 * np.pi * 90 * t) + 0.4 * np.sin(2 * np.pi * 110 * t)) * np.exp(-t / 0.10))
    tom_mid  = make(0.30, lambda t: 1.8 * (np.sin(2 * np.pi * 180 * t) + 0.4 * np.sin(2 * np.pi * 220 * t)) * np.exp(-t / 0.09))
    crash    = bandpass(make(0.60, lambda t: 1.8 * rng(4).normal(size=len(t)) * np.exp(-t / 0.22)), 2500, 12000)

    signals = {
        "kick": kick, "snare": snare,
        "hat_closed": hat_cl, "hat_open": hat_op,
        "tom_low": tom_low, "tom_mid": tom_mid, "crash": crash,
    }

    slot = 0.22
    lead = 0.15
    hits = [
        ("kick", 0), ("hat_closed", 1), ("snare", 2), ("hat_open", 3),
        ("tom_low", 4), ("tom_mid", 5), ("crash", 6), ("kick", 7),
    ]
    n = int((lead + len(hits) * slot + 0.1) * sr)
    y = np.zeros(n)
    for lab, idx in hits:
        sig = signals[lab]
        t0 = lead + idx * slot
        i0 = int(t0 * sr)
        i1 = min(n, i0 + len(sig))
        y[i0:i1] += sig[: i1 - i0]
    y = (y / (np.max(np.abs(y)) + 1e-9)).astype(np.float32)

    D = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP))
    freqs = np.fft.rfftfreq(N_FFT, 1 / sr)
    env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=HOP)
    ofr = librosa.onset.onset_detect(onset_envelope=env, delta=0.06, wait=2, backtrack=True, units="frames", hop_length=HOP, sr=sr)
    times = librosa.frames_to_time(ofr, sr=sr, hop_length=HOP)
    strengths = env[ofr]
    p90 = float(np.percentile(strengths, 90)) if len(strengths) else 0.0

    ok = 0
    import drum_ml
    try:
        model = drum_ml.get_model()
    except Exception:
        model = None
    D_ml = drum_ml.analysis_stft(y) if str((model or {}).get("features", "")).startswith("percussive") else D
    print("  Vergleich: Heuristik vs. ML-Klassifikator")
    ok_h = ok_m = 0
    for lab, idx in hits:
        at = lead + idx * slot
        cand = [i for i in range(len(times)) if abs(float(times[i]) - at) < 0.10]
        if not cand:
            print(f"  {lab:<11} -> kein Onset (Fehler)")
            continue
        i = min(cand, key=lambda i: abs(float(times[i]) - at))
        got_h = classify_one(int(ofr[i]), D, freqs, float(strengths[i]), p90)
        got_m = drum_ml.label_frames([int(ofr[i])], D_ml, freqs, model)[0] if model else []
        gh = got_h == lab
        gm = lab in got_m
        ok_h += gh
        ok_m += gm
        print(f"  {lab:<11} Heuristik={got_h:<11} {'OK ' if gh else 'FEHL'} | ML={','.join(got_m):11} {'OK ' if gm else 'FEHL'}")
    print(f"Ergebnis: Heuristik {ok_h}/{len(hits)} korrekt." + (f" ML {ok_m}/{len(hits)} korrekt." if model else ""))


# ---------------------------------------------------------------- LilyPond
# Reihung: LILYPOND-Env > PATH > bekannte lokale Installationen.
LILYPOND_FALLBACK_PATHS = (
    "/home/thomas/lilypond-2.26.0-linux-x86_64/lilypond-2.26.0/bin/lilypond",
    "/usr/local/bin/lilypond",
)


def find_lilypond() -> str | None:
    """LilyPond-Binary finden (Env LILYPOND, PATH, bekannte Pfade)."""
    env = os.environ.get("LILYPOND", "").strip()
    if env and Path(env).exists():
        return env
    p = shutil.which("lilypond")
    if p:
        return p
    for cand in LILYPOND_FALLBACK_PATHS:
        if Path(cand).exists():
            return cand
    return None


def render_lilypond_pdf(ly_path, pdf_path=None, timeout=900, log_path=None) -> Path | None:
    """Render .ly via LilyPond zu PDF. Returnt Pfad, sonst None.

    Wichtig: Ein bereits vorhandenes (veraltetes) PDF wird vorher gelöscht und zählt
    NICHT als Erfolg. stdout/stderr landen optional in log_path (Fehler-Diagnose)."""
    lily = find_lilypond()
    if not lily:
        return None
    ly_path = Path(ly_path)
    if pdf_path is not None:
        base = Path(pdf_path).with_suffix("")
    else:
        base = ly_path.with_suffix("")
    out = base.with_suffix(".pdf")
    try:
        out.unlink(missing_ok=True)          # altes PDF nicht als Erfolg durchgehen lassen
    except Exception:
        pass
    try:
        proc = subprocess.run([lily, "-o", str(base), str(ly_path)],
                              check=False, capture_output=True, text=True, timeout=timeout)
    except Exception as e:  # Timeout o. ä.
        if log_path is not None:
            try:
                Path(log_path).write_text(f"LilyPond-Start/Timeout fehlgeschlagen: {e}\n", encoding="utf-8")
            except Exception:
                pass
        return None
    if log_path is not None:
        try:
            Path(log_path).write_text(((proc.stdout or "") + "\n" + (proc.stderr or ""))[-40000:], encoding="utf-8")
        except Exception:
            pass
    if not out.exists():
        return None
    return out
