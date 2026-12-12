# -*- coding: utf-8 -*-
"""Trainierter Trommel-Klassifikator (#2: ML statt LLM, kein LLM nötig).

Kompakter sklearn-Klassifikator (StandardScaler + Logistic Regression) auf
diversifizierten synthetischen Trommelsamples trainiert (Kick, Snare,
Hi-Hat offen/zu, Tom tief/mittel, Crash).

Feature pro Onset (16-dim):
  8x Bänder-Anteil (20-100-250-500-1500-3000-5000-8000-1e4 Hz)
  4x Abklingdauer in ms (20-250, 200-1200, 1500-4000, 4000-15000 Hz)
  spektral-Zentroid, Log-Flatness, relative Onset-Stärke, Bass-Anteil

Modell-Cache: drum_model.joblib im Projektordner.
Eigene Modelle: env DRUM_MODEL_PATH (joblib-Datei, gleiche Struktur).
Fallback ohne sklearn: main.classify_one (Heuristik).
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

SR = 22050
HOP = 512
N_FFT = 2048
BANDS = [(20, 100), (100, 250), (250, 500), (500, 1500),
         (1500, 3000), (3000, 5000), (5000, 8000), (8000, 20000)]
N_FEATURES = 8 + 4 + 5  # Raten + Decay + rest (inkl. Sustain-Flag)
# Getestet und wieder verworfen: Energiezuwachs je Band gegenüber den Frames davor
# ("Transiente"). Klingt plausibel für Kick unter Bass, verschlechterte aber beide
# Benchmarks deutlich – bei isolierten Samples ist die Vorgeschichte still, im Mix
# nicht, das Merkmal trennt also die Datenquellen statt der Instrumente.

try:
    import joblib
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    _HAVE_SKLEARN = True
except ImportError:
    _HAVE_SKLEARN = False

_LOCAL_MODEL = Path(__file__).with_name("drum_model.joblib")

# Version des Trainings. Wird erhöht, wenn sich Features oder Trainingsdaten
# ändern – ein älteres drum_model.joblib wird dann automatisch neu trainiert.
MODEL_VERSION = 6


# ---------------------------------------------------------------- synthese
def _bp(sig, lo, hi):
    S = np.fft.rfft(sig)
    f = np.fft.rfftfreq(len(sig), 1 / SR)
    S[(f < lo) | (f > hi)] = 0
    return np.real(np.fft.irfft(S, n=len(sig)))


def _t(n, sr=None):
    sr = sr or SR
    return np.arange(int(n * sr), dtype=np.float32) / sr


def gen_kick(rng):
    """Bassdrum mit Körper UND Schlegel-Anschlag.

    Der reine Tiefton-Anteil (40–100 Hz) klingt über mehrere Frames nach und wird
    von der perkussiven Trennung als harmonisch aussortiert – übrig bleibt der
    helle Anschlag des Schlegels bei 1–5 kHz. Ohne den im Training findet der
    Klassifikator in echten Aufnahmen praktisch keine Kicks (gemessen: 10 Stück
    in einem ganzen Rocksong)."""
    fc = rng.uniform(40, 75)
    dec = rng.uniform(0.035, 0.09)
    t = _t(rng.uniform(0.09, 0.18))
    s = np.sin(2 * np.pi * (fc + 25 * np.exp(-t / 0.02)) * t) * np.exp(-t / dec)
    s += 0.3 * np.sin(2 * np.pi * fc * 1.6 * t) * np.exp(-t / (dec * 1.8))
    s += rng.normal(0, 0.25, t.size) * np.exp(-t / (dec * 0.7))
    s = _bp(s, 20, 220)
    # Schlegel-Klick: kurzer, breitbandiger Anschlag (je nach Abmischung stärker)
    click_dec = rng.uniform(0.004, 0.012)
    click = np.random.default_rng(rng.integers(10**6)).normal(size=t.size) * np.exp(-t / click_dec)
    click += 0.5 * np.sin(2 * np.pi * rng.uniform(1800, 4200) * t) * np.exp(-t / click_dec)
    s = s / (np.abs(s).max() + 1e-9)
    click = _bp(click, 1000, 6000)
    return s + click / (np.abs(click).max() + 1e-9) * float(rng.uniform(0.15, 0.6))


def gen_snare(rng):
    dec_t, dec_n = rng.uniform(0.022, 0.05), rng.uniform(0.025, 0.07)
    t = _t(max(0.14, dec_n * 4.5))
    s = 1.1 * np.sin(2 * np.pi * rng.uniform(155, 215) * t) * np.exp(-t / dec_t) \
        + np.random.default_rng(rng.integers(10**6)).normal(size=t.size) * 1.3 * np.exp(-t / dec_n)
    return _bp(s, 350, 9000)


def _gen_hat(rng, kind):
    if kind == "closed":
        dur, dec = rng.uniform(0.06, 0.10), rng.uniform(0.008, 0.02)
    else:
        dur, dec = rng.uniform(0.22, 0.40), rng.uniform(0.05, 0.12)
    t = _t(dur)
    s = np.random.default_rng(rng.integers(10**6)).normal(size=t.size) * np.exp(-t / dec)
    return _bp(s, 5500, 13000)


def gen_hat_closed(rng):
    return _gen_hat(rng, "closed")


def gen_hat_open(rng):
    return _gen_hat(rng, "open")


def gen_tom(rng, low):
    f0 = rng.uniform(70, 110) if low else rng.uniform(150, 230)
    dec = rng.uniform(0.08, 0.15)
    t = _t(0.34)
    s = 1.6 * np.sin(2 * np.pi * f0 * t) * np.exp(-t / dec) \
        + 0.5 * np.sin(2 * np.pi * f0 * 1.55 * t) * np.exp(-t / (dec * 1.15)) \
        + 0.15 * np.random.default_rng(rng.integers(10**6)).normal(size=t.size) * np.exp(-t / (dec * 0.6))
    return s if low else _bp(s, 110, 1000)


def gen_crash(rng):
    dec = rng.uniform(0.18, 0.34)
    t = _t(rng.uniform(0.5, 0.75))
    s = np.random.default_rng(rng.integers(10**6)).normal(size=t.size) * np.exp(-t / dec)
    s += 0.3 * np.sin(2 * np.pi * rng.uniform(3500, 6000) * t) * np.exp(-t / (dec * 0.6))
    return _bp(s, 2000, 12500)


GENERATORS = {
    "kick": gen_kick,
    "snare": gen_snare,
    "hat_closed": gen_hat_closed,
    "hat_open": gen_hat_open,
    "tom_low": lambda r: gen_tom(r, True),
    "tom_mid": lambda r: gen_tom(r, False),
    "crash": gen_crash,
}


# Lautstärke der Instrumente zueinander, wie in einer echten Abmischung:
# Kick und Snare tragen den Beat, Hi-Hats liegen deutlich darunter. Ohne dieses
# Gefälle sieht der Klassifikator nie eine leise Hi-Hat unter einem lauten Kick
# und überhört sie später im Lied.
MIX_LEVELS = {
    "kick": (0.8, 1.15),
    "snare": (0.75, 1.1),
    "hat_closed": (0.22, 0.7),
    "hat_open": (0.25, 0.75),
    "tom_low": (0.5, 0.95),
    "tom_mid": (0.5, 0.95),
    "crash": (0.45, 0.95),
}


def guitar_wall(rng, n, bpm=110.0, level=0.9):
    """Verzerrte Rhythmusgitarre (Powerchords, hart geclippt).

    Der harte Anschlag und das breitbandige Rauschen einer Zerrgitarre sehen im
    Spektrum aus wie eine Snare oder ein Tom – ohne solche Beispiele notiert der
    Klassifikator jeden Gitarrenschlag als Trommel."""
    out = np.zeros(int(n), dtype=np.float32)
    t_all = np.arange(int(n), dtype=np.float32) / SR
    step = 60.0 / bpm / float(rng.choice([1.0, 2.0, 2.0, 4.0]))   # Viertel bis Sechzehntel
    roots = [61.7, 65.4, 73.4, 82.4, 87.3, 98.0, 110.0, 123.5]
    drive = float(rng.uniform(3.0, 7.0))
    for i in range(int(n / SR / step) + 1):
        if rng.random() > 0.85:
            continue
        f0 = float(rng.choice(roots))
        dur = step * float(rng.uniform(0.45, 1.05))
        i0, i1 = int(i * step * SR), min(int(n), int((i * step + dur) * SR))
        if i1 <= i0:
            continue
        t = t_all[: i1 - i0]
        sig = np.zeros_like(t)
        for f in (f0, f0 * 1.5, f0 * 2.0):
            for k, a in enumerate((1.0, 0.7, 0.5, 0.35, 0.25, 0.15), start=1):
                sig += a * np.sin(2 * np.pi * f * k * t + rng.uniform(0, 6.28))
        env = np.minimum(t / 0.004, 1.0) * np.exp(-t / max(dur * 0.6, 1e-3))
        out[i0:i1] += np.tanh(drive * sig / (np.abs(sig).max() + 1e-9)) * env * float(rng.uniform(0.6, 1.0))
    S = np.fft.rfft(out)                       # Lautsprecherbox
    f = np.fft.rfftfreq(int(n), 1 / SR)
    S[(f < float(rng.uniform(70, 110))) | (f > float(rng.uniform(5000, 7000)))] = 0
    out = np.real(np.fft.irfft(S, n=int(n))).astype(np.float32)
    return out * level / (np.abs(out).max() + 1e-9)


def music_bed(rng, n, bpm=110.0, level=0.8, guitar_prob=0.45):
    """Begleitung ohne Schlagzeug: Bass, Akkorde, Gesangslinie, Raumrauschen.

    Im echten Lied liegt über jedem Trommelschlag Musik – vor allem der Bass
    füllt genau die Bänder, an denen der Kick erkannt wird. Wer nur auf isolierten
    Trommeln trainiert, findet im Mix keine Kicks mehr."""
    out = np.zeros(int(n), dtype=np.float32)
    t_all = np.arange(int(n), dtype=np.float32) / SR
    beat = 60.0 / bpm

    def tone(f0, t0, dur, amp, partials, attack=0.012):
        i0, i1 = int(t0 * SR), min(int(n), int((t0 + dur) * SR))
        if i1 <= i0:
            return
        t = t_all[: i1 - i0]
        env = np.minimum(t / attack, 1.0) * np.exp(-t / max(dur * 0.7, 1e-3))
        sig = np.zeros_like(t)
        for k, a in enumerate(partials, start=1):
            sig += a * np.sin(2 * np.pi * f0 * k * t + rng.uniform(0, 6.28))
        out[i0:i1] += sig * env * amp

    n_beats = int(n / SR / beat) + 1
    bass_notes = [38.9, 41.2, 43.7, 49.0, 55.0, 58.3, 61.7, 65.4, 73.4, 82.4]
    for i in range(n_beats):
        if rng.random() < 0.9:
            tone(float(rng.choice(bass_notes)), i * beat, beat * rng.uniform(0.6, 1.0),
                 float(rng.uniform(0.35, 0.7)), [1.0, 0.55, 0.3, 0.18, 0.1])
    for i in range(0, n_beats, 2):   # Akkorde (Gitarre/Keys)
        root = float(rng.choice([146.8, 164.8, 174.6, 196.0, 220.0, 246.9]))
        for mult in (1.0, rng.choice([1.19, 1.26]), 1.5):
            tone(root * float(mult), i * beat, beat * 1.8, float(rng.uniform(0.1, 0.22)),
                 [1.0, 0.5, 0.28, 0.14], attack=0.03)
    for i in range(n_beats):         # Gesangsartige Linie mit Vibrato
        if rng.random() < 0.55:
            f = float(rng.uniform(240, 560))
            i0, i1 = int(i * beat * SR), min(int(n), int((i + 0.85) * beat * SR))
            if i1 <= i0:
                continue
            t = t_all[: i1 - i0]
            vib = 1 + 0.012 * np.sin(2 * np.pi * rng.uniform(4.5, 6.5) * t)
            env = np.minimum(t / 0.05, 1.0) * np.exp(-t / 0.5)
            out[i0:i1] += float(rng.uniform(0.12, 0.26)) * env * (
                np.sin(2 * np.pi * f * vib * t)
                + 0.4 * np.sin(2 * np.pi * 2 * f * vib * t)
                + 0.2 * np.sin(2 * np.pi * 3 * f * vib * t))
    out += rng.normal(0, 0.004, int(n)).astype(np.float32)
    out = out / (np.abs(out).max() + 1e-9)
    if rng.random() < guitar_prob:
        out = out * float(rng.uniform(0.4, 0.8)) + guitar_wall(
            rng, n, bpm=bpm, level=float(rng.uniform(0.5, 1.0)))
    return out * level / (np.abs(out).max() + 1e-9)


# ---------------------------------------------------------------- features
def decay_ms(D, freqs, frame, lo, hi, max_ms=700):
    m = (freqs >= lo) & (freqs < hi)
    if not m.any():
        return 0.0
    n = min(int(max_ms * SR / HOP) + 1, D.shape[1] - frame)
    if n < 3:
        return 0.0
    seg = np.maximum(D[m, frame:frame + n].mean(axis=0), 0.0)
    peak = float(seg.max())
    if peak <= 1e-12:
        return 0.0
    below = np.where(seg < 0.12 * peak)[0]
    return float(below[0]) * HOP / SR if len(below) else float(n) * HOP / SR


def _sustain_flag(D, freqs, frame):
    """1.0 if high-freq (4k–15k) energy sustains ≥ 60 ms above 12 % of peak."""
    hi_decay = decay_ms(D, freqs, frame, 4000, 15000)
    return 1.0 if hi_decay >= 60.0 else 0.0


def band_ratios(D, freqs, frame):
    win = D[:, frame:frame + 3].mean(axis=1)
    r = []
    for lo, hi in BANDS:
        m = (freqs >= lo) & (freqs < hi)
        r.append(float(win[m].sum()))
    total = sum(r) + 1e-9
    return np.array([x / total for x in r], dtype=np.float32)


def feature_row(D, freqs, frame):
    f = max(0, min(int(frame), D.shape[1] - 1))
    r = band_ratios(D, freqs, f)
    dec = np.array([decay_ms(D, freqs, f, 20, 250),
                    decay_ms(D, freqs, f, 200, 1200),
                    decay_ms(D, freqs, f, 1500, 4000),
                    decay_ms(D, freqs, f, 4000, 15000)], dtype=np.float32)
    win = D[:, max(0, f - 1):f + 16].mean(axis=1)
    total = float(win.sum()) + 1e-9
    centroid = float(np.sum(np.asarray(np.fft.rfftfreq(N_FFT, 1 / SR)) * win) / total)
    flat = float(np.mean(win) / (np.mean(win ** 2) + 1e-9))
    bass = float(r[0] + r[1])
    sustain = _sustain_flag(D, freqs, f)
    return np.concatenate([r, dec, np.array([centroid, np.log1p(np.clip(flat, 0, 1e4)), sustain, bass], dtype=np.float32)])


# ---------------------------------------------------------------- train/load
def _onset_frames_of(s):
    import librosa
    env = librosa.onset.onset_strength(y=s, sr=SR, hop_length=HOP)
    ofr = librosa.onset.onset_detect(
        onset_envelope=env, delta=0.04, wait=2, backtrack=True,
        units="frames", hop_length=HOP, sr=SR)
    return env, ofr


FEATURE_MODE = "percussive"


def analysis_stft(y):
    """Spektrogramm für die Merkmale: nur der perkussive Anteil (HPSS).

    Gehaltene Töne (Gitarrenwand, Bass, Gesang) bleiben über viele Frames gleich
    und werden abgezogen; übrig bleibt, was kurz und breitbandig ist.

    Getestet und verworfen: den Bassbereich (< 150 Hz) davon auszunehmen, damit der
    Kick-Körper erhalten bleibt. Das half dem Kick an echten Liedern nicht, machte
    aber zwei Benchmarks schlechter und den Crash unbrauchbar. Der Kick wird statt-
    dessen über seinen Schlegel-Anschlag erkannt, der die Trennung übersteht."""
    import librosa
    D = librosa.stft(y, n_fft=N_FFT, hop_length=HOP)
    _, P = librosa.decompose.hpss(D, margin=(1.0, 2.0))
    return np.abs(P)


def _stft(D_or_y):
    return analysis_stft(D_or_y)


def _collect_isolated(rng, per_class=80, n_classes=7):
    freqs = np.fft.rfftfreq(N_FFT, 1 / SR)
    X, ys = [], []
    for label, gen in GENERATORS.items():
        for _ in range(per_class):
            s = gen(rng)
            s = s / (np.abs(s).max() + 1e-9)
            s = np.concatenate([np.zeros(int(0.09 * SR)), s,
                                np.zeros(int(0.30 * SR))]).astype(np.float32)
            env, ofr = _onset_frames_of(s)
            if len(ofr) == 0:
                continue
            D = _stft(s)
            X.append(feature_row(D, freqs, int(ofr[np.argmax(env[ofr])])))
            ys.append({label})
    return X, ys


def _collect_grooves(rng, n_patterns=70, bpm=110, bed_prob=0.0):
    """Trainingsdaten aus ganzen Grooves.

    bed_prob: Anteil der Grooves, die zusätzlich eine Begleitung (Bass, Akkorde,
    Gesang) bekommen. Onsets, die dort zu keinem Trommelschlag gehören, werden als
    Gegenbeispiele (leere Label-Menge) gelernt – sonst wird jeder Gitarrenanschlag
    im echten Lied als Tom oder Crash notiert."""
    import librosa
    freqs = np.fft.rfftfreq(N_FFT, 1 / SR)
    X, ys = [], []
    steps_per_bar = 8  # Achtel
    for _ in range(n_patterns):
        with_bed = rng.random() < bed_prob
        bpm_p = float(rng.uniform(70, 160)) if with_bed else float(bpm)
        beat = 60.0 / bpm_p
        bars = int(rng.integers(3, 6))
        total_steps = bars * steps_per_bar
        lead_s = 0.12
        dur = lead_s + total_steps * beat + 0.4
        y = np.zeros(int(dur * SR), dtype=np.float32)
        # in manchen Takten trommelt ein Fill über Toms (sonst kommen Toms kaum vor)
        fill_bars = {int(rng.integers(0, bars))} if rng.random() < 0.5 else set()
        # ground-truth: jede Stelle -> Menge der gleichzeitig klingenden Drums
        truth = []
        for place in range(total_steps):
            tib = place % steps_per_bar
            tom_fill_bar = (place // steps_per_bar) in fill_bars
            labs = []
            # Grundgerüst (wie ein echter Beat):
            if tib == 0:                     # Taktbeginn
                labs.append("kick")
                if rng.random() < 0.7:
                    labs.append("crash")
            if tib == steps_per_bar // 2:    # Backbeat
                labs.append("snare")
            if rng.random() < 0.75:          # Hi-Hats fast immer mit
                labs.append("hat_closed" if rng.random() < 0.8 else "hat_open")
            # Füllungen / Adlib – Toms sind sonst zu selten in den Daten und der
            # Klassifikator lernt sie gar nicht erst (F1 0.0 in allen Mischungen)
            if tib >= steps_per_bar - 4 and rng.random() < 0.6:
                labs.append("tom_low" if rng.random() < 0.5 else "tom_mid")
            if tom_fill_bar and rng.random() < 0.7:      # ganzer Takt als Tom-Fill
                labs.append(str(rng.choice(["tom_low", "tom_mid"])))
            if not labs:
                labs = ["hat_closed"] if rng.random() < 0.5 else []
            if not labs:
                continue
            t_on = lead_s + place * beat
            i0 = int(t_on * SR)
            for lab in labs:
                sig = GENERATORS[lab](rng)
                sig = sig / (np.abs(sig).max() + 1e-9)
                i1 = min(len(y), i0 + len(sig))
                y[i0:i1] += sig[:i1 - i0] * float(rng.uniform(*MIX_LEVELS[lab]))
            truth.append((t_on, set(labs)))
        y = y / (np.abs(y).max() + 1e-9)
        if with_bed:
            # Auch Fälle üben, in denen die Trommeln deutlich leiser sind als die Band
            y = y * float(rng.uniform(0.45, 1.0)) + music_bed(
                rng, len(y), bpm=bpm_p, level=float(rng.uniform(0.25, 1.1)))
            y = y / (np.abs(y).max() + 1e-9)
        env, ofr = _onset_frames_of(y)
        if len(ofr) == 0:
            continue
        D = _stft(y)
        tt = librosa.frames_to_time(ofr, sr=SR, hop_length=HOP)
        for f, t_f in zip(ofr, tt):
            best = min(truth, key=lambda z: abs(z[0] - t_f))
            if abs(best[0] - t_f) > 0.09:
                if with_bed:                      # Onset der Begleitung -> kein Schlagzeug
                    X.append(feature_row(D, freqs, int(f)))
                    ys.append(set())
                continue
            X.append(feature_row(D, freqs, int(f)))
            ys.append(best[1])
    return X, ys


def _collect_negatives(rng, n_beds=40):
    """Reine Begleitung ohne jedes Schlagzeug – alles daraus ist ein Gegenbeispiel."""
    freqs = np.fft.rfftfreq(N_FFT, 1 / SR)
    X, ys = [], []
    for _ in range(n_beds):
        bpm = float(rng.uniform(70, 160))
        y = music_bed(rng, int(SR * rng.uniform(2.5, 5.0)), bpm=bpm,
                      level=float(rng.uniform(0.5, 1.0)))
        env, ofr = _onset_frames_of(y)
        if len(ofr) == 0:
            continue
        D = _stft(y)
        for f in ofr:
            X.append(feature_row(D, freqs, int(f)))
            ys.append(set())
    return X, ys


CLASSES = list(GENERATORS.keys())  # feste Reihenfolge für die Label-Matrix


def _to_matrix(ys_sets):
    Y = np.zeros((len(ys_sets), len(CLASSES)), dtype=int)
    for i, s in enumerate(ys_sets):
        if not s:
            continue
        for lab in s:
            Y[i, CLASSES.index(lab)] = 1
    return Y


def _calibrate_thresholds(clf, X_val, Y_val):
    """Entscheidungsschwelle je Instrument auf Validierungsdaten wählen (bestes F1).

    Handgesetzte Schwellen passen nur zu genau einem Trainingslauf – sobald sich
    die Daten ändern, verschieben sich die Wahrscheinlichkeiten und das Modell
    wird zu vorsichtig oder zu großzügig."""
    proba = clf.predict_proba(X_val)
    thr = {}
    for j, cls in enumerate(CLASSES):
        truth = Y_val[:, j].astype(bool)
        best_f1, best_t = -1.0, 0.5
        if not truth.any():
            thr[cls] = best_t
            continue
        for t in np.arange(0.05, 0.96, 0.025):
            pred = proba[:, j] >= t
            tp = int((pred & truth).sum())
            fp = int((pred & ~truth).sum())
            fn = int((~pred & truth).sum())
            prec = tp / (tp + fp) if tp + fp else 0.0
            rec = tp / (tp + fn) if tp + fn else 0.0
            f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
            if f1 > best_f1:
                best_f1, best_t = f1, float(t)
        thr[cls] = round(best_t, 3)
    return thr


def _fit_and_save(X_rows, ys_sets, val=None):
    X = np.vstack(X_rows).astype(np.float32)
    Y = _to_matrix(ys_sets)
    from sklearn.multiclass import OneVsRestClassifier
    clf = OneVsRestClassifier(
        make_pipeline(StandardScaler(), LogisticRegression(max_iter=8000, C=3.0)))
    clf.fit(X, Y)
    pred = (clf.predict(X) > 0.5)
    acc = float((pred == Y).all(axis=1).mean())   # exakte Trefferquote der Label-Menge
    thresholds = dict(_CLASS_THRESHOLDS)
    if val is not None:
        thresholds = _calibrate_thresholds(clf, np.vstack(val[0]).astype(np.float32),
                                           _to_matrix(val[1]))
    bundle = {"clf": clf, "classes": CLASSES, "train_acc": acc,
              "n_samples": len(ys_sets), "version": MODEL_VERSION,
              "n_negative": int(sum(1 for s in ys_sets if not s)),
              "thresholds": thresholds, "features": FEATURE_MODE}
    joblib.dump(bundle, _LOCAL_MODEL)
    return bundle


def _collect_all(rng, scale=1.0):
    """Kompletter Datensatz: isolierte Schläge, trockene Grooves, Grooves im Mix,
    reine Begleitung (Gegenbeispiele)."""
    X, ys = _collect_isolated(rng, per_class=int(80 * scale))
    for Xp, ysp in (_collect_grooves(rng, n_patterns=int(70 * scale)),
                    _collect_grooves(rng, n_patterns=int(90 * scale), bed_prob=1.0),
                    _collect_negatives(rng, n_beds=int(40 * scale))):
        X += Xp
        ys += ysp
    return X, ys


def _train(seed=7):
    X_rows, ys_sets = _collect_all(np.random.default_rng(seed))
    if len(ys_sets) < 30:
        return None
    # eigener Datensatz für die Schwellen – sonst werden sie auf den Trainingsdaten
    # überangepasst und im echten Lied wieder zu großzügig
    val = _collect_all(np.random.default_rng(seed + 1000), scale=0.4)
    return _fit_and_save(X_rows, ys_sets, val=val)


def get_model(verbose=False) -> dict | None:
    if not _HAVE_SKLEARN:
        return None
    path = os.environ.get("DRUM_MODEL_PATH", "").strip()
    if path:
        p = Path(path).expanduser()
        if p.exists():
            return joblib.load(p)
    if _LOCAL_MODEL.exists():
        try:
            bundle = joblib.load(_LOCAL_MODEL)
            if bundle.get("version") == MODEL_VERSION:
                return bundle
            if verbose:
                print("  Modell ist veraltet – wird neu trainiert …")
        except Exception:
            pass
    if verbose:
        print("  Trainiere ML-Klassifikator (≈ 1–2 min) …")
    return _train()


def _rows(frames, D, freqs):
    return np.stack([feature_row(D, freqs, f) for f in frames])


_CLASS_THRESHOLDS = {
    "kick": 0.7, "snare": 0.7, "crash": 0.7,
    "hat_closed": 0.6, "hat_open": 0.6,
    "tom_low": 0.6, "tom_mid": 0.6,
}


MAX_LABELS = 3  # ein Mensch hat zwei Hände und zwei Füße – vier Trommeln gleichzeitig sind selten
# Wie viel schwächer als das wahrscheinlichste Instrument ein zweites sein darf.
# Zu streng, und die leise Hi-Hat unter Kick oder Snare fällt weg.
REL_GATE = float(os.environ.get("DRUM_REL_GATE", "0.5"))


def label_frames(frames, D, freqs, bundle) -> list[list[str]]:
    """Multi-Label: gibt je Onset eine Liste von Trommeln zurück (Chorde erlaubt).

    Eine leere Liste bedeutet „kein Schlagzeug" (z. B. Gitarren- oder Basston) –
    dieser Onset wird dann nicht notiert. Das setzt ein Modell ab Version 2
    voraus, das Gegenbeispiele kennt; ältere Modelle raten wie bisher."""
    X = _rows(frames, D, freqs)
    proba = bundle["clf"].predict_proba(X)
    classes = bundle["classes"]
    knows_negatives = bundle.get("version", 1) >= 2
    tmap = bundle.get("thresholds") or _CLASS_THRESHOLDS
    thresholds = np.array([tmap.get(c, 0.6) for c in classes])
    out = []
    for row in proba:
        row_max = float(row.max())
        cand = [j for j in range(len(classes))
                if row[j] >= thresholds[j] and row[j] >= REL_GATE * row_max]
        cand.sort(key=lambda j: -row[j])
        labs = [classes[j] for j in cand[:MAX_LABELS]]
        if not labs and not knows_negatives:
            labs = [classes[int(np.argmax(row))]]
        out.append(labs)
    return out


def eval_model(bundle) -> float:
    """Verifikation: je 1 isoliertes Sample pro Klasse, die Klasse muss erkannt
    sein (bei Chorden zählt ein Treffer auch)."""
    import librosa
    rng = np.random.default_rng(0)
    freqs = np.fft.rfftfreq(N_FFT, 1 / SR)
    hits = 0
    for label, gen in GENERATORS.items():
        s = gen(rng)
        s = s / (np.abs(s).max() + 1e-9)
        s = np.concatenate([np.zeros(int(0.09 * SR)), s, np.zeros(int(0.30 * SR))]).astype(np.float32)
        D = analysis_stft(s)
        env = librosa.onset.onset_strength(y=s, sr=SR, hop_length=HOP)
        ofr = librosa.onset.onset_detect(
            onset_envelope=env, delta=0.05, wait=2, backtrack=True,
            units="frames", hop_length=HOP, sr=SR)
        if len(ofr) == 0:
            continue
        i = int(np.argmax(env[ofr]))
        f = int(ofr[i])
        labs = label_frames([f], D, freqs, bundle)[0]
        hits += label in labs
    return hits / len(GENERATORS)
