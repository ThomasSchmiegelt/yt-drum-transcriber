# -*- coding: utf-8 -*-
"""Ehrlicher Benchmark: erzeugt eine bekannte Groove mit Ground-Truth,
läuft ML und Heuristik darüber und misst Präzision/Recall/F1 pro
Instrument via zeitlicher Treffer-Zuordnung (nicht nur Zählen)."""
from collections import Counter

import numpy as np

import drum_ml
import pipeline as main

SR = 22050
WIN = 0.05  # max. Zeitfenster [s], um Prädiktion und Ground-Truth zu paaren
ORDER = ["kick", "snare", "hat_closed", "hat_open", "tom_low", "tom_mid", "crash"]


def make_gt_groove(seed=11, bars=4, bpm=120.0):
    rng = np.random.default_rng(seed)
    step = 60.0 / bpm / 4
    steps = bars * 16
    dur = step * steps + 0.6
    y = np.zeros(int(dur * SR), np.float32)
    gt = []

    def add(lab, t, amp):
        s = drum_ml.GENERATORS[lab](rng)
        s = s / (np.abs(s).max() + 1e-9)
        i0 = int(t * SR)
        i1 = min(len(y), i0 + len(s))
        y[i0:i1] += s[: i1 - i0] * amp
        gt.append((float(t), lab))

    for i in range(steps):
        t = step * i
        st = i % 16
        bar = i // 16
        bar_start = (i % 16) == 0
        if st in (0, 8):
            add("kick", t, 1.0)
        if st in (4, 12):
            add("snare", t, 0.95)
        if st % 2 == 0:
            add("hat_closed", t, 0.55)
        if st == 14:
            add("hat_open", t, 0.5)
        if st in (13, 15) and bar in (1, 3):
            add("tom_low", t, 0.7)
        if st in (14, 15) and bar in (1, 3):
            add("tom_mid", t, 0.6)
        if bar_start:
            add("crash", t, 0.7)
    y = y / (np.abs(y).max() + 1e-9)
    return y, gt


def music_bed(n, seed=5, bpm=120.0, level=0.9):
    """Begleitung ohne Schlagzeug: Bass, Akkorde, Gesangslinie.

    Genau das fehlt den synthetischen Trainingsdaten – im echten Lied liegt über
    jedem Trommelschlag ein Bass-Ton, der die tiefen Bänder dominiert und den Kick
    unkenntlich macht."""
    rng = np.random.default_rng(seed)
    t_all = np.arange(n, dtype=np.float32) / SR
    out = np.zeros(n, np.float32)
    beat = 60.0 / bpm

    def tone(f0, t0, dur, amp, partials, attack=0.01):
        i0, i1 = int(t0 * SR), min(n, int((t0 + dur) * SR))
        if i1 <= i0:
            return
        t = t_all[: i1 - i0]
        env = np.minimum(t / attack, 1.0) * np.exp(-t / (dur * 0.7))
        sig = np.zeros_like(t)
        for k, a in enumerate(partials, start=1):
            sig += a * np.sin(2 * np.pi * f0 * k * t + rng.uniform(0, 6.28))
        out[i0:i1] += sig * env * amp

    # Bassfigur auf jeder Zählzeit (E1–A2), mit Obertönen wie eine E-Bass-Saite
    for i in range(int(n / SR / beat) + 1):
        f = float(rng.choice([41.2, 49.0, 55.0, 61.7, 65.4, 82.4]))
        tone(f, i * beat, beat * 0.9, 0.55, [1.0, 0.6, 0.35, 0.2, 0.12])
    # Akkorde (halbe Noten) im Gitarren-/Keyboardbereich
    for i in range(int(n / SR / (beat * 2)) + 1):
        root = float(rng.choice([164.8, 196.0, 220.0, 246.9]))
        for mult in (1.0, 1.26, 1.5):
            tone(root * mult, i * beat * 2, beat * 1.8, 0.16, [1.0, 0.5, 0.3, 0.15], attack=0.03)
    # Gesangsartige Linie mit Vibrato (500–900 Hz Grundton)
    for i in range(int(n / SR / beat) + 1):
        if rng.random() < 0.6:
            f = float(rng.uniform(260, 520))
            i0, i1 = int(i * beat * SR), min(n, int((i + 0.8) * beat * SR))
            if i1 <= i0:
                continue
            t = t_all[: i1 - i0]
            vib = 1 + 0.012 * np.sin(2 * np.pi * 5.5 * t)
            env = np.minimum(t / 0.05, 1.0) * np.exp(-t / 0.5)
            out[i0:i1] += 0.22 * env * (np.sin(2 * np.pi * f * vib * t)
                                        + 0.4 * np.sin(2 * np.pi * 2 * f * vib * t)
                                        + 0.2 * np.sin(2 * np.pi * 3 * f * vib * t))
    out += rng.normal(0, 0.004, n).astype(np.float32)  # Raumrauschen
    return out * level / (np.abs(out).max() + 1e-9)


def guitar_wall(n, seed=9, bpm=120.0, level=1.0):
    """Verzerrte Gitarrenwand: Powerchords auf Achteln, hart geclippt.

    Genau dieser Klang wird bisher mit Trommeln verwechselt – er hat einen harten
    Anschlag und breitbandiges Rauschen wie eine Snare oder ein Tom."""
    rng = np.random.default_rng(seed)
    out = np.zeros(n, np.float32)
    t_all = np.arange(n, dtype=np.float32) / SR
    step = 60.0 / bpm / 2      # Achtel
    roots = [82.4, 98.0, 110.0, 123.5, 65.4, 73.4]
    for i in range(int(n / SR / step) + 1):
        if rng.random() < 0.85:
            f0 = float(rng.choice(roots))
            dur = step * float(rng.uniform(0.5, 1.0))   # Palm Mute bis ausklingend
            i0, i1 = int(i * step * SR), min(n, int((i * step + dur) * SR))
            if i1 <= i0:
                continue
            t = t_all[: i1 - i0]
            sig = np.zeros_like(t)
            for f in (f0, f0 * 1.5, f0 * 2.0):         # Grundton, Quinte, Oktave
                for k, a in enumerate((1.0, 0.7, 0.5, 0.35, 0.25), start=1):
                    sig += a * np.sin(2 * np.pi * f * k * t + rng.uniform(0, 6.28))
            env = np.minimum(t / 0.004, 1.0) * np.exp(-t / max(dur * 0.6, 1e-3))
            dist = np.tanh(4.5 * sig / (np.abs(sig).max() + 1e-9))   # Verzerrung
            out[i0:i1] += dist * env * float(rng.uniform(0.7, 1.0))
    # Lautsprecherbox: alles unter 90 Hz und über 6 kHz weg
    S = np.fft.rfft(out)
    f = np.fft.rfftfreq(n, 1 / SR)
    S[(f < 90) | (f > 6000)] = 0
    out = np.real(np.fft.irfft(S, n=n)).astype(np.float32)
    return out * level / (np.abs(out).max() + 1e-9)


def make_gt_groove_metal(seed=11, bars=4, bpm=120.0):
    """Groove unter einer verzerrten Gitarrenwand plus Bass (Metal-Fall)."""
    y, gt = make_gt_groove(seed=seed, bars=bars, bpm=bpm)
    y = y + 0.85 * guitar_wall(len(y), seed=seed + 3, bpm=bpm) \
          + 0.5 * music_bed(len(y), seed=seed + 1, bpm=bpm, level=0.8)
    return (y / (np.abs(y).max() + 1e-9)).astype(np.float32), gt


def make_gt_groove_mixed(seed=11, bars=4, bpm=120.0, bed_level=0.9):
    """Dieselbe Groove wie make_gt_groove, aber in einem Musik-Mix."""
    y, gt = make_gt_groove(seed=seed, bars=bars, bpm=bpm)
    y = y + music_bed(len(y), seed=seed + 1, bpm=bpm, level=bed_level)
    return (y / (np.abs(y).max() + 1e-9)).astype(np.float32), gt


def _args(ml):
    return type("A", (), {"delta": 0.05, "bpm": 120.0, "ml": ml})()


def predict(y, gt, method):
    args = _args(method == "ml")
    res = main.analyze(y, args)
    if res is None:
        return []
    return [(e["time"], e["label"]) for e in res["events"]]


def _cluster_labels(events, win):
    """Events (t, label) -> {cluster_midpoint: frozenset(labels)}.
    Cluster = Onsets, die <= win apart liegen (Chord, mehrere Labels)."""
    times = sorted(set(round(t, 4) for t, _ in events))
    groups = []
    for t in times:
        if groups and t - groups[-1][-1] <= win:
            groups[-1].append(t)
        else:
            groups.append([t])
    out = {}
    for g in groups:
        mid = sum(g) / len(g)
        labs = set()
        for t, lab in events:
            if any(abs(t - q) <= win for q in g):
                labs.add(lab)
        out[mid] = frozenset(labs)
    return out


def match(gt, pred, win=WIN):
    """Greedy 1:1-Zuordnung: jedes GT-Cluster zum nächsten freien Pred-Cluster
    (innerhalb win) paaren, Labels-Mengen vergleichen -> TP/FP/FN.
    Multi-Label-fähig; keine Doppelzählung."""
    gt_c = _cluster_labels(gt, win)
    pred_c = _cluster_labels(pred, win)
    gt_sorted = sorted(gt_c)
    pred_sorted = sorted(pred_c)
    pred_free = set(pred_sorted)

    tp_by, fp_by, fn_by = Counter(), Counter(), Counter()
    matched_gt = set()
    for gc in gt_sorted:
        cands = [pc for pc in pred_free if abs(pc - gc) <= win]
        if not cands:
            for lab in gt_c[gc]:
                fn_by[lab] += 1
            continue
        pc = min(cands, key=lambda p: abs(p - gc))
        pred_free.discard(pc)
        matched_gt.add(gc)
        gset, pset = gt_c[gc], pred_c[pc]
        for lab in pset & gset:
            tp_by[lab] += 1
        for lab in pset - gset:
            fp_by[lab] += 1
        for lab in gset - pset:
            fn_by[lab] += 1
    for pc in pred_free:
        for lab in pred_c[pc]:
            fp_by[lab] += 1

    prec_c, rec_c, f1_c = {}, {}, {}
    for c in ORDER:
        p = tp_by.get(c, 0)
        r = fn_by.get(c, 0)
        f_ = fp_by.get(c, 0)
        prec_c[c] = p / (p + f_) if (p + f_) else 0.0
        rec_c[c] = p / (p + r) if (p + r) else 1.0
        f1c = 2 * prec_c[c] * rec_c[c] / (prec_c[c] + rec_c[c]) if (prec_c[c] + rec_c[c]) else 0.0
        f1_c[c] = f1c
    P = sum(tp_by.values()) / max(sum(tp_by.values()) + sum(fp_by.values()), 1)
    R = sum(tp_by.values()) / max(sum(tp_by.values()) + sum(fn_by.values()), 1)
    F1 = 2 * P * R / max(P + R, 1e-9)
    return {
        "gt": len(gt), "pred": len(pred),
        "precision": P, "recall": R, "f1": F1,
        "tp_by": dict(tp_by), "fp_by": dict(fp_by), "fn_by": dict(fn_by),
        "prec_c": prec_c, "rec_c": rec_c, "f1_c": f1_c,
    }


def report(tag, m):
    print(f"\n=== {tag} ===")
    print(f"  GT={m['gt']}  Pred={m['pred']}")
    print(f"  Präzision={m['precision']:.3f}  Recall={m['recall']:.3f}  F1={m['f1']:.3f}")
    print("  je Instrument  P/R/F1   TP  FP  FN")
    for c in ORDER:
        p, r, f = m["prec_c"].get(c, 0), m["rec_c"].get(c, 0), m["f1_c"].get(c, 0)
        print(f"    {c:11} {p:.2f}/{r:.2f}/{f:.2f}  "
              f"{m['tp_by'].get(c,0):>3} {m['fp_by'].get(c,0):>3} {m['fn_by'].get(c,0):>3}")


if __name__ == "__main__":
    print("Benchmark 1: Groove pur (4 Takte, 120 BPM, 16tel)")
    y, gt = make_gt_groove()
    print(f"  Ground-Truth: {len(gt)} Schläge")
    m_ml = match(gt, predict(y, gt, "ml"))
    report("ML (Multi-Label)", m_ml)
    m_h = match(gt, predict(y, gt, "heur"))
    report("Heuristik (Single-Label)", m_h)
    print("\nF1-Vergleich: ML {:.3f}  vs  Heuristik {:.3f}".format(m_ml["f1"], m_h["f1"]))

    print("\n\nBenchmark 2: dieselbe Groove im Mix (Bass, Akkorde, Gesang)")
    y2, gt2 = make_gt_groove_mixed()
    m_ml2 = match(gt2, predict(y2, gt2, "ml"))
    report("ML (Multi-Label) im Mix", m_ml2)
    m_h2 = match(gt2, predict(y2, gt2, "heur"))
    report("Heuristik (Single-Label) im Mix", m_h2)
    print("\nF1 im Mix: ML {:.3f}  vs  Heuristik {:.3f}".format(m_ml2["f1"], m_h2["f1"]))

    print("\n\nBenchmark 3: dieselbe Groove unter verzerrter Gitarrenwand (Metal)")
    y3, gt3 = make_gt_groove_metal()
    m_ml3 = match(gt3, predict(y3, gt3, "ml"))
    report("ML (Multi-Label) im Metal-Mix", m_ml3)
    print("\nF1 im Metal-Mix: ML {:.3f}".format(m_ml3["f1"]))
