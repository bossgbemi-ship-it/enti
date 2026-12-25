"""Sections, energy shape, and how each change is handled."""

import librosa
import numpy as np

from . import rhythm
from .layers import STEMS
from .audio import SR, db, mono

LSR = 22050
# Roughly one octave each, so losing just the sub or just the hats counts as a real change.
EDGES = (20, 65, 130, 260, 520, 1200, 2800, 6000, 11000)


def analyse(song):
    from .layers import split_done
    split = split_done(song)
    return song.cached("form-split" if split else "form", lambda: _analyse(song, split))


def grid(song):
    """Bar edges covering the whole song."""
    bars = np.array(rhythm.analyse(song)["bars"])
    if len(bars) < 4:
        bars = np.arange(0, song.duration, 2.0)
    step = float(np.median(np.diff(bars)))
    while bars[0] > step * 0.6:
        bars = np.concatenate([[bars[0] - step], bars])
    bars[0] = 0.0
    while song.duration - bars[-1] > step * 1.5:
        bars = np.append(bars, bars[-1] + step)
    if song.duration - bars[-1] < step * 0.4 and len(bars) > 1:
        bars = bars[:-1]
    return np.append(bars, song.duration)


def bar_features(song, edges):
    """Level of 8 bands in each bar, in dB below that band's normal full level."""
    y = librosa.resample(mono(song.audio()), orig_sr=SR, target_sr=LSR)
    power = np.abs(librosa.stft(y, n_fft=4096, hop_length=512)) ** 2
    f = librosa.fft_frequencies(sr=LSR, n_fft=4096)
    bands = np.array([power[(f >= lo) & (f < hi)].sum(axis=0) for lo, hi in zip(EDGES[:-1], EDGES[1:])])
    rows, level = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        i = int(a * LSR / 512)
        j = max(i + 1, int(b * LSR / 512))
        rows.append(10 * np.log10(bands[:, i:j].mean(axis=1) + 1e-9))
        level.append(db(np.sqrt((y[int(a * LSR):int(b * LSR)] ** 2).mean())))
    rows = np.array(rows)
    return np.clip(rows - np.percentile(rows, 90, axis=0), -20, 6), level


def _apart(a, b):
    return float(np.sqrt(((a - b) ** 2).mean()))


def _stem_levels(song, edges):
    """How present each instrument is in every bar, in dB below its own full level."""
    rows = []
    for name in STEMS:
        y = song.audio(layer=name)
        full = [db(np.sqrt((y[int(a * SR):int(b * SR)] ** 2).mean())) for a, b in zip(edges[:-1], edges[1:])]
        rows.append(full)
    rows = np.array(rows).T
    loud = np.percentile(rows, 90, axis=0)
    real = loud > loud.max() - 30  # a stem that is nearly silent all song is leakage, not a player
    return np.where(real, np.clip(rows - loud, -20, 6), 0), rows, real


def _analyse(song, split):
    edges = grid(song)
    feats, level = bar_features(song, edges)
    if split:
        # An instrument dropping out is the clearest sign of a new section, so it counts double.
        seen, players, real = _stem_levels(song, edges)
        feats = np.concatenate([feats, seen[:, real], seen[:, real]], axis=1)
    n = len(feats)

    # A boundary is where the bars after sound different, on average, from the bars before.
    # Averaging over four bars lets a chord loop cancel itself out.
    nov = np.zeros(n)
    for i in range(1, n):
        w = min(4, i, n - i)
        nov[i] = _apart(feats[i - w:i].mean(axis=0), feats[i:i + w].mean(axis=0)) * min(1, (w + 1) / 4)
    cuts = [0]
    for i in range(1, n):
        if nov[i] >= 2.2 and nov[i] == nov[max(1, i - 2):i + 3].max() and i - cuts[-1] >= 2 and n - i >= 2:
            cuts.append(i)
    cuts.append(n)

    sections, seen = [], []
    peak = max(level)
    for a, b in zip(cuts[:-1], cuts[1:]):
        centre = feats[a:b].mean(axis=0)
        d = [_apart(centre, c) for c in seen]
        if sections:
            d[ord(sections[-1]["label"]) - 65] = 99  # a new section never keeps its neighbour's letter
        if d and min(d) < 2:
            label = int(np.argmin(d))
        else:
            seen.append(centre)
            label = min(len(seen) - 1, 25)
        lv = 10 * np.log10(np.mean([10 ** (x / 10) for x in level[a:b]]))
        sections.append({"label": chr(65 + label), "start": edges[a], "end": edges[b], "bars": b - a,
                         "level_db": round(float(lv), 1), "below_loudest_db": round(float(peak - lv), 1)})
    if split:
        full = np.percentile(players, 90, axis=0)
        for x, a, b in zip(sections, cuts[:-1], cuts[1:]):
            now = 10 * np.log10(np.mean(10 ** (players[a:b] / 10), axis=0))
            x["players"] = {n: "out" if d < -15 else "low" if d < -6 else "in"
                            for n, d, r in zip(STEMS, now - full, real) if r}
    changes = [_change(song, s["start"]) for s in sections[1:]]
    return {"edges": edges, "level_db": level, "sections": sections, "changes": changes}


def _change(song, t):
    """What happens in the moments around a section change."""
    a, b = max(0, t - 2), min(song.duration, t + 2)
    y = song.audio(a, b)
    hop = int(SR * 0.02)
    e = np.array([db(np.sqrt((y[i:i + hop] ** 2).mean())) for i in range(0, len(y) - hop, hop)])
    mid = int((t - a) / 0.02)
    lead, land = e[:max(1, mid - 5)], e[mid + 5:]
    before, after = float(np.percentile(lead, 60)), float(np.percentile(land, 60)) if len(land) else -90.0
    floor = min(before, after) - 25
    near = e[max(0, mid - 50):mid + 50] < max(floor, -80)
    gap = run = 0
    for q in near:
        run = run + 1 if q else 0
        gap = max(gap, run)
    gap *= 0.02
    lift = after - before
    ramp = float(np.mean(e[max(0, mid - 25):mid]) - np.mean(e[:max(1, mid - 50)])) if mid > 60 else 0.0
    if gap >= 0.12:
        kind = f"dead gap of {gap:.2f}s, then the new part"
    elif abs(lift) < 2.5:
        kind = "smooth handover at the same level"
    elif lift > 0:
        kind = "builds into a lift" if ramp > 1.5 else "sudden lift"
    else:
        kind = "eases down" if ramp < -1.5 else "sudden drop in level"
    return {"at": t, "kind": kind, "gap_s": round(gap, 2), "level_change_db": round(lift, 1),
            "abrupt": bool(gap >= 0.12 or (abs(lift) > 6 and kind.startswith("sudden")))}
