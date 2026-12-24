"""Sections, energy shape, and how each change is handled."""

import librosa
import numpy as np

from . import rhythm
from .audio import SR, db, mono

LSR = 22050


def analyse(song):
    return song.cached("form", lambda: _analyse(song))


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
    y = librosa.resample(mono(song.audio()), orig_sr=SR, target_sr=LSR)
    mel = librosa.feature.melspectrogram(y=y, sr=LSR, hop_length=512, n_mels=40)
    chroma = librosa.feature.chroma_stft(y=y, sr=LSR, hop_length=512, n_fft=4096)
    rows, level = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        i = int(a * LSR / 512)
        j = max(i + 1, int(b * LSR / 512))
        m, c = mel[:, i:j].mean(axis=1), chroma[:, i:j].mean(axis=1)
        rows.append(np.concatenate([10 * np.log10(m + 1e-7) / 12, c * 2]))
        level.append(db(np.sqrt((y[int(a * LSR):int(b * LSR)] ** 2).mean())))
    return np.array(rows), level


def _analyse(song):
    edges = grid(song)
    feats, level = bar_features(song, edges)
    n = len(feats)
    dist = np.sqrt(((feats[:, None] - feats[None]) ** 2).sum(-1))
    scale = np.median(dist[dist > 0]) if (dist > 0).any() else 1
    sim = np.exp(-dist / (scale + 1e-9))

    # A boundary is where bars match their own side but not the other side.
    nov = np.zeros(n)
    for i in range(1, n):
        w = min(4, i, n - i)
        nov[i] = (sim[i - w:i, i - w:i].mean() + sim[i:i + w, i:i + w].mean()) / 2 - sim[i - w:i, i:i + w].mean()
    cut = max(0.08, nov.mean() + 0.5 * nov.std())
    cuts = [0]
    for i in range(1, n):
        if nov[i] >= cut and nov[i] == nov[max(1, i - 1):i + 2].max() and i - cuts[-1] >= 2 and n - i >= 2:
            cuts.append(i)
    cuts.append(n)

    sections, seen = [], []
    peak = max(level)
    for a, b in zip(cuts[:-1], cuts[1:]):
        centre = feats[a:b].mean(axis=0)
        d = [np.linalg.norm(centre - c) for c in seen]
        if d and min(d) < 0.6 * scale:
            label = int(np.argmin(d))
        else:
            seen.append(centre)
            label = len(seen) - 1
        if sections and sections[-1]["label"] == chr(65 + label % 26):
            a = cuts[cuts.index(a) - 1]
            while a and edges[a] > sections[-1]["start"]:
                a = cuts[cuts.index(a) - 1]
            sections.pop()
        lv = 10 * np.log10(np.mean([10 ** (x / 10) for x in level[a:b]]))
        sections.append({"label": chr(65 + label % 26), "start": edges[a], "end": edges[b], "bars": b - a,
                         "level_db": round(float(lv), 1), "below_loudest_db": round(float(peak - lv), 1)})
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
