"""Does anything overwhelm the mix? Judged against music you love, not a rule book.

The idea comes from iZotope's Tonal Balance Control: treat every second of a reference as one reading,
ignore overall volume, and learn the range that good mixes live in. Entị does the same for the instruments.
"""

import json
import re
from pathlib import Path

import numpy as np

from .audio import SR, EarError, db
from .layers import STEMS, need_stems
from .library import home, write_atomic

BANDS = {"lows": (20, 250), "low mids": (250, 2000), "high mids": (2000, 8000), "highs": (8000, 18000)}
BUILT_IN = Path(__file__).parent / "profiles"


def readings(song):
    """One row per second of what each band and instrument holds, compared with the whole mix at that second."""
    need_stems(song)
    return song.cached("balance", lambda: _readings(song))


def _readings(song):
    mix = song.audio()
    stems = {n: song.audio(layer=n) for n in STEMS}
    n = SR
    f = np.fft.rfftfreq(n, 1 / SR)
    window = np.hanning(n)[:, None]
    loud = [db(np.sqrt((mix[i:i + n] ** 2).mean())) for i in range(0, len(mix) - n + 1, n)]
    gate = max(loud) - 20 if loud else 0
    voice = (f >= 300) & (f < 3400)
    rows = []
    for k, level in enumerate(loud):
        if level < gate:
            continue
        a = k * n
        power = (np.abs(np.fft.rfft(mix[a:a + n] * window, axis=0)) ** 2).sum(axis=1)
        total = power[(f >= 20) & (f < 18000)].sum() + 1e-9
        row = {b: _ratio(power[(f >= lo) & (f < hi)].sum(), total) for b, (lo, hi) in BANDS.items()}
        parts = {s: (np.abs(np.fft.rfft(stems[s][a:a + n] * window, axis=0)) ** 2).sum(axis=1) for s in STEMS}
        whole = sum(p.sum() for p in parts.values()) + 1e-9
        for s in ("drums", "bass", "other"):
            row[s] = _ratio(parts[s].sum(), whole)
        # Instruments sitting where a voice needs to be.
        row["voice space"] = _ratio(parts["other"][voice].sum(), total)
        row["second"] = k
        rows.append(row)
    return rows


def _ratio(a, b):
    return round(float(10 * np.log10(max(a / b, 1e-4))), 2)


def _active(rows, k):
    """Readings where this part is really playing, so a breakdown does not drag the target down."""
    v = np.array([r[k] for r in rows])
    return v[v > -20] if k in STEMS and (v > -20).any() else v


def learn(name, songs):
    """Turn songs you love into a target. Every song counts the same, however long it is."""
    if not re.fullmatch(r"[a-z0-9-]{1,40}", name):
        raise EarError("Name a target with small letters, numbers and dashes.")
    if not songs:
        raise EarError("Give at least one song.")
    each = [readings(s) for s in songs]
    keys = [k for k in each[0][0] if k != "second"]
    ranges = {}
    for k in keys:
        q = np.mean([np.percentile(_active(rows, k), [10, 50, 90]) for rows in each], axis=0)
        ranges[k] = [round(float(v), 2) for v in q]
    folder = home() / "targets"
    folder.mkdir(exist_ok=True)
    data = {"name": name, "songs": len(songs), "seconds": sum(map(len, each)), "ranges": ranges}
    write_atomic(folder / f"{name}.json", json.dumps(data, indent=1).encode())
    return data


def targets():
    found = {p.stem: p for d in (BUILT_IN, home() / "targets") if d.exists() for p in d.glob("*.json")}
    return {n: json.loads(p.read_text()) for n, p in sorted(found.items())}


def judge(song, target, start=0, end=None):
    start, end = song.span(start, end)
    rows = [r for r in readings(song) if start <= r["second"] < end]
    if not rows:
        raise EarError("That stretch is too quiet or too short to judge.")
    out = []
    for k, (lo, mid, hi) in target["ranges"].items():
        v = _active(rows, k)
        now = float(np.median(v))
        # Give at least 1.5 dB of room either side, about the smallest change most people notice in a mix.
        low, high = min(lo, mid - 1.5), max(hi, mid + 1.5)
        out.append({"part": k, "now": now, "target": mid, "low": low, "high": high,
                    "verdict": "too much" if now > high else ("extra room" if k == "voice space" else "too little") if now < low else "fits",
                    "outside": float(((v > high) | (v < low)).mean())})
    return out


def takeovers(song, start=0, end=None):
    """Stretches of three seconds or more where one part holds most of the sound on its own."""
    start, end = song.span(start, end)
    rows = [r for r in readings(song) if start <= r["second"] < end]
    found = []
    for part in ("drums", "bass", "other"):
        run = []
        for r in rows + [None]:
            if r and r[part] > -1.2 and (not run or r["second"] == run[-1] + 1):  # above three quarters of the energy
                run.append(r["second"])
                continue
            if len(run) >= 3:
                found.append({"part": part, "start": run[0], "end": run[-1] + 1})
            run = [r["second"]] if r and r[part] > -1.2 else []
    return sorted(found, key=lambda q: q["start"])
