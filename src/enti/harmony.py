"""Key, chords and notes."""

import librosa
import numpy as np

from . import models
from .audio import SR, EarError, mono

NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
SHARPS = {"A#": "Bb", "D#": "Eb", "G#": "Ab"}
KINDS = {"maj": "", "min": "m", "min7": "m7", "maj7": "maj7", "7": "7", "maj6": "6", "min6": "m6", "dim": "dim",
         "dim7": "dim7", "hdim7": "m7b5", "aug": "aug", "sus2": "sus2", "sus4": "sus4", "minmaj7": "m(maj7)"}
# Key profiles learned from dance music by Faraldo and colleagues. They suit Afrobeats better than classical ones.
PROFILES = {"major": [1, 0, .42, 0, .53, .37, 0, .77, 0, .38, .21, .30],
            "minor": [1, 0, .36, .39, 0, .38, 0, .74, .27, 0, .42, .23]}
LSR = 22050
HOP = 4096


def _name(tag):
    if tag in ("N", "X"):
        return "none" if tag == "N" else "?"
    root, kind = tag.split(":")
    return SHARPS.get(root, root) + KINDS[kind]


def _chord_model(y):
    """Chances for 170 chords and 12 notes over time, from the CREMA model (McFee and Bello)."""
    view = [librosa.amplitude_to_db(np.abs(librosa.cqt(
        y=y, sr=SR, hop_length=HOP, fmin=librosa.note_to_hz("C1") * h, n_bins=216, bins_per_octave=36)), ref=np.max)
        for h in (1, 2)]
    x = np.stack(view, -1).transpose(1, 0, 2)[None].astype(np.float32)
    tag, notes, _, _ = models.session("chords").run(None, {"cqt/mag": x})
    return tag[0], notes[0]


def _pitch_print(y):
    """How much of each of 36 pitch steps is present, from the sharpest peaks only."""
    size = 4096
    spec = np.abs(librosa.stft(y, n_fft=size, hop_length=size))
    top = (spec[1:-1] > spec[:-2]) & (spec[1:-1] >= spec[2:])
    acc = np.zeros(36)
    for t in range(spec.shape[1]):
        i = np.flatnonzero(top[:, t]) + 1
        i = i[(i * SR / size >= 25) & (i * SR / size <= 3500)]
        if not len(i):
            continue
        a, b, c = spec[i - 1, t], spec[i, t], spec[i + 1, t]
        order = np.argsort(b)[::-1][:60]
        freq = ((i + 0.5 * (a - c) / (a - 2 * b + c + 1e-12)) * SR / size)[order]
        mag = b[order] / b.max()
        now = np.zeros(36)
        for h in range(1, 5):  # a peak may be an overtone of a lower note
            step = (36 * np.log2(np.maximum(freq, 1) / h / 261.6256)) % 36
            for off in (-1, 0, 1):
                q = np.floor(step + 0.5) + off
                far = np.abs((q - step + 18) % 36 - 18)
                np.add.at(now, (q % 36).astype(int), 0.6 ** (h - 1) * mag ** 2 * np.cos(np.pi / 2 * np.minimum(far, 1)) ** 2)
        if now.max() > 0:
            acc += now / now.max()
    return acc


def _key_scores(acc):
    """Match against all 24 keys. acc may have 12 or 36 steps to the octave."""
    n = len(acc)
    fine = n // 12
    out = {}
    for mode, prof in PROFILES.items():
        base = np.interp(np.arange(n) / fine, np.arange(13), prof + prof[:1])
        for r in range(12):
            out[f"{NAMES[r]} {mode}"] = max(
                float(np.corrcoef(np.roll(base, fine * r + off), acc)[0, 1]) for off in ((-1, 0, 1) if fine > 1 else (0,)))
    return out


def analyse(song):
    from .layers import split_done
    split = split_done(song)
    return song.cached("harmony-split" if split else "harmony", lambda: _analyse(song, split))


def _analyse(song, split):
    from . import rhythm
    full = mono(song.audio())
    if np.abs(full).max() < 1e-4:
        return {"key": None, "chords": []}
    # With drums and voice gone, only the instruments that carry harmony are left.
    y = mono(song.audio(layer="other")) + mono(song.audio(layer="bass")) if split else full
    if np.abs(y).max() < 1e-4:
        y = full
    tag, notes = _chord_model(y)
    acc = _pitch_print(y)
    heard = {"peaks": _key_scores(acc) if acc.max() > 0 else None, "chords": _key_scores(notes.mean(axis=0))}
    votes = [v for v in heard.values() if v]
    total = {k: float(np.mean([v[k] for v in votes])) for k in votes[0]}
    ranked = sorted(total, key=total.get, reverse=True)

    vocab = models.labels()["chords"]
    beats = np.array(rhythm.analyse(song)["beats"])
    edges = beats if len(beats) >= 8 else np.arange(0, song.duration, 0.5)
    edges = np.unique(np.concatenate([[0], edges[(edges > 0) & (edges < song.duration)], [song.duration]]))
    logs, rows = np.log(tag + 1e-6), []
    for a, b in zip(edges[:-1], edges[1:]):
        i = min(int(round(a * SR / HOP)), len(logs) - 1)
        rows.append(logs[i:max(i + 1, int(round(b * SR / HOP)))].mean(axis=0))
    rows = np.array(rows)
    chords = []
    for k, c in enumerate(_smooth(rows)):
        name, fit = _name(vocab[c]), float(np.exp(rows[k, c]))
        if chords and chords[-1]["chord"] == name:
            chords[-1]["end"] = float(edges[k + 1])
            chords[-1]["fit"].append(fit)
        else:
            chords.append({"chord": name, "start": float(edges[k]), "end": float(edges[k + 1]), "fit": [fit]})
    for c in chords:
        c["fit"] = float(np.mean(c["fit"]))
    return {"key": ranked[0], "key_margin": total[ranked[0]] - total[ranked[1]], "key_runner_up": ranked[1],
            "key_votes": {n: max(v, key=v.get) for n, v in heard.items() if v},
            "tuning_cents": float(librosa.estimate_tuning(y=y, sr=SR)) * 100, "chords": chords, "from_split": split}


def _smooth(scores, stay=1.0):
    """Viterbi with a cost for changing chord."""
    n, k = scores.shape
    best, back = scores[0].copy(), np.zeros((n, k), int)
    for i in range(1, n):
        jump = int(best.argmax())
        move = best[jump] - stay
        back[i] = np.where(best >= move, np.arange(k), jump)
        best = np.maximum(best, move) + scores[i]
    path = [int(best.argmax())]
    for i in range(n - 1, 0, -1):
        path.append(int(back[i, path[-1]]))
    return path[::-1]


def _note_name(midi):
    return f"{NAMES[midi % 12]}{midi // 12 - 1}"


def notes(song, start, end, layer="other"):
    """Every note in a layer, chords included, from Spotify's Basic Pitch model."""
    start, end = song.span(start, end, longest=60)
    y = librosa.resample(mono(song.audio(start, end, layer)), orig_sr=SR, target_sr=LSR).astype(np.float32)
    if np.abs(y).max() < 1e-4:
        return []
    net = models.session("notes")
    size, lap = 43844, 30 * 256
    x = np.concatenate([np.zeros(lap // 2, np.float32), y])
    frame, onset = [], []
    for a in range(0, len(x), size - lap):
        part = x[a:a + size]
        got = net.run(["StatefulPartitionedCall:1", "StatefulPartitionedCall:2"],
                      {"serving_default_input_2:0": np.pad(part, (0, size - len(part)))[None, :, None]})
        frame.append(got[0][0][15:-15])
        onset.append(got[1][0][15:-15])
    per = LSR / 256
    n = int(len(y) / 256)
    frame, onset = np.concatenate(frame)[:n].copy(), np.concatenate(onset)[:n]
    edge = np.pad(onset, ((1, 1), (0, 0)))
    peak = (onset > edge[:-2]) & (onset >= edge[2:]) & (onset > 0.5)
    out = []
    for t, p in sorted(zip(*np.nonzero(peak)), key=lambda q: -q[0]):
        e, quiet = t + 1, 0
        while e < len(frame) and quiet < 11:
            quiet = quiet + 1 if frame[e, p] < 0.3 else 0
            e += 1
        e -= quiet
        if e - t < 9:
            continue
        out.append({"midi": int(p + 21), "note": _note_name(int(p + 21)), "start": float(start + t / per),
                    "length": float((e - t) / per), "strength": float(frame[t:e, p].mean())})
        frame[t:e, p] = 0
    return sorted(out, key=lambda q: (q["start"], q["midi"]))


def line(song, start, end, layer="vocals"):
    """One voice, with its slides and tuning. Best for singing."""
    start, end = song.span(start, end, longest=30)
    y = librosa.resample(mono(song.audio(start, end, layer)), orig_sr=SR, target_sr=LSR)
    if len(y) < 4096:
        raise EarError("Pick at least a quarter of a second for melody.")
    hop = 256
    f0, voiced, prob = librosa.pyin(y, fmin=65, fmax=1200, sr=LSR, hop_length=hop, fill_na=np.nan)
    rms = librosa.feature.rms(y=y, hop_length=hop)[0][:len(f0)]
    voiced = voiced & (rms > max(0.05 * rms.max(), 1e-4))
    midi = librosa.hz_to_midi(np.where(voiced, f0, np.nan))
    found, run = [], []

    def close():
        if len(run) * hop / LSR >= 0.07:
            p = midi[run]
            centre = float(np.median(p))
            n = int(round(centre))
            found.append({"note": _note_name(n), "start": start + run[0] * hop / LSR,
                          "length": len(run) * hop / LSR, "cents_off": round((centre - n) * 100),
                          "slide": round(float(np.nanmean(p[-3:]) - np.nanmean(p[:3])), 1),
                          "confidence": float(prob[run].mean())})
        run.clear()

    for i, m in enumerate(midi):
        if np.isnan(m) or (run and abs(m - np.median(midi[run[-12:]])) > 0.8):
            close()
        if not np.isnan(m):
            run.append(i)
    close()
    return {"start": start, "end": end, "notes": found}
