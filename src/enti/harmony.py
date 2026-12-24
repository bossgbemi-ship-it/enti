"""Key, chords and melody."""

import librosa
import numpy as np

from .audio import SR, EarError, mono

NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
MAJOR = np.array([5.0, 2.0, 3.5, 2.0, 4.5, 4.0, 2.0, 4.5, 2.0, 3.5, 1.5, 4.0])
MINOR = np.array([5.0, 2.0, 3.5, 4.5, 2.0, 4.0, 2.0, 4.5, 3.5, 2.0, 1.5, 4.0])
LSR = 22050


def _templates():
    t, names = [], []
    for root in range(12):
        for suffix, notes in (("", (0, 4, 7)), ("m", (0, 3, 7))):
            v = np.zeros(12)
            for n, w in zip(notes, (1.0, 0.9, 0.9)):
                v[(root + n) % 12] = w
            t.append(v / np.linalg.norm(v))
            names.append(NAMES[root] + suffix)
    return np.array(t), names


def analyse(song):
    return song.cached("harmony", lambda: _analyse(song))


def _analyse(song):
    from . import rhythm
    y = librosa.resample(mono(song.audio()), orig_sr=SR, target_sr=LSR)
    if np.abs(y).max() < 1e-4:
        return {"key": None, "chords": []}
    harm = librosa.effects.harmonic(y, margin=3.0)
    hop = 1024
    tuning = float(librosa.estimate_tuning(y=harm, sr=LSR))
    chroma = librosa.feature.chroma_cqt(y=harm, sr=LSR, hop_length=hop, tuning=tuning)
    energy = librosa.feature.rms(y=harm, hop_length=hop)[0][:chroma.shape[1]]
    chroma = chroma[:, :len(energy)]
    profile = (chroma * energy).sum(axis=1)

    keys = []
    for root in range(12):
        for name, prof in (("major", MAJOR), ("minor", MINOR)):
            r = np.corrcoef(np.roll(prof, root), profile)[0, 1]
            keys.append((float(r), f"{NAMES[root]} {name}"))
    keys.sort(reverse=True)

    beats = rhythm.analyse(song)["beats"]
    edges = beats if len(beats) >= 8 else np.arange(0, song.duration, 0.5)
    edges = np.unique(np.concatenate([[0], edges, [song.duration]]))
    t, names = _templates()
    # Chords that belong to the key get a small head start.
    root, mode = keys[0][1].split()
    tonic = (NAMES.index(root) + (3 if mode == "minor" else 0)) % 12
    home = {NAMES[(tonic + i) % 12] + m for i, m in ((0, ""), (2, "m"), (4, "m"), (5, ""), (7, ""), (9, "m"))}
    lean = np.array([0.06 if x in home else 0.0 for x in names])
    loud = np.percentile(energy, 95)
    scores = []
    for a, b in zip(edges[:-1], edges[1:]):
        i, j = int(a * LSR / hop), max(int(a * LSR / hop) + 1, int(b * LSR / hop))
        seg = chroma[:, i:j]
        if seg.size == 0 or energy[i:j].mean() < 0.03 * loud:
            scores.append(np.concatenate([np.zeros(24), [1.0]]))
            continue
        v = np.median(seg, axis=1)
        # Drums and voices raise all twelve notes together. Take that floor out before matching.
        v = np.maximum(0, v - np.percentile(v, 40))
        s = t @ (v / (np.linalg.norm(v) + 1e-9)) + lean
        scores.append(np.concatenate([s, [0.4]]))
    scores = np.array(scores)
    path = _smooth(scores)
    chords = []
    for k, c in enumerate(path):
        name = "none" if c == 24 else names[c]
        if chords and chords[-1]["chord"] == name:
            chords[-1]["end"] = float(edges[k + 1])
            chords[-1]["fit"].append(float(scores[k, c]))
        else:
            chords.append({"chord": name, "start": float(edges[k]), "end": float(edges[k + 1]),
                           "fit": [float(scores[k, c])]})
    for c in chords:
        c["fit"] = float(np.mean(c["fit"]))
    return {"key": keys[0][1], "key_fit": keys[0][0], "key_margin": keys[0][0] - keys[1][0],
            "key_runner_up": keys[1][1], "tuning_cents": tuning * 100, "chords": chords}


def _smooth(scores, stay=0.3):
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


def melody(song, start, end, layer="mix"):
    """The strongest single line, as notes with timing and pitch drift."""
    start, end = song.span(start, end, longest=30)
    y = librosa.resample(mono(song.audio(start, end, layer)), orig_sr=SR, target_sr=LSR)
    if len(y) < 4096:
        raise EarError("Pick at least a quarter of a second for melody.")
    hop = 256
    f0, voiced, prob = librosa.pyin(y, fmin=65, fmax=1200, sr=LSR, hop_length=hop, fill_na=np.nan)
    rms = librosa.feature.rms(y=y, hop_length=hop)[0][:len(f0)]
    voiced = voiced & (rms > 0.05 * rms.max())
    midi = librosa.hz_to_midi(np.where(voiced, f0, np.nan))
    notes, run = [], []

    def close():
        if len(run) * hop / LSR >= 0.07:
            p = midi[run]
            centre = float(np.median(p))
            n = int(round(centre))
            notes.append({"note": f"{NAMES[n % 12]}{n // 12 - 1}", "start": start + run[0] * hop / LSR,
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
    return {"start": start, "end": end, "notes": notes}
