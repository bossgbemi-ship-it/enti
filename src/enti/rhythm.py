"""Pulse, groove and pocket."""

import librosa
import numpy as np
from scipy.signal import butter, sosfiltfilt

from .audio import SR, mono

LSR = 22050
BANDS = {"low": (30, 150), "mid": (200, 2000), "high": (5000, 10000)}


def _envelope(y, lo, hi, hop):
    """How sharply each band's energy rises, sampled every hop."""
    sos = butter(4, [lo, hi], "bandpass", fs=LSR, output="sos")
    b = sosfiltfilt(sos, y)
    frames = librosa.util.frame(np.pad(b, (0, hop * 4)), frame_length=hop * 4, hop_length=hop)
    e = np.sqrt((frames ** 2).mean(axis=0))
    e = np.log1p(200 * e / (np.percentile(e, 99) + 1e-9))
    return np.maximum(0, np.diff(e, prepend=e[0]))


def analyse(song):
    return song.cached("rhythm", lambda: _analyse(song))


def _analyse(song):
    y = librosa.resample(mono(song.audio()), orig_sr=SR, target_sr=LSR)
    hop = 256
    env = librosa.onset.onset_strength(y=y, sr=LSR, hop_length=hop, aggregate=np.median)
    if env.max() <= 1e-6:
        return {"tempo": None, "beats": [], "bars": [], "steadiness": 0}
    t = np.arange(len(env)) * hop / LSR
    tempo, steady = _tempo(env, t)
    if steady:
        # Phase of the pulse at that tempo, then a perfectly even grid.
        f = tempo / 60
        lag = -np.angle((env * np.exp(-2j * np.pi * f * t)).sum()) / (2 * np.pi * f)
        beats = np.arange(lag % (1 / f), song.duration, 1 / f)
    else:
        _, frames = librosa.beat.beat_track(onset_envelope=env, sr=LSR, hop_length=hop, bpm=tempo, trim=False)
        beats = librosa.frames_to_time(frames, sr=LSR, hop_length=hop)
    if len(beats) < 8:
        return {"tempo": tempo, "steady": False, "beats": beats, "bars": beats[::4], "steadiness": 0}

    fine = 64
    envs = {k: _envelope(y, *v, fine) for k, v in BANDS.items()}
    if steady:
        # Slide the whole grid to where the hits really land.
        total = sum(e / (e.max() + 1e-9) for e in envs.values())
        eighth = 30 / tempo
        shifts = np.arange(-eighth, eighth, 0.002)
        score = [total[np.clip(((beats + s) * LSR / fine).astype(int), 0, len(total) - 1)].sum() for s in shifts]
        beats = beats + shifts[int(np.argmax(score))]
    beats = beats[(beats >= 0) & (beats < song.duration)]

    # Beat one: where low hits and harmony changes pile up. This is a guess.
    low = envs["low"]
    at = lambda e, t, w=6: e[max(0, int(t * LSR / fine) - w):int(t * LSR / fine) + w + 1].max(initial=0)
    lows = np.array([at(low, t) for t in beats])
    chroma = librosa.feature.chroma_stft(y=y, sr=LSR, hop_length=1024, n_fft=4096)
    idx = np.clip((beats * LSR / 1024).astype(int), 1, chroma.shape[1] - 1)
    sync = librosa.util.sync(chroma, idx)[:, 1:len(beats) + 1]
    change = np.zeros(len(beats))
    m = min(sync.shape[1], len(beats))
    unit = sync / (np.linalg.norm(sync, axis=0) + 1e-9)
    change[1:m] = 1 - (unit[:, 1:m] * unit[:, :m - 1]).sum(axis=0)
    score = lows / (lows.max() + 1e-9) + 2 * change / (change.max() + 1e-9)
    phase = [score[p::4].mean() for p in range(4)]
    p = int(np.argmax(phase))
    ranked = sorted(phase)
    out = {
        "tempo": tempo, "steady": steady,
        "beats": beats, "bars": beats[p::4],
        "steadiness": 1.0 if steady else 0.0,
        "downbeat_margin": float((ranked[-1] - ranked[-2]) / (ranked[-1] + 1e-9)),
        "alternatives": [tempo / 2, tempo * 2],
    }
    out["groove"] = _groove(envs, beats[p:], fine) if steady else None
    return out


def _tempo(env, t):
    """Find the pulse whose beat, half beat and quarter beat all line up with the hits."""
    e = env - env.mean()
    norm = np.abs(e).sum() + 1e-9
    span = t[-1] - t[0] + 1e-9

    def pull(bpms):
        out = []
        for part, w in ((1, 1.0), (2, 0.8), (4, 0.6)):
            f = np.asarray(bpms) / 60 * part
            out.append(w * np.abs(np.exp(-2j * np.pi * np.outer(f, t)) @ e) / norm)
        prior = np.exp(-0.5 * (np.log2(np.asarray(bpms) / 108) / 0.6) ** 2)
        return np.sum(out, axis=0) * prior

    step = min(0.5, 60 / span / 8)
    coarse = np.arange(60, 190, step)
    best = coarse[int(np.argmax(np.concatenate([pull(c) for c in np.array_split(coarse, 16)])))]
    fine = np.arange(best - step, best + step, step / 20)
    tempo = float(fine[int(np.argmax(pull(fine)))])

    # Steady means the pulse keeps the same phase from one stretch of the song to the next.
    f = tempo / 60
    parts = [(e[c] * np.exp(-2j * np.pi * 2 * f * t[c])).sum()
             for c in np.array_split(np.arange(len(t)), max(3, int(span / 12)))]
    agree = abs(sum(parts)) / (sum(abs(p) for p in parts) + 1e-9)
    return tempo, bool(agree > 0.8)


def _groove(envs, beats, hop):
    """Average one-bar pattern on a 16-step grid, plus where each band sits against it."""
    if len(beats) < 9:
        return None
    step = float(np.median(np.diff(beats))) / 4
    bars = len(beats) // 4
    pattern, pocket = {}, {}
    half = max(1, int(step / 2 * LSR / hop))
    for band, env in envs.items():
        grid, offs, weights = np.zeros((bars, 16)), [], []
        strong = np.percentile(env, 98) * 0.5
        for b in range(bars):
            for s in range(16):
                c = int((beats[b * 4] + s * step) * LSR / hop)
                win = env[max(0, c - half):c + half]
                if len(win) < half:
                    continue
                k = int(win.argmax())
                grid[b, s] = win[k]
                if win[k] > strong:
                    offs.append((k - (c - max(0, c - half))) * hop / LSR * 1000)
                    weights.append(win[k])
        mean = grid.mean(axis=0)
        top = mean.max() + 1e-9
        pattern[band] = "".join("X" if v > 0.65 * top else "x" if v > 0.35 * top else "." for v in mean)
        if len(offs) >= 8:
            pocket[band] = {"ms": float(np.median(offs)), "spread_ms": float(np.std(offs)), "hits": len(offs)}
    return {"pattern": pattern, "pocket": pocket}
