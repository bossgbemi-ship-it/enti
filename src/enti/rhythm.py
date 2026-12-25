"""Pulse, groove and pocket."""

import librosa
import numpy as np
from scipy.signal import butter, sosfiltfilt

from .audio import SR, EarError, mono

LSR = 22050
BEND = 3  # how much quiet hits are lifted; higher hears ghosts, lower hears only the big hits
BANDS = {"low": (30, 150), "mid": (200, 2000), "high": (5000, 10000)}


def _envelope(y, lo, hi, hop):
    """How sharply each band's energy rises, sampled every hop."""
    sos = butter(4, [lo, hi], "bandpass", fs=LSR, output="sos")
    b = sosfiltfilt(sos, y)
    frames = librosa.util.frame(np.pad(b, (0, hop * 4)), frame_length=hop * 4, hop_length=hop)
    e = np.sqrt((frames ** 2).mean(axis=0))
    e = np.log1p(BEND * e / (np.percentile(e, 99) + 1e-9))
    return np.maximum(0, np.diff(e, prepend=e[0]))


MEL = dict(sr=LSR, n_fft=1024, n_mels=128, fmin=30, fmax=11000, htk=False, norm=None)


def _tracker(y):
    """Beat and bar-line strength 50 times a second, from the Beat This! model (JKU Linz)."""
    from . import models
    net = models.session("beats")
    mag = np.abs(librosa.stft(y, n_fft=1024, hop_length=441, pad_mode="reflect")) / 32
    x = np.log1p(1000 * (librosa.filters.mel(**MEL) @ mag)).T.astype(np.float32)
    n, size, edge = len(x), 1500, 6
    beat, down = np.full(n, -99.0), np.full(n, -99.0)
    for a in range(-edge, max(1, n - edge), size - 2 * edge):
        part = x[max(0, a):a + size]
        left = max(0, -a)
        part = np.pad(part, ((left, max(0, min(edge, size - left - len(part)))), (0, 0)))
        got = net.run(None, {"input_spectrogram": part[None]})
        lo = a + edge
        m = min(len(part) - 2 * edge, n - lo)
        for out, g in ((beat, got[0][0]), (down, got[1][0])):
            out[lo:lo + m] = g[edge:edge + m]
    return beat, down


def _peaks(v):
    from scipy.ndimage import maximum_filter1d
    return np.flatnonzero((v == maximum_filter1d(v, 7)) & (v > 0)) / 50


def analyse(song):
    from .layers import split_done
    split = split_done(song)
    return song.cached("rhythm-split" if split else "rhythm", lambda: _analyse(song, split))


def _tempo_map(beats, span=20.0):
    """Local tempo every 20 seconds, from straight lines through the beats."""
    out = []
    for a in np.arange(0, beats[-1] - span / 2, span):
        q = beats[(beats >= a) & (beats < a + span)]
        if len(q) < 10:
            continue
        gap = np.median(np.diff(q))
        steps = np.concatenate([[0], np.cumsum(np.maximum(1, np.round(np.diff(q) / gap)))])
        slope = np.polyfit(steps, q, 1)[0]
        out.append([float(a), float(60 / slope)])
    return out


def _analyse(song, split):
    y = librosa.resample(mono(song.audio()), orig_sr=SR, target_sr=LSR)
    hop = 256
    env = librosa.onset.onset_strength(y=y, sr=LSR, hop_length=hop, aggregate=np.median)
    if env.max() <= 1e-6:
        return {"tempo": None, "steady": False, "beats": [], "bars": []}
    t = np.arange(len(env)) * hop / LSR
    tempo, steady = _tempo(env, t)
    try:
        beat, down = _tracker(y)
        heard = _peaks(beat)
    except EarError:
        beat = down = None
        heard = np.zeros(0)
    f = tempo / 60
    lag = -np.angle((env * np.exp(-2j * np.pi * f * t)).sum()) / (2 * np.pi * f)
    even = np.arange(lag % (1 / f), song.duration, 1 / f)
    drift = []
    if len(heard) > 16:
        # Keep only stretches near the main tempo. The rest were counted at half or double speed.
        drift = [x for x in _tempo_map(heard) if abs(x[1] / tempo - 1) < 0.08]
        # One even grid is only honest if the heard beats keep the same phase from start to finish.
        half = 30 / tempo
        turn = np.exp(2j * np.pi * heard / half).mean()
        steady = bool(abs(turn) > 0.75)
        if steady:
            start = np.angle(turn) / (2 * np.pi) * half
            side = np.round((heard - start) / half).astype(int) % 2
            start += half * (side.mean() > 0.5)
            even = np.arange(start % (2 * half), song.duration, 2 * half)
    if steady or len(heard) < 16:
        beats = even
    else:
        beats = heard
        tempo = float(np.median([x for _, x in drift])) if drift else tempo
    if len(beats) < 8:
        return {"tempo": tempo, "steady": False, "beats": beats, "bars": beats[::4], "drift": drift}

    fine = 64
    source = librosa.resample(mono(song.audio(layer="drums")), orig_sr=SR, target_sr=LSR) if split else y
    envs = {k: _envelope(source, *v, fine) for k, v in BANDS.items()}
    if steady:
        # Slide the whole grid to where the hits really land.
        total = sum(e / (e.max() + 1e-9) for e in envs.values())
        # A trained ear already found the beat, so only fine tune it. Otherwise search a whole eighth note either way.
        reach = 0.03 if len(heard) > 16 else 30 / tempo
        shifts = np.arange(-reach, reach, 0.002)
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
    if down is not None:
        # Let the trained tracker vote on beat one across the whole song.
        at50 = np.clip((beats * 50).astype(int), 2, len(down) - 3)
        score = 1 / (1 + np.exp(-np.max([down[at50 + k] for k in range(-2, 3)], axis=0)))
    if steady or down is None:
        phase = [score[p::4].mean() for p in range(4)]
        p = int(np.argmax(phase))
        ranked = sorted(phase)
        margin = float((ranked[-1] - ranked[-2]) / (ranked[-1] + 1e-9))
        bars = beats[p::4]
    else:
        marks = _peaks(down)
        bars = np.unique([beats[np.argmin(np.abs(beats - m))] for m in marks]) if len(marks) > 3 else beats[::4]
        p = int(np.argmin(np.abs(beats - bars[0])))
        margin = float((np.round(np.diff(np.searchsorted(beats, bars))) == 4).mean())
    out = {"tempo": tempo, "steady": bool(steady), "beats": beats, "bars": bars, "downbeat_margin": margin,
           "alternatives": [tempo / 2, tempo * 2], "drift": drift, "from_drums": split}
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
    """How often each sixteenth of the bar is hit, and where the hits land against an even grid."""
    if len(beats) < 9:
        return None
    step = float(np.median(np.diff(beats))) / 4
    bars = len(beats) // 4
    pattern, pocket = {}, {}
    reach = max(1, int(0.03 * LSR / hop))
    for band, env in envs.items():
        # A hit is the top of a rise, clear of its neighbours, and at least a third as strong as this band's big hits.
        tops = np.flatnonzero((env[1:-1] > env[:-2]) & (env[1:-1] >= env[2:])) + 1
        strong = np.percentile(env[tops], 98) * 0.35 if len(tops) else 0
        hits = [i for i in tops if env[i] > strong and env[i] == env[max(0, i - reach):i + reach + 1].max()]
        grid, offs = np.zeros((bars, 16), bool), []
        for i in hits:
            t = i * hop / LSR
            k = int(np.searchsorted(beats, t + step / 2)) - 1
            if k < 0 or k // 4 >= bars:
                continue
            place = (t - beats[k]) / step
            s = int(round(place))
            slot = k * 4 + s
            if slot // 16 < bars:
                grid[slot // 16, slot % 16] = True
                offs.append((place - s) * step * 1000)
        playing = grid.any(axis=1)
        rate = grid[playing].mean(axis=0) if playing.any() else np.zeros(16)
        pattern[band] = "".join("X" if v > 0.6 else "x" if v > 0.3 else "." for v in rate)
        if len(offs) >= 8:
            pocket[band] = {"ms": float(np.median(offs)), "spread_ms": float(np.std(offs)), "hits": len(offs)}
    return {"pattern": pattern, "pocket": pocket, "push": _push(pattern)}


# How strong each sixteenth of the bar feels, from Longuet-Higgins and Lee's model of metre.
STRENGTH = [0, -4, -3, -4, -2, -4, -3, -4, -1, -4, -3, -4, -2, -4, -3, -4]


def _push(pattern):
    """Syncopation: hits on weak steps that leave the next stronger step empty, which tugs the body forward."""
    found = []
    filled = [a != "." or b != "." for a, b in zip(pattern["low"], pattern["mid"])]
    for band in ("low", "mid"):
        hits = [c != "." for c in pattern[band]]
        for i in range(16):
            if not hits[i]:
                continue
            for k in range(1, 16):
                j = (i + k) % 16
                if filled[j]:
                    break
                if STRENGTH[j] > STRENGTH[i]:
                    found.append({"band": band, "step": i + 1, "pull": STRENGTH[j] - STRENGTH[i]})
                    break
    return {"score": sum(f["pull"] for f in found), "hits": found}
