"""Songs built from scratch, so every answer is known before the ear listens."""

import numpy as np

SR = 44100
PITCH = {n: i for i, n in enumerate(["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"])}


def hz(m):
    return 440 * 2 ** ((m - 69) / 12)


def tone(m, dur, harmonics=6, decay=0.0):
    t = np.arange(int(dur * SR)) / SR
    y = sum(np.sin(2 * np.pi * hz(m) * k * t) / k ** 1.5 for k in range(1, harmonics + 1))
    env = np.minimum(1, t / 0.01) * np.minimum(1, (dur - t) / 0.02) * np.exp(-decay * t)
    return y * env


def kick():
    t = np.arange(int(0.18 * SR)) / SR
    return np.sin(2 * np.pi * (55 * t + 6 * (1 - np.exp(-t * 40)))) * np.exp(-t * 18)


def noise(rng, dur, decay, high):
    n = rng.standard_normal(int(dur * SR))
    if high:
        n = np.diff(np.diff(n, prepend=0), prepend=0) / 3
    return n * np.exp(-np.arange(len(n)) / SR * decay)


def put(y, x, t, gain=1.0):
    i = max(0, int(t * SR))
    x = x[:max(0, len(y) - i)]
    y[i:i + len(x)] += x * gain


def song(bpm=104, chords=("Am", "F", "C", "G"), plan="IIIIFFFFFFFFBBBBFFFFFFFF",
         gap_before=None, hat_late_ms=0, seed=0, tail=0.0):
    """plan: one letter per bar. I = pad only, F = full band, B = pad and hats."""
    rng = np.random.default_rng(seed)
    beat = 60 / bpm
    y = np.zeros((int((len(plan) * 4 * beat + tail) * SR), 2))
    for b, part in enumerate(plan):
        t0 = b * 4 * beat
        c = chords[b % len(chords)]
        minor = c.endswith("m")
        root = PITCH[c.rstrip("m")]
        notes = [48 + root, 48 + root + (3 if minor else 4), 48 + root + 7]
        for k, n in enumerate(notes):
            pad = tone(n + 12, 4 * beat * 0.99) * 0.05
            put(y, np.stack([pad * (0.7 + 0.3 * (k != 1)), pad * (0.7 + 0.3 * (k != 0))], 1), t0)
        s = beat / 4
        if part == "F":
            for step in (0, 6, 8, 14):
                put(y, np.repeat(kick()[:, None], 2, 1), t0 + step * s, 0.55)
            for step in (4, 12):
                put(y, np.repeat(noise(rng, 0.15, 30, False)[:, None], 2, 1), t0 + step * s, 0.12)
            bass = tone(36 + root, beat * 1.5, 4, 1.0)
            for step in (0, 8):
                put(y, np.repeat(bass[:, None], 2, 1), t0 + step * s, 0.18)
        if part in "FB":
            for step in range(0, 16, 2):
                put(y, np.repeat(noise(rng, 0.05, 90, True)[:, None], 2, 1),
                    t0 + step * s + hat_late_ms / 1000, 0.15)
    if gap_before is not None:
        t = gap_before * 4 * beat
        y[int((t - 0.4) * SR):int(t * SR)] = 0
    return (y / np.abs(y).max() * 0.9).astype(np.float32)
