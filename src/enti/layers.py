"""Pull a song apart.

True stems come from KUIELab's MDX-Net: a small network per instrument that paints which part of the
spectrogram belongs to it. Research on song structure found that splitting first helps every later step,
because drums stop hiding chords and voices stop hiding drums.
"""

import os
import tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import soundfile as sf

from . import models
from .audio import SR, EarError

STEMS = ("vocals", "drums", "bass", "other")
ROUGH = ("hits", "tones", "lows", "centre", "sides")
FFT = {"drums": 4096, "bass": 16384, "vocals": 6144}
HOP = 1024
VERSION = "s2"  # change this only when the splitting itself changes, because splitting is slow


def available():
    return ("mix",) + STEMS + ROUGH


_running, _pool = {}, ThreadPoolExecutor(1)


def split_done(song):
    return all((song.dir / f"{s}-{VERSION}.wav").exists() for s in STEMS)


def need_stems(song):
    """Make sure the song is split. A server does it in the background so the AI is not left hanging."""
    if split_done(song):
        return
    wait = f"about {max(1, round(song.duration * 1.2 / 60))} minutes on a small machine"
    if not os.environ.get("ENTI_BACKGROUND"):
        layer_path(song, "drums")
        return
    job = _running.get(song.id)
    if job and job.done() and job.exception():
        _running.pop(song.id)
        raise EarError(f"Splitting failed: {job.exception()}")
    if not job:
        _running[song.id] = _pool.submit(layer_path, song, "drums")
        raise EarError(f"Splitting the song into vocals, drums, bass and other. This takes {wait}, once. Call again after that.")
    raise EarError(f"Still splitting ({wait} in total). Use listen, look or compare on the full mix meanwhile.")


def layer_path(song, layer):
    if layer not in available():
        raise EarError(f"No layer called {layer}. Choose from: {', '.join(available())}.")
    path = song.dir / f"{layer}-{VERSION}.wav"
    if not path.exists():
        from .library import _lock
        with _lock((song.id, "layers")):
            if not path.exists():
                made = split(song.audio()) if layer in STEMS else {layer: _rough(song.audio(), layer)}
                for name, y in made.items():
                    fd, tmp = tempfile.mkstemp(dir=song.dir, suffix=".wav")
                    os.close(fd)
                    sf.write(tmp, y, SR, subtype="FLOAT")
                    os.replace(tmp, song.dir / f"{name}-{VERSION}.wav")
    return path


def split(y):
    """Stereo audio to vocals, drums, bass and other. The four always add back up to the original."""
    out = {name: extract(name, y) for name in ("drums", "bass", "vocals")}
    out["other"] = y - sum(out.values())
    return out


def extract(name, y, overlap=0.12):
    net, size = models.session(name), FFT[name]
    _, _, rows, cols = net.get_inputs()[0].shape
    window = np.hanning(size + 1)[:-1].astype(np.float32)
    # Each pass covers a stretch of song plus padding at both ends, which is thrown away.
    span, pad = HOP * (cols - 1), size // 2
    keep = span - 2 * pad
    step = int(keep * (1 - overlap))
    ramp = keep - step
    fade = np.minimum(1, np.minimum(np.arange(1, keep + 1), np.arange(keep, 0, -1)) / ramp).astype(np.float32)
    x = np.pad(y.T.astype(np.float32), ((0, 0), (pad, span)))
    out, weight = np.zeros((2, len(y)), np.float32), np.zeros(len(y), np.float32)
    norm = np.zeros(span + size, np.float32)
    for i in range(cols):
        norm[i * HOP:i * HOP + size] += window ** 2
    for a in range(0, len(y), step):
        part = np.pad(x[:, a:a + span], ((0, 0), (pad, pad)), mode="reflect")
        frames = np.lib.stride_tricks.sliding_window_view(part, size, axis=1)[:, ::HOP] * window
        spec = np.fft.rfft(frames, axis=-1).transpose(0, 2, 1)
        n = min(rows, spec.shape[1])
        feed = np.zeros((1, 4, rows, cols), np.float32)
        for c in (0, 1):
            feed[0, 2 * c, :n], feed[0, 2 * c + 1, :n] = spec[c, :n].real, spec[c, :n].imag
        got = net.run(None, {"input": feed})[0][0]
        full = np.zeros((2, cols, size // 2 + 1), np.complex64)
        for c in (0, 1):
            full[c, :, :n] = (got[2 * c, :n] + 1j * got[2 * c + 1, :n]).T
        waves = np.fft.irfft(full, n=size, axis=-1).astype(np.float32) * window
        buf = np.zeros((2, span + size), np.float32)
        for i in range(cols):
            buf[:, i * HOP:i * HOP + size] += waves[:, i]
        buf = (buf / np.maximum(norm, 1e-8))[:, 2 * pad:2 * pad + keep]
        m = min(keep, len(y) - a)
        out[:, a:a + m] += buf[:, :m] * fade[:m]
        weight[a:a + m] += fade[:m]
    return (out / np.maximum(weight, 1e-6)).T


def _rough(y, layer):
    if layer == "centre":
        return np.repeat(y.mean(axis=1, keepdims=True), 2, axis=1)
    if layer == "sides":
        s = (y[:, 0] - y[:, 1]) / 2
        return np.stack([s, s], axis=1)
    if layer == "lows":
        from scipy.signal import butter, sosfiltfilt
        return sosfiltfilt(butter(4, 160, "low", fs=SR, output="sos"), y, axis=0).astype(np.float32)
    import librosa
    cut = librosa.effects.percussive if layer == "hits" else librosa.effects.harmonic
    return np.stack([cut(y[:, c], margin=2.0) for c in (0, 1)], axis=1).astype(np.float32)
