"""The sound as a picture, for AIs that can see."""

import io
import threading

import librosa
import numpy as np

from . import form, harmony, rhythm
from .audio import SR, clock, mono

_lock = threading.Lock()


def picture(song, start, end, layer="mix"):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure
    from matplotlib.ticker import FuncFormatter

    start, end = song.span(start, end)
    st = song.audio(start, end, layer)
    y = mono(st)
    span = end - start
    hop = max(256, int(len(y) / 1600))
    n_fft = max(2048, 2 ** int(np.ceil(np.log2(hop * 2))))
    mel = librosa.power_to_db(librosa.feature.melspectrogram(
        y=y, sr=SR, n_fft=n_fft, hop_length=hop, n_mels=128, fmin=30, fmax=16000), ref=np.max)
    chroma = librosa.feature.chroma_stft(y=y, sr=SR, n_fft=max(8192, n_fft), hop_length=hop)
    step = max(1, len(y) // 1600)
    k = len(y) // step
    peaks = np.abs(y[:k * step].reshape(k, step)).max(axis=1)
    beats = [b for b in rhythm.analyse(song)["bars"] if start <= b <= end]
    changes = [c["at"] for c in form.analyse(song)["changes"] if start < c["at"] < end]

    with _lock:
        fig = Figure(figsize=(12, 7.5), dpi=100, layout="constrained")
        ax = fig.subplots(3, 1, sharex=True, height_ratios=[1, 3, 1.4])
        ax[0].fill_between(np.linspace(start, end, k), -peaks, peaks, color="#4a2c82", lw=0)
        ax[0].set_ylim(-1.05, 1.05)
        ax[0].set_ylabel("loudness")
        box = [start, end]
        ax[1].imshow(mel, origin="lower", aspect="auto", extent=box + [0, 128], cmap="magma", vmin=-70, vmax=0)
        freqs = librosa.mel_frequencies(n_mels=128, fmin=30, fmax=16000)
        marks = [60, 150, 500, 1000, 2000, 5000, 10000]
        ax[1].set_yticks([int(np.argmin(abs(freqs - f))) for f in marks], [f"{f} Hz" for f in marks])
        ax[1].set_ylabel("low to high")
        ax[2].imshow(chroma, origin="lower", aspect="auto", extent=box + [-0.5, 11.5], cmap="viridis")
        ax[2].set_yticks(range(12), harmony.NAMES, fontsize=7)
        ax[2].set_ylabel("notes")
        for a in ax:
            if span < 45:
                for b in beats:
                    a.axvline(b, color="#ffffff" if a is not ax[0] else "#999999", lw=0.6, alpha=0.6)
            for c in changes:
                a.axvline(c, color="#ffb000", lw=2)
        ax[2].xaxis.set_major_formatter(FuncFormatter(lambda v, _: clock(v)))
        ax[0].set_title(f"{song.id}  {clock(start)} to {clock(end)}  layer: {layer}"
                        "   (gold = section change, thin = bar lines when zoomed in)", fontsize=10)
        buf = io.BytesIO()
        fig.savefig(buf, format="png")
    return buf.getvalue()
