"""Who is playing. Listens to the instruments left after drums, bass and voice are taken out."""

import librosa
import numpy as np

from . import models
from .audio import SR, db, mono
from .layers import STEMS, need_stems

RATE = 32000
KNOWN = {"Saxophone": "saxophone", "Trumpet": "trumpet", "Trombone": "trombone", "Flute": "flute", "Clarinet": "clarinet",
         "Harmonica": "harmonica", "Accordion": "accordion", "Acoustic guitar": "acoustic guitar",
         "Electric guitar": "electric guitar", "Guitar": "guitar", "Piano": "piano", "Electric piano": "electric piano",
         "Organ": "organ", "Synthesizer": "synth", "Violin, fiddle": "violin", "String section": "strings",
         "Marimba, xylophone": "marimba or log drum", "Steelpan": "steelpan", "Harp": "harp", "Choir": "choir",
         "Brass instrument": "brass", "Keyboard (musical)": "keys"}
# Close cousins sound alike to the model, so one lead line is reported once, not as five players.
FAMILIES = (("saxophone", "trumpet", "trombone", "brass", "clarinet", "flute", "harmonica", "accordion"),
            ("piano", "electric piano", "organ", "keys"), ("guitar", "acoustic guitar", "electric guitar"),
            ("violin", "strings"), ("marimba or log drum", "steelpan"), ("synth",), ("harp",), ("choir",))
CLEAR, MAYBE = 0.15, 0.07


def _mel(y):
    y = y[1:] - 0.97 * y[:-1]
    window = np.pad(np.hanning(800), 112)
    power = np.abs(librosa.stft(y, n_fft=1024, hop_length=320, window=window, pad_mode="reflect")) ** 2
    bank = np.load(models.HERE / "instruments.npz")["mel"]
    return ((np.log(bank @ power + 1e-5) + 4.5) / 5).astype(np.float32)


def instruments(song):
    need_stems(song)
    return song.cached("players", lambda: _instruments(song))


def _instruments(song):
    names = models.labels()["sounds"]
    pick = [names.index(k) for k in KNOWN]
    y = librosa.resample(mono(song.audio(layer="other")), orig_sr=SR, target_sr=RATE).astype(np.float32)
    top = np.abs(y).max()
    if top < 1e-3:
        return []
    y = y / top
    rows = []
    for a in range(0, max(1, len(y) - 2 * RATE), 5 * RATE):
        part = y[a:a + 10 * RATE]
        if len(part) < 2 * RATE or np.abs(part).max() < 0.02:
            continue
        p = models.session("instruments").run(None, {"mel": _mel(part)[None, None]})[0].ravel()
        rows.append({"start": a / RATE, "end": (a + len(part)) / RATE,
                     "heard": {n: round(float(p[i]), 3) for n, i in zip(KNOWN.values(), pick)}})
    return rows


def summary(song, start=0, end=None):
    start, end = song.span(start, end)
    rows = [r for r in instruments(song) if r["end"] > start + 1 and r["start"] < end - 1]
    out = []
    for family in FAMILIES:
        top = {n: max((r["heard"][n] for r in rows), default=0) for n in family}
        order = sorted((n for n in family if top[n] >= MAYBE), key=lambda n: -top[n])
        if not order:
            continue
        each = [max(r["heard"][n] for n in family) for r in rows]
        cousins = [n for n in order[1:3] if top[n] > 0.4 * top[order[0]]]
        out.append({"name": order[0], "label": order[0] + (f" (or {' or '.join(cousins)})" if cousins else ""),
                    "best": top[order[0]], "share": float(np.mean([v >= MAYBE for v in each])),
                    "at": rows[int(np.argmax(each))]["start"], "members": {n: top[n] for n in order}})
    return sorted(out, key=lambda r: -r["best"])


def levels(song, start, end):
    """Loudness of each stem in dB over a stretch."""
    return {n: round(db(np.sqrt((song.audio(start, end, n) ** 2).mean())), 1) for n in STEMS}
