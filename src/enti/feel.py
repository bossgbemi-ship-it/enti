"""The human part. People mark a moment and say what it does to them.

Each note is stored with a fingerprint of the sound, so a new moment can be
compared with every moment people have already described.
"""

import json
import threading
import time
import uuid

import librosa
import numpy as np

from . import rhythm, tone
from .audio import SR, EarError
from .library import home

NEAR = 0.8
_write = threading.Lock()


def fingerprint(song, start, end):
    """What the moment is, and how it differs from the seconds before it."""
    start, end = song.span(start, end, longest=20)
    if end - start < 0.25:
        start = max(0, end - 0.25)
    now = _describe(song.audio(start, end))
    before = _describe(song.audio(max(0, start - 4), start)) if start > 0.5 else now
    tempo = rhythm.analyse(song)["tempo"] or 100
    # Dividing by these makes a difference of 1 roughly "clearly noticeable".
    pulse = [np.log2(tempo / 100) / 0.25]
    return [round(float(x), 3) for x in np.concatenate([now, pulse, 0.7 * (now - before)])]


def _describe(y):
    m = tone.measure(y)
    x = y.mean(axis=1)
    env = librosa.onset.onset_strength(y=x, sr=SR, hop_length=1024)
    peaks = librosa.util.peak_pick(env, pre_max=2, post_max=2, pre_avg=5, post_avg=5, delta=1.0, wait=2)
    density = len(peaks) / (len(x) / SR)
    chroma = librosa.feature.chroma_stft(y=x, sr=SR, n_fft=8192, hop_length=4096).mean(axis=1)
    spread = float((chroma / (chroma.max() + 1e-9)).mean())
    return np.array([m["level_db"] / 6, m["punch_db"] / 5, np.log2(max(m["brightness_hz"], 50) / 1000),
                     *(np.maximum(v, -40) / 8 for v in m["balance_db"].values()),
                     m["side_share"]["mid"] / 0.2, m["side_share"]["presence"] / 0.2,
                     density / 3, spread / 0.2])


def _path():
    return home() / "feel.jsonl"


def notes():
    if not _path().exists():
        return []
    return [json.loads(line) for line in _path().read_text().splitlines() if line.strip()]


def teach(song, start, end, words, who="someone"):
    words = " ".join(str(words).split())
    if not 2 <= len(words) <= 500:
        raise EarError("Say what you feel in 2 to 500 characters.")
    start, end = song.span(start, end)
    note = {"id": uuid.uuid4().hex[:8], "song": song.id, "title": song.info["title"], "start": round(start, 2),
            "end": round(end, 2), "words": words, "who": str(who)[:60] or "someone", "added": time.time(),
            "print": fingerprint(song, start, end)}
    with _write, open(_path(), "a") as f:
        f.write(json.dumps(note, ensure_ascii=False) + "\n")
    return note


def forget(note_id):
    from .library import write_atomic
    with _write:
        keep = [n for n in notes() if n["id"] != note_id]
        found = len(keep) != len(notes())
        write_atomic(_path(), "".join(json.dumps(n, ensure_ascii=False) + "\n" for n in keep).encode())
    return found


def recall(song, start, end, count=5):
    """Notes attached to sounds most like this one, nearest first."""
    here = np.array(fingerprint(song, start, end))
    out = []
    for n in notes():
        d = float(np.sqrt(((np.array(n["print"]) - here) ** 2).mean()))
        out.append({**{k: n[k] for k in ("id", "song", "title", "start", "end", "words", "who")},
                    "distance": d, "same_song": n["song"] == song.id})
    return sorted(out, key=lambda n: n["distance"])[:count]
