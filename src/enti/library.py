"""The song shelf. Songs, cached measurements and feel notes live in ENTI_HOME."""

import hashlib
import json
import os
import re
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from . import __version__, fetch
from .audio import SR, EarError, decode, encode_mp3

_locks = {}
_guard = threading.Lock()


def home():
    p = Path(os.environ.get("ENTI_HOME", Path.home() / ".enti"))
    (p / "songs").mkdir(parents=True, exist_ok=True)
    return p


def _lock(key):
    with _guard:
        return _locks.setdefault(key, threading.RLock())


def write_atomic(path, data):
    fd, tmp = tempfile.mkstemp(dir=path.parent)
    with os.fdopen(fd, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


class Song:
    def __init__(self, sid):
        if not re.fullmatch(r"[0-9a-f]{10}", sid or ""):
            raise EarError("Song ids are 10 characters, like 3fa9c01b2d. Call songs to see them.")
        self.id = sid
        self.dir = home() / "songs" / sid
        if not (self.dir / "info.json").exists():
            raise EarError(f"No song with id {sid}. Call songs to see what is on the shelf.")
        self.info = json.loads((self.dir / "info.json").read_text())
        self.duration = self.info["duration"]

    @property
    def title(self):
        return "(title hidden: blind listen)" if self.info.get("blind") else self.info["title"]

    def span(self, start=0.0, end=None, longest=None):
        start = float(start or 0)
        end = self.duration if end in (None, 0) else min(float(end), self.duration)
        if not 0 <= start < end:
            raise EarError(f"Pick a start before the end, inside 0 to {self.duration:.1f} seconds.")
        if longest and end - start > longest:
            end = start + longest
        return start, end

    def audio(self, start=0.0, end=None, layer="mix"):
        start, end = self.span(start, end)
        path = self.dir / "mix.wav"
        if layer != "mix":
            from .layers import layer_path
            path = layer_path(self, layer)
        y, _ = sf.read(path, start=int(start * SR), stop=int(end * SR), dtype="float32", always_2d=True)
        return y

    def cached(self, name, make):
        """Compute once per song and engine version, then reuse."""
        path = self.dir / f"{name}-{__version__}.json"
        with _lock((self.id, name)):
            if path.exists():
                return json.loads(path.read_text())
            value = make()
            write_atomic(path, json.dumps(value, default=_plain).encode())
            return json.loads(path.read_text())


def _plain(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(type(x))


def add_file(path, title=None, blind=False):
    path = Path(path).expanduser()
    if not path.is_file():
        raise EarError("There is no file at that path.")
    y = decode(path)
    sid = hashlib.sha256(y.tobytes()).hexdigest()[:10]
    d = home() / "songs" / sid
    with _lock(sid):
        d.mkdir(exist_ok=True)
        if not (d / "info.json").exists():
            sf.write(d / "mix.wav", y, SR, subtype="FLOAT")
            info = {"title": (title or path.stem)[:200], "duration": len(y) / SR,
                    "blind": bool(blind), "added": time.time()}
            write_atomic(d / "info.json", json.dumps(info).encode())
    return Song(sid)


def add_url(url, title=None, blind=False):
    fd, tmp = tempfile.mkstemp(suffix=".audio")
    os.close(fd)
    try:
        fetch.download(url, tmp)
        name = title or url.split("?")[0].rstrip("/").split("/")[-1] or "untitled"
        return add_file(tmp, name, blind)
    finally:
        os.unlink(tmp)


def all_songs():
    dirs = (home() / "songs").iterdir()
    songs = [Song(d.name) for d in dirs if (d / "info.json").exists()]
    return sorted(songs, key=lambda s: -s.info["added"])


def listening_copy(sid):
    """An mp3 of the whole song, for people to play in a browser."""
    song = Song(sid)
    path = song.dir / "listen.mp3"
    if not path.exists():
        write_atomic(path, encode_mp3(song.audio()))
    return path
