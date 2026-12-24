"""Getting sound in and out. Everything becomes 44.1 kHz stereo float."""

import subprocess

import numpy as np

SR = 44100
MAX_SECONDS = 15 * 60


class EarError(Exception):
    """A problem worth explaining to whoever is listening."""


def decode(path):
    cmd = [
        "ffmpeg", "-nostdin", "-v", "error",
        "-protocol_whitelist", "file,pipe",
        "-i", f"file:{path}", "-vn", "-t", str(MAX_SECONDS),
        "-ac", "2", "-ar", str(SR), "-f", "f32le", "-",
    ]
    try:
        out = subprocess.run(cmd, capture_output=True, timeout=300)
    except FileNotFoundError:
        raise EarError("ffmpeg is not installed. Install it and try again.")
    except subprocess.TimeoutExpired:
        raise EarError("That file took too long to decode.")
    y = np.frombuffer(out.stdout, dtype=np.float32).reshape(-1, 2)
    if out.returncode or len(y) < SR // 2:
        raise EarError("Could not read audio from that file (or it is under half a second).")
    return np.nan_to_num(y)


def encode_mp3(y):
    """Stereo float array to mp3 bytes, scaled down only if it would clip."""
    peak = float(np.abs(y).max()) if len(y) else 0
    if peak > 1:
        y = y / peak
    cmd = [
        "ffmpeg", "-nostdin", "-v", "error", "-f", "f32le", "-ar", str(SR), "-ac", "2",
        "-i", "pipe:0", "-b:a", "128k", "-f", "mp3", "pipe:1",
    ]
    out = subprocess.run(cmd, input=y.astype(np.float32).tobytes(), capture_output=True, timeout=120)
    if out.returncode:
        raise EarError("Could not encode the clip.")
    return out.stdout


def mono(y):
    return y.mean(axis=1)


def db(x, floor=-90.0):
    return float(max(floor, 20 * np.log10(max(float(x), 1e-9))))


def clock(t):
    t = round(max(0.0, float(t)), 1)
    return f"{int(t // 60)}:{t % 60:04.1f}"
