"""Weight, brightness, loudness and space."""

import librosa
import numpy as np
import pyloudnorm
from scipy.signal import resample_poly

from .audio import SR, db

BANDS = {"sub": (20, 60), "bass": (60, 150), "low mid": (150, 500), "mid": (500, 2000),
         "presence": (2000, 6000), "air": (6000, 16000)}


def measure(y):
    """Numbers for any stretch of stereo audio."""
    m = y.mean(axis=1)
    s = (y[:, 0] - y[:, 1]) / 2
    n = min(8192, max(1024, 2 ** int(np.log2(len(m)))))
    f = np.fft.rfftfreq(n, 1 / SR)
    spec = lambda x: (np.abs(librosa.stft(x, n_fft=n, hop_length=n // 2)) ** 2).mean(axis=1)
    pm, ps = spec(m), spec(s)
    total = (pm + ps).sum() + 1e-12
    balance, width = {}, {}
    for name, (lo, hi) in BANDS.items():
        k = (f >= lo) & (f < hi)
        balance[name] = round(float(10 * np.log10(max((pm[k] + ps[k]).sum() / total, 1e-9))), 1)
        width[name] = round(float(ps[k].sum() / ((pm[k] + ps[k]).sum() + 1e-12)), 2)
    rms = float(np.sqrt((y ** 2).mean()))
    peak = float(np.abs(y).max())
    left, right = y[:, 0], y[:, 1]
    corr = float((left * right).sum() / (np.sqrt((left ** 2).sum() * (right ** 2).sum()) + 1e-12))
    out = {"level_db": round(db(rms), 1), "peak_db": round(db(peak), 1),
           "punch_db": round(db(peak) - db(rms), 1),
           "brightness_hz": round(float((f * pm).sum() / (pm.sum() + 1e-12))),
           "balance_db": balance, "side_share": width, "left_right_match": round(corr, 2)}
    return out


def full(y):
    out = measure(y)
    if len(y) >= SR * 0.5:
        lufs = pyloudnorm.Meter(SR).integrated_loudness(y.astype(np.float64))
        out["lufs"] = round(float(lufs), 1) if np.isfinite(lufs) else None
    k = int(np.abs(y).max(axis=1).argmax())
    # True peak needs oversampling. Checking the loudest regions is enough.
    hot = y[max(0, k - SR):k + SR]
    out["true_peak_db"] = round(max(out["peak_db"], db(np.abs(resample_poly(hot, 4, 1, axis=0)).max())), 1)
    return out


def words(m):
    """Plain description of the measurements. Thresholds are rules of thumb."""
    if m["level_db"] < -60:
        return ["near silence"]
    b, w = m["balance_db"], []
    if b["sub"] > -5:
        w.append("sub heavy")
    elif max(b["sub"], b["bass"]) < -14:
        w.append("thin, little low end")
    if b["low mid"] > -4:
        w.append("crowded in the low mids")
    air = m["brightness_hz"]
    w.append("dark" if air < 500 else "warm" if air < 1300 else "bright" if air > 2800 else "balanced on top")
    if m["left_right_match"] < 0:
        w.append("out of phase, may vanish in mono")
    elif m["left_right_match"] > 0.98:
        w.append("close to mono")
    elif m["left_right_match"] < 0.6:
        w.append("wide")
    w.append("squashed" if m["punch_db"] < 8 else "very dynamic" if m["punch_db"] > 18 else "punchy")
    return w
