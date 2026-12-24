"""Pull a song apart. Real stems if Demucs is installed, a rough split if not."""

import importlib.util
import os
import tempfile

import numpy as np
import soundfile as sf

from . import __version__
from .audio import SR, EarError

STEMS = ("vocals", "drums", "bass", "other")
ROUGH = ("hits", "tones", "lows", "centre", "sides")


def has_demucs():
    return importlib.util.find_spec("demucs") is not None


def available():
    return ("mix",) + ROUGH + (STEMS if has_demucs() else ())


def layer_path(song, layer):
    if layer not in available():
        extra = " Install enti[stems] for vocals, drums, bass and other." if layer in STEMS else ""
        raise EarError(f"No layer called {layer}. Choose from: {', '.join(available())}.{extra}")
    path = song.dir / f"{layer}-{__version__}.wav"
    if not path.exists():
        from .library import _lock
        with _lock((song.id, "layers")):
            if not path.exists():
                made = _demucs(song) if layer in STEMS else {layer: _rough(song.audio(), layer)}
                for name, y in made.items():
                    fd, tmp = tempfile.mkstemp(dir=song.dir, suffix=".wav")
                    os.close(fd)
                    sf.write(tmp, y, SR, subtype="FLOAT")
                    os.replace(tmp, song.dir / f"{name}-{__version__}.wav")
    return path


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
    split = librosa.effects.percussive if layer == "hits" else librosa.effects.harmonic
    return np.stack([split(y[:, c], margin=2.0) for c in (0, 1)], axis=1).astype(np.float32)


_model = None


def _demucs(song):
    global _model
    import torch
    from demucs.apply import apply_model
    if _model is None:
        from demucs.pretrained import get_model
        _model = get_model(os.environ.get("ENTI_STEM_MODEL", "htdemucs")).eval()
    wav = torch.from_numpy(song.audio().T.copy())
    ref = wav.mean(0)
    mean, std = ref.mean(), ref.std() + 1e-8
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with torch.no_grad():
        out = apply_model(_model, ((wav - mean) / std)[None], device=device, split=True, overlap=0.25)[0]
    out = (out * std + mean).cpu().numpy()
    return {n: out[i].T for i, n in enumerate(_model.sources) if n in STEMS}
