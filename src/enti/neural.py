"""Optional senses that use downloaded models: lyrics and word matching."""

import importlib.util
import os

import numpy as np

from .audio import SR, EarError, mono

has = lambda name: importlib.util.find_spec(name) is not None
_whisper = _clap = None


def lyrics(song, start, end, layer=None, language=None):
    global _whisper
    if not has("faster_whisper"):
        raise EarError("The lyrics sense is not installed on this ear. Install enti[lyrics].")
    from faster_whisper import WhisperModel
    from scipy.signal import resample_poly
    if _whisper is None:
        _whisper = WhisperModel(os.environ.get("ENTI_LYRICS_MODEL", "small"), compute_type="int8")
    start, end = song.span(start, end)
    y = mono(song.audio(start, end, layer or "mix"))
    y = resample_poly(y, 160, 441).astype(np.float32)
    segs, info = _whisper.transcribe(y, language=language, vad_filter=False)
    lines = [{"start": start + s.start, "end": start + s.end, "text": s.text.strip(),
              "confidence": float(np.exp(s.avg_logprob))} for s in segs]
    return {"language": info.language, "language_confidence": float(info.language_probability), "lines": lines}


def match_words(song, start, end, phrases):
    """Score how well each phrase fits the sound, using a model trained on audio with captions."""
    global _clap
    if not (has("transformers") and has("torch")):
        raise EarError("Word matching is not installed on this ear. Install enti[words].")
    import torch
    from scipy.signal import resample_poly
    from transformers import ClapModel, ClapProcessor
    if _clap is None:
        name = os.environ.get("ENTI_WORDS_MODEL", "laion/larger_clap_music")
        try:
            _clap = (ClapModel.from_pretrained(name).eval(), ClapProcessor.from_pretrained(name))
        except OSError as e:
            raise EarError(f"Could not load the word matching model: {str(e)[:200]}")
    model, proc = _clap
    start, end = song.span(start, end, longest=10)
    y = resample_poly(mono(song.audio(start, end)), 160, 147).astype(np.float32)
    text = proc.tokenizer(list(phrases), padding=True, return_tensors="pt")
    cut = "fusion" if model.config.audio_config.enable_fusion else "rand_trunc"
    feats = proc.feature_extractor(y, sampling_rate=48000, truncation=cut, return_tensors="pt")
    with torch.no_grad():
        scores = model(**text, **feats).logits_per_audio[0].softmax(-1).tolist()
    return sorted(zip(phrases, scores), key=lambda p: -p[1])
