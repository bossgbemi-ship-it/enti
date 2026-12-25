"""The implant: sound goes through an encoder and a small bridge straight into a language model.

encoder  hears the clip and turns it into a stream of vectors (frozen when it is a pretrained one)
bridge   learns to turn that stream into a few "sound words" the language model can take in
model    any open Hugging Face causal language model, left frozen
"""

import json
from pathlib import Path

import numpy as np
import torch
from scipy.signal import resample_poly
from torch import nn

WINDOW = 10
SOUND = "<<SOUND>>"


class SmallEncoder(nn.Module):
    """Starts from nothing and trains with the bridge. Needs no download."""

    rate, dim = 16000, 128

    def __init__(self):
        super().__init__()
        import librosa
        mel = librosa.filters.mel(sr=self.rate, n_fft=1024, n_mels=80, fmin=30)
        self.register_buffer("mel", torch.tensor(mel, dtype=torch.float32))
        self.register_buffer("win", torch.hann_window(1024))
        self.net = nn.Sequential(nn.Conv1d(80, 128, 5, 2, 2), nn.GELU(), nn.Conv1d(128, 128, 5, 4, 2), nn.GELU())
        layer = nn.TransformerEncoderLayer(128, 4, 256, dropout=0.0, batch_first=True, norm_first=True)
        self.mix = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)

    def forward(self, wave):
        spec = torch.stft(wave, 1024, 320, window=self.win, return_complex=True).abs() ** 2
        x = torch.log10(self.mel @ spec + 1e-6) / 3 + 1
        return self.mix(self.net(x).transpose(1, 2))


class ClapEncoder(nn.Module):
    """A pretrained music listener from Hugging Face, kept frozen."""

    rate = 48000

    def __init__(self, name):
        super().__init__()
        from transformers import AutoFeatureExtractor, ClapAudioModel
        self.prep = AutoFeatureExtractor.from_pretrained(name)
        self.body = ClapAudioModel.from_pretrained(name).requires_grad_(False)
        self.dim = self.body.config.hidden_size
        self.cut = "fusion" if self.body.config.enable_fusion else "rand_trunc"

    def forward(self, wave):
        f = self.prep(list(wave.cpu().numpy()), sampling_rate=self.rate, truncation=self.cut, return_tensors="pt").to(wave.device)
        with torch.no_grad():
            h = self.body(**f).last_hidden_state
        return h.flatten(2).transpose(1, 2)


def make_encoder(name):
    return SmallEncoder() if name == "small" else ClapEncoder(name)


class Bridge(nn.Module):
    def __init__(self, dim_in, dim_out, tokens=16, width=512, depth=2):
        super().__init__()
        self.ask = nn.Parameter(torch.randn(tokens, width) * 0.02)
        self.enter = nn.Sequential(nn.LayerNorm(dim_in), nn.Linear(dim_in, width))
        self.layers = nn.ModuleList(nn.ModuleDict({
            "q": nn.LayerNorm(width), "look": nn.MultiheadAttention(width, 8, batch_first=True),
            "n": nn.LayerNorm(width), "ff": nn.Sequential(nn.Linear(width, width * 2), nn.GELU(), nn.Linear(width * 2, width)),
        }) for _ in range(depth))
        self.leave = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, dim_out), nn.LayerNorm(dim_out))
        self.gain = nn.Parameter(torch.tensor(1.0))

    def forward(self, h):
        x = self.enter(h)
        q = self.ask.expand(len(x), -1, -1)
        for m in self.layers:
            q = q + m["look"](m["q"](q), x, x, need_weights=False)[0]
            q = q + m["ff"](m["n"](q))
        return self.leave(q) * self.gain


def moment(seconds, width):
    """A fixed pattern for each point in time, so the model knows when it is, not just what it hears."""
    t = torch.as_tensor(seconds, dtype=torch.float32)[:, None]
    f = torch.exp(torch.arange(0, width, 2) / width * -np.log(3600.0))[None]
    return torch.cat([torch.sin(t * f), torch.cos(t * f)], dim=1)[:, :width]


class Implant(nn.Module):
    def __init__(self, llm, tok, encoder, bridge):
        super().__init__()
        self.llm, self.tok, self.encoder, self.bridge = llm.requires_grad_(False), tok, encoder, bridge
        # Sound words should arrive at the same volume as real words.
        self.scale = float(llm.get_input_embeddings().weight.detach().float().std())

    def train(self, mode=True):
        super().train(mode)
        self.llm.eval()
        if not isinstance(self.encoder, SmallEncoder):
            self.encoder.eval()
        return self

    def parts(self):
        """Only what is trained gets saved."""
        out = {f"bridge.{k}": v for k, v in self.bridge.state_dict().items()}
        if isinstance(self.encoder, SmallEncoder):
            out |= {f"encoder.{k}": v for k, v in self.encoder.state_dict().items()}
        return out

    def windows(self, y44):
        """Stereo or mono 44.1 kHz audio to 10 second windows at the encoder's rate."""
        y = np.asarray(y44, np.float32)
        y = y.mean(axis=1) if y.ndim == 2 else y
        g = np.gcd(self.encoder.rate, 44100)
        y = resample_poly(y, self.encoder.rate // g, 44100 // g).astype(np.float32)
        n = WINDOW * self.encoder.rate
        count = max(1, int(np.ceil(len(y) / n - 0.05)))
        y = np.pad(y, (0, max(0, count * n - len(y))))[:count * n]
        return torch.from_numpy(y.reshape(count, n))

    def sound_words(self, clips):
        dev = next(self.bridge.parameters()).device
        w = [self.windows(c) for c in clips]
        out = self.bridge(self.encoder(torch.cat(w).to(dev)))
        when = np.concatenate([np.arange(len(x)) * WINDOW for x in w])
        out = (out + 0.1 * moment(when, out.shape[-1]).to(out)[:, None]) * self.scale
        return [p.flatten(0, 1) for p in out.split([len(x) for x in w])]

    def prompt(self, question):
        q = question.replace(SOUND, "")
        if getattr(self.tok, "chat_template", None):
            text = self.tok.apply_chat_template([{"role": "user", "content": f"{SOUND}\n{q}"}],
                                                tokenize=False, add_generation_prompt=True, enable_thinking=False)
        else:
            text = f"Sound: {SOUND}\nQuestion: {q}\nAnswer:"
        a, b = text.split(SOUND)
        ids = lambda t: self.tok(t, add_special_tokens=False, return_tensors="pt").input_ids[0].long()
        return ids(a), ids(b)

    def assemble(self, sound, question, answer=None):
        emb = self.llm.get_input_embeddings()
        dev = emb.weight.device
        a, b = self.prompt(question)
        tail = torch.empty(0, dtype=torch.long)
        if answer is not None:
            tail = torch.tensor(self.tok(" " + answer, add_special_tokens=False).input_ids + [self.tok.eos_token_id])
        parts = [emb(a.to(dev)), sound.to(emb.weight.dtype), emb(b.to(dev)), emb(tail.to(dev))]
        labels = torch.cat([torch.full((len(a) + len(sound) + len(b),), -100), tail]).to(dev)
        return torch.cat(parts), labels

    def forward(self, clips, questions, answers):
        rows = [self.assemble(*r) for r in zip(self.sound_words(clips), questions, answers)]
        x = nn.utils.rnn.pad_sequence([r[0] for r in rows], batch_first=True)
        y = nn.utils.rnn.pad_sequence([r[1] for r in rows], batch_first=True, padding_value=-100)
        mask = nn.utils.rnn.pad_sequence([torch.ones_like(r[1]) for r in rows], batch_first=True)
        return self.llm(inputs_embeds=x, attention_mask=mask, labels=y).loss

    @torch.no_grad()
    def answer(self, clip, question, limit=120):
        self.eval()
        x, _ = self.assemble(self.sound_words([clip])[0], question)
        x = x[None]
        out = self.llm.generate(inputs_embeds=x, attention_mask=torch.ones(x.shape[:2], device=x.device),
                                max_new_tokens=limit, do_sample=False, pad_token_id=self.tok.eos_token_id,
                                eos_token_id=self.tok.eos_token_id)
        return self.tok.decode(out[0], skip_special_tokens=True).strip()


def make(llm_name, encoder_name):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    gpu = torch.cuda.is_available()
    dtype = torch.float32
    if gpu:
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    llm = AutoModelForCausalLM.from_pretrained(llm_name, dtype=dtype)
    tok = AutoTokenizer.from_pretrained(llm_name)
    enc = make_encoder(encoder_name)
    m = Implant(llm, tok, enc, Bridge(enc.dim, llm.get_input_embeddings().embedding_dim))
    return m.to("cuda" if gpu else "cpu")


def save(model, folder, llm_name, encoder_name):
    from safetensors.torch import save_file
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    save_file({k: v.detach().cpu().contiguous() for k, v in model.parts().items()}, folder / "implant.safetensors")
    (folder / "implant.json").write_text(json.dumps({"llm": str(llm_name), "encoder": encoder_name}, indent=2))


def load(folder):
    from safetensors.torch import load_file
    folder = Path(folder)
    cfg = json.loads((folder / "implant.json").read_text())
    m = make(cfg["llm"], cfg["encoder"])
    state = load_file(folder / "implant.safetensors")
    pick = lambda p: {k[len(p):]: v for k, v in state.items() if k.startswith(p)}
    m.bridge.load_state_dict(pick("bridge."))
    if cfg["encoder"] == "small":
        m.encoder.load_state_dict(pick("encoder."))
    return m.eval()


_loaded = {}


def ask(folder, clip, question):
    if folder not in _loaded:
        _loaded[folder] = load(folder)
    return _loaded[folder].answer(clip, question)
