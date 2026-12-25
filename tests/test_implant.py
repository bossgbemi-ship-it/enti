"""Can a language model really hear through the bridge?

A tiny language model learns to write a few answers as text, then gets frozen.
Only the bridge trains after that, so any right answer has to come from the sound.
"""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

import soundfile as sf  # noqa: E402
import synth  # noqa: E402

WORDS = ["deep", "high", "drums"]
ASK = "What is it?"


def clip(kind, rng):
    y = np.zeros(synth.SR * 3)
    if kind == "drums":
        for t in np.arange(rng.uniform(0, 0.3), 2.8, rng.uniform(0.35, 0.6)):
            synth.put(y, synth.kick(), t)
            synth.put(y, synth.noise(rng, 0.05, 90, True), t + 0.2, 0.3)
    else:
        for t in range(3):
            synth.put(y, synth.tone(rng.integers(*((33, 46) if kind == "deep" else (76, 90))), 0.95), t, 0.3)
    return np.repeat(y[:, None], 2, 1).astype(np.float32) * rng.uniform(0.3, 1)


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
    torch.manual_seed(0)
    vocab = {c: i for i, c in enumerate(["<eos>"] + sorted(pre_tokenizers.ByteLevel.alphabet()))}
    t = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    t.pre_tokenizer, t.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
    tok = PreTrainedTokenizerFast(tokenizer_object=t, eos_token="<eos>")
    llm = LlamaForCausalLM(LlamaConfig(vocab_size=len(vocab), hidden_size=96, intermediate_size=192, num_hidden_layers=2,
                                       num_attention_heads=4, max_position_embeddings=512, eos_token_id=0, bos_token_id=None, pad_token_id=0))
    opt = torch.optim.AdamW(llm.parameters(), 3e-3)
    # Text only: copy whichever word appears where the sound will later go.
    for step in range(400):
        w = WORDS[step % 3]
        head = tok(f"Sound: {w}\nQuestion: {ASK}\nAnswer:").input_ids
        tail = tok(f" {w}").input_ids + [0]
        loss = llm(input_ids=torch.tensor([head + tail]), labels=torch.tensor([[-100] * len(head) + tail])).loss
        opt.zero_grad(); loss.backward(); opt.step()
    path = tmp_path_factory.mktemp("llm")
    llm.save_pretrained(path); tok.save_pretrained(path)
    return path


def test_it_hears(tiny, tmp_path):
    from enti.implant import model as M
    from enti.implant.train import examine, fit, read
    rng = np.random.default_rng(1)
    (tmp_path / "clips").mkdir()
    for split, count in (("train", 20), ("test", 6)):
        rows = []
        for i in range(count):
            for w in WORDS:
                name = f"clips/{split}{i}{w}.wav"
                sf.write(tmp_path / name, clip(w, rng), synth.SR)
                rows.append({"audio": name, "question": ASK, "answer": w, "source": "person", "song": f"{split}{i}{w}"})
        (tmp_path / f"{split}.jsonl").write_text("\n".join(map(json.dumps, rows)))
    torch.manual_seed(0)
    import random
    random.seed(0)
    m = M.make(tiny, "small")
    before = {k: v.clone() for k, v in m.llm.state_dict().items()}
    held = read(tmp_path, "test")
    fit(m, read(tmp_path, "train"), steps=300, batch=6, lr=3e-4, log=None)  # faster rates got stuck on 5 of 14 language models
    assert all(torch.equal(v, before[k]) for k, v in m.llm.state_dict().items()), "the language model must stay frozen"

    M.save(m, tmp_path / "implant", tiny, "small")
    heard = [M.ask(str(tmp_path / "implant"), clip(w, rng), ASK) for w in WORDS for _ in range(6)]
    score = np.mean([h == w for h, w in zip(heard, [w for w in WORDS for _ in range(6)])])
    right, wrong = examine(m, held)
    print(f"\nnew clips named correctly: {score:.0%}   loss with right sound {right:.3f}, wrong sound {wrong:.3f}")
    assert score >= 0.85 and right < wrong / 2


def test_export(shelf, tmp_path):
    from enti import feel
    from enti.implant.data import export
    feel.teach(shelf["clean"], 12, 18, "want to dance", "test")
    print(export(tmp_path))
    rows = [json.loads(x) for f in ("train", "test") for x in (tmp_path / f"{f}.jsonl").read_text().splitlines()]
    assert any(r["answer"] == "want to dance" and r["source"] == "person" for r in rows)
    assert all((tmp_path / r["audio"]).exists() for r in rows)


def test_clap_encoder_fits(monkeypatch):
    """The pretrained encoder's wiring, with random weights so nothing is downloaded."""
    from transformers import ClapAudioConfig, ClapAudioModel, ClapFeatureExtractor
    import transformers
    from enti.implant import model as M
    monkeypatch.setattr(transformers.AutoFeatureExtractor, "from_pretrained", lambda n: ClapFeatureExtractor())
    monkeypatch.setattr(ClapAudioModel, "from_pretrained", lambda n: ClapAudioModel(ClapAudioConfig()))
    e = M.ClapEncoder("x")
    h = e(torch.randn(2, 480000) * 0.1)
    assert h.shape[0] == 2 and h.shape[2] == e.dim
    assert M.Bridge(e.dim, 64)(h).shape == (2, 16, 64)


def test_real_stems(shelf):
    """The real splitter on a song built from known parts: kicks must land in drums, and it must all add back up."""
    from enti import layers
    s = shelf["fast"]
    if not all(models_ready()):
        pytest.skip("stem models not downloaded")
    y = s.audio(8, 20)
    parts = layers.split(y)
    assert np.abs(sum(parts.values()) - y).max() < 1e-4
    power = {k: float((v ** 2).mean()) for k, v in parts.items()}
    assert power["vocals"] < 0.05 * max(power.values())
    assert power["drums"] > 0.1 * max(power.values())


def models_ready():
    from enti import models
    return [models.ready(n) for n in ("drums", "bass", "vocals")]
