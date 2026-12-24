"""Train the bridge. The language model itself never changes."""

import json
import random
from pathlib import Path

import soundfile as sf
import torch

from ..audio import SR, EarError
from . import model as M


def read(folder, split):
    path = Path(folder) / f"{split}.jsonl"
    rows = [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
    for r in rows:
        clip = (Path(folder) / r["audio"]).resolve()
        if Path(folder).resolve() not in clip.parents:
            raise EarError("A clip path points outside the data folder.")
        r["path"] = clip
    return rows


def sound(row):
    y, sr = sf.read(row["path"], dtype="float32", always_2d=True)
    if sr != SR:
        raise EarError("Training clips must be 44.1 kHz.")
    return y


def fit(model, rows, steps, batch, lr, log=print):
    # Notes from people are rare and matter most, so draw them as often as measurements.
    people = [r for r in rows if r["source"] == "person"]
    measured = [r for r in rows if r["source"] != "person"]
    pools = [p for p in (people, measured) if p]
    if not pools:
        raise EarError("There is no training data in that folder.")
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    warm = max(1, min(100, steps // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min(1, (i + 1) / warm) * max(0.05, 1 - i / steps))
    model.train()
    history = []
    for step in range(steps):
        pick = [random.choice(random.choice(pools)) for _ in range(batch)]
        loss = model([sound(r) for r in pick], [r["question"] for r in pick], [r["answer"] for r in pick])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        history.append(float(loss.detach()))
        if log and (step % 25 == 0 or step == steps - 1):
            log(f"step {step:>5}  loss {sum(history[-25:]) / len(history[-25:]):.3f}")
    return history


@torch.no_grad()
def examine(model, rows):
    """Loss with the right sound against loss with the wrong sound.

    If swapping the sound makes no difference, the implant is guessing from the question and hears nothing.
    """
    model.eval()
    right = wrong = 0.0
    for i, r in enumerate(rows):
        other = next((q for q in rows[i + 1:] + rows[:i] if q["song"] != r["song"]), r)
        right += float(model([sound(r)], [r["question"]], [r["answer"]]))
        wrong += float(model([sound(other)], [r["question"]], [r["answer"]]))
    return right / len(rows), wrong / len(rows)


def train(data, out, llm, encoder, steps, batch, lr):
    rows, held = read(data, "train"), read(data, "test")
    m = M.make(llm, encoder)
    n = sum(p.numel() for p in m.parameters() if p.requires_grad)
    print(f"{len(rows)} pairs, training {n / 1e6:.1f} million weights, language model frozen")
    fit(m, rows, steps, batch, lr)
    M.save(m, out, llm, encoder)
    print(f"Saved to {out}. Use it with ENTI_IMPLANT={out}")
    if len({r["song"] for r in held}) > 1:
        right, wrong = examine(m, held[:100])
        print(f"Songs it never heard: loss {right:.3f} with the right sound, {wrong:.3f} with the wrong sound.")
        print("It is hearing." if right < wrong * 0.97 else "It is not hearing yet. Add more songs and notes.")
    else:
        print("Not enough held out songs to test hearing. Add at least 20 songs.")
