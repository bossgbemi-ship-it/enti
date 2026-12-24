"""Turn the shelf into question and answer pairs about sound."""

import json
import re
from pathlib import Path

import soundfile as sf

from .. import feel, form, harmony, library, rhythm, tone
from ..audio import SR, EarError

FEEL_ASK = "How does this moment feel?"


def export(folder, clip=10):
    """Feel notes become the lessons that matter. Measurements add easy practice.

    Whole songs are held out for testing, so a good score means it learned to hear, not to memorise.
    """
    folder = Path(folder)
    (folder / "clips").mkdir(parents=True, exist_ok=True)
    rows = {"train": [], "test": []}
    everything = feel.notes()
    for s in library.all_songs():
        split = "test" if int(s.id[:4], 16) % 10 == 0 else "train"
        todo = [(n["start"], min(n["end"], n["start"] + 30), FEEL_ASK, n["words"], "person")
                for n in everything if n["song"] == s.id]
        r, h = rhythm.analyse(s), harmony.analyse(s)
        for x in form.analyse(s)["sections"]:
            a, b = x["start"], min(x["end"], x["start"] + clip)
            if b - a < 3:
                continue
            todo.append((a, b, "Describe the sound.", ", ".join(tone.words(tone.measure(s.audio(a, b)))) + ".", "measured"))
            if r["tempo"] and r["steady"]:
                todo.append((a, b, "What is the tempo?", f"About {r['tempo']:.0f} BPM.", "measured"))
            if h["key"] and h["key_margin"] > 0.06:
                todo.append((a, b, "What key is it in?", f"{h['key']}.", "measured"))
        for a, b, ask, answer, source in todo:
            name = f"clips/{s.id}-{a:.2f}-{b:.2f}.wav"
            if not re.fullmatch(r"clips/[\w.-]+", name):
                raise EarError("Bad clip name.")
            if not (folder / name).exists():
                sf.write(folder / name, s.audio(a, b), SR)
            rows[split].append({"audio": name, "question": ask, "answer": answer, "source": source, "song": s.id})
    for split, items in rows.items():
        (folder / f"{split}.jsonl").write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items))
    people = sum(i["source"] == "person" for i in rows["train"] + rows["test"])
    return f"{len(rows['train'])} training and {len(rows['test'])} test pairs, {people} of them from people."
