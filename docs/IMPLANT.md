# The implant

`listen` turns sound into writing. The implant skips the writing: sound goes into the language model as vectors, beside its words.

```
song -> encoder (hears) -> bridge (translates) -> open language model (answers)
          frozen              trained                   frozen
```

It only works with open models you can download. Nobody outside the company can fit one to Claude, ChatGPT or Gemini.

## Make one

1. Add songs and teach feelings on the page. Notes from people are drawn as often as measurements during training, even when there are far fewer of them.
2. Build the lessons: `enti export lessons`
3. On a machine with a graphics card:

```bash
pip install ".[implant]"
enti train --data lessons --out my-implant --llm Qwen/Qwen3-4B
```

4. Switch it on: `ENTI_IMPLANT=my-implant enti serve`. The AI will now see `hear_direct` as ON.

`--encoder small` trains a tiny listener from nothing. It is there for tests. Use the default for music.

## A ready made one

NVIDIA's Music Flamingo is an open model that already takes music in directly. It needs a strong graphics card and its licence covers non-commercial research only, so Entị does not include it. It is worth trying beside your own.

## Is it really hearing?

A model can sound convincing while ignoring the audio. So after training, Entị tests songs it never heard twice: once with the right sound and once with the wrong one. If swapping the sound makes no difference, it is guessing.

`tests/test_implant.py` proves the wiring at toy scale: a tiny frozen language model learns to name three kinds of sound it was never trained on, through the bridge alone. At a fast learning rate (0.001) the bridge got stuck on 5 of 14 toy language models. At the default rate (0.0003) all five of those learned, so do not raise it to save time. That shows the path works. It does not show that it understands records.

## How much data

Twenty songs is enough to see the test run. Understanding music needs far more: think thousands of clips and as many honest notes as you can gather, from many listeners. Only train on music you have the right to use.
