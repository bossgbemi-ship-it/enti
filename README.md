# Entị

**An ear any AI can plug into.**

The name folds together two words for ear: Yorùbá *etí* and Igbo *ntị*.

Most AI systems cannot hear. Entị gives them several ways to listen, and lets the AI choose which one to use, go back, zoom in and compare, the way a person does with a song.

| Way to hear | What the AI gets | Needs |
|---|---|---|
| `listen` | The song as a written score: tempo, key, sections, changes, chords bar by bar | built in |
| `split` | True vocals, drums, bass and other. Everything else gets sharper after this | built in |
| `focus` | One thing up close: groove and pocket, harmony, notes, tone, transitions, instruments | built in |
| `balance` | Whether anything overwhelms the mix, judged against music you love | built in |
| `learn_target` | A new mix target from any songs you choose | built in |
| `check` | A test of the AI's own description before it says it to you | built in |
| `look` | A picture of the sound | built in |
| `play` | Real audio of any clip or layer, for AIs that accept sound | built in |
| `compare` | Two moments side by side, such as mix against reference | built in |
| `feel` | What people said about moments that measure alike | your notes |
| `focus` on lyrics | Transcribed words with times | `enti[lyrics]` |
| `match_words` | Which phrases fit the sound best | `enti[words]` |
| `hear_direct` | Sound wired straight into an open language model | a trained implant |

`ways_to_hear` tells the AI what is switched on and when to use each one.

## Try it

You need Python 3.10 or newer and [ffmpeg](https://ffmpeg.org).

```bash
pip install .
enti listen song.mp3
```

The first listen downloads a beat tracker (83 MB). The first split downloads three stem models (81 MB). Run `enti models` to fetch them all up front. Splitting takes a little longer than the song itself on a two core machine, once per song.

Why it is built this way: [docs/WHY.md](docs/WHY.md).

## Plug an AI in

**On the same computer.** Add this to any app that takes local MCP connectors:

```json
{"mcpServers": {"enti": {"command": "enti", "args": ["mcp"]}}}
```

**Over the internet.** Works with AI apps that accept a custom connector address. Put it on any host that runs Docker, with a disk mounted at `/data`. Listening fits in 2 GB of memory. Splitting peaks above 3 GB, so choose 4 GB if you want stems:

```bash
enti key                      # makes a secret, keep it safe
docker build -t enti .
docker run -p 8000:8000 -e ENTI_KEY=your-secret -v enti-data:/data enti
```

| Address | For |
|---|---|
| `https://your-host/k/YOUR_KEY/` | You: add songs and teach feeling |
| `https://your-host/k/YOUR_KEY/mcp` | Any AI that speaks MCP |
| `https://your-host/k/YOUR_KEY/openapi.json` | AIs and code that use a plain web API |

The key is part of the address, so treat the whole address like a password. Apps that can send headers should use `Authorization: Bearer YOUR_KEY` instead. Always run it behind https. `render.yaml` is a starting point for Render. Static hosts such as Netlify cannot run it.

## Teach it to feel

Measurements cannot say why a drop gives you chills. Open the page, play a song, press **I felt something**, and say it in your own words. Each note is stored with a fingerprint of that moment, so when an AI meets a similar sound it can find what people felt.

Only people should teach it. If AIs save their own guesses, the ear learns to hear like a machine.

## The implant

The same notes become training data for a model that takes sound in directly. See [docs/IMPLANT.md](docs/IMPLANT.md).

## What it gets wrong

- Tempo can come out at half or double. The other options are always listed.
- Chords, section letters and instrument names are estimates. `?` marks a weak chord.
- Keys: on 17 beats labelled by the person who made them, 14 matched exactly once some were split, up from 8 in version 0.2. Some of those labels were targets given to a beat generator, not confirmed keys, so treat this as a guide.
- It names real instruments better than synth copies. A horn line may be called trumpet or saxophone.
- Stems are good, not perfect. A saxophone can leak into vocals.
- The models learned mostly from Western music. Expect more mistakes on rhythms and tunings they never met.

## Settings

| Variable | Meaning | Default |
|---|---|---|
| `ENTI_HOME` | Where songs and notes live | `~/.enti` |
| `ENTI_KEY` | Secret for a networked ear, 20 characters or more | none |
| `ENTI_IMPLANT` | Folder of a trained implant | none |
| `ENTI_MODELS` | Where big models are kept | inside `ENTI_HOME` |
| `ENTI_OFFLINE` | Set to 1 to forbid model downloads | off |
| `ENTI_LYRICS_MODEL` | Whisper size | `small` |
| `ENTI_WORDS_MODEL` | CLAP model | `laion/larger_clap_music` |
| `ENTI_WORKERS` | Songs analysed at once | `2` |

Songs and notes never go into this repo. Back up `ENTI_HOME`. Credits and licences for the built in models are in [THIRD_PARTY.md](THIRD_PARTY.md). The optional models have their own terms, so check them before selling anything built on this.

## Test

```bash
pip install ".[test,implant]"
pytest
```

## Licence

MIT for the code in this repo. The bundled and downloaded models keep their own licences, listed in [THIRD_PARTY.md](THIRD_PARTY.md).

Made by [Joseph Adewumi](https://madebyjoseph.com)
