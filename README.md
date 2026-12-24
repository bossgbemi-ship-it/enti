# Entị

**An ear any AI can plug into.**

The name folds together two words for ear: Yorùbá *etí* and Igbo *ntị*.

Most AI systems cannot hear. Entị gives them several ways to listen, and lets the AI choose which one to use, go back, zoom in and compare, the way a person does with a song.

| Way to hear | What the AI gets | Needs |
|---|---|---|
| `listen` | The song as a written score: tempo, key, sections, changes, bar by bar chords and texture | built in |
| `focus` | One thing up close: rhythm and pocket, harmony, melody, tone, transitions | built in |
| `look` | A picture of the sound | built in |
| `play` | Real audio of any clip or layer, for AIs that accept sound | built in |
| `compare` | Two moments side by side, such as mix against reference | built in |
| `feel` | What people said about moments that measure alike | your notes |
| `focus` on lyrics | Transcribed words with times | `enti[lyrics]` |
| vocal, drum, bass stems | True separation for every tool above | `enti[stems]` |
| `match_words` | Which phrases fit the sound best | `enti[words]` |
| `hear_direct` | Sound wired straight into an open language model | a trained implant |

`ways_to_hear` tells the AI what is switched on and when to use each one.

## Try it

You need Python 3.10 or newer and [ffmpeg](https://ffmpeg.org).

```bash
pip install .
enti listen song.mp3
```

## Plug an AI in

**On the same computer.** Add this to any app that takes local MCP connectors:

```json
{"mcpServers": {"enti": {"command": "enti", "args": ["mcp"]}}}
```

**Over the internet.** Works with AI apps that accept a custom connector address. Put it on any host that runs Docker, with at least 2 GB of memory and a disk mounted at `/data`:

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
- Beat one, chords, section letters and melody are estimates. Only major and minor chords are named.
- Songs without a steady tempo get weaker bar numbers and no pocket reading.
- Without `enti[stems]`, layers are rough splits. `centre` is not a clean vocal.
- The tests use synthetic songs with known answers. A first check on five real beats labelled with BPM and key got every tempo right. It named the key or its relative on four, and flagged the fifth as uncertain. That is a small sample.
- In dense mixes many chords are marked `?`, which means a weak guess.

## Settings

| Variable | Meaning | Default |
|---|---|---|
| `ENTI_HOME` | Where songs and notes live | `~/.enti` |
| `ENTI_KEY` | Secret for a networked ear, 20 characters or more | none |
| `ENTI_IMPLANT` | Folder of a trained implant | none |
| `ENTI_STEM_MODEL` | Demucs model | `htdemucs` |
| `ENTI_LYRICS_MODEL` | Whisper size | `small` |
| `ENTI_WORDS_MODEL` | CLAP model | `laion/larger_clap_music` |
| `ENTI_WORKERS` | Songs analysed at once | `2` |

Songs and notes never go into this repo. Back up `ENTI_HOME`. The optional models have their own licences, so check them before selling anything built on this.

## Test

```bash
pip install ".[test,implant]"
pytest
```
