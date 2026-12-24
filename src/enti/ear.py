"""Every way to hear, as plain functions. The connector, web API and command line all call these.

Each returns text for the AI to read, except look (PNG bytes) and play (MP3 bytes).
"""

import os

import numpy as np

from . import feel, form, harmony, layers, library, neural, rhythm, tone
from .audio import EarError, clock, encode_mp3

BANDS = tuple(tone.BANDS)
SURE = 0.75


def ways_to_hear():
    """Start here. Lists every way this ear can listen, what each is good for, and what is switched on."""
    on = lambda ok, how: "ON " if ok else f"OFF (needs {how})"
    implant = bool(os.environ.get("ENTI_IMPLANT"))
    return f"""Choose whichever fits the question. You can mix them and go back as often as you like.

listen       ON   The whole song or a stretch as a written score: tempo, key, sections, changes, bar by bar chords and texture. Start with this.
focus        ON   One thing up close: rhythm, harmony, melody, tone, transitions. Best on a short stretch.
             {on(neural.has("faster_whisper"), "enti[lyrics]")} focus on lyrics
look         ON   A picture of the sound. Good if you can see images: builds, gaps, filter sweeps, crowded mixes.
play         ON   The real audio of a short clip, whole or one layer, at any speed. Only useful if you accept audio input.
compare      ON   Two moments side by side, from the same song or different songs.
feel         ON   What people said about moments that measure like this one ({len(feel.notes())} notes taught so far).
match_words  {on(neural.has("transformers") and neural.has("torch"), "enti[words]")} Which of your own phrases fits the sound best.
hear_direct  {on(implant, "a trained implant, see docs/IMPLANT.md")} Ask a model that has the sound wired straight in.

Layers you can isolate: {", ".join(layers.available())}
{"" if layers.has_demucs() else "These layers are rough splits, not true stems. centre is everything in the middle, not a clean vocal."}

How to listen well:
1. add_song or songs, then listen to the whole thing once.
2. Pick the moments that matter and focus, look or compare there.
3. Check feel before describing emotion. If it has nothing close, say the emotion is your reading, not a measurement.
4. Tempo can be counted at half or double. Beat one, chords and section labels are estimates.
"""


def add_song(source, title=None, blind=False):
    """Put a song on the shelf from an https link (Drive and Dropbox share links work) or a file on the ear's machine. blind=True hides the title so you can be tested fairly."""
    if str(source).startswith(("http://", "https://")):
        s = library.add_url(source, title, blind)
    elif os.environ.get("ENTI_HOSTED"):
        raise EarError("This ear is hosted, so it takes https links or uploads from its web page, not file paths.")
    else:
        s = library.add_file(source, title, blind)
    return f"Added. id: {s.id}  title: {s.title}  length: {clock(s.duration)}"


def songs():
    """List the songs on the shelf with their ids."""
    rows = [f"{s.id}  {clock(s.duration)}  {s.title}" for s in library.all_songs()]
    return "\n".join(rows) or "The shelf is empty. Use add_song."


def _bars(song):
    def make():
        edges = form.analyse(song)["edges"]
        rows = []
        for a, b in zip(edges[:-1], edges[1:]):
            m = tone.measure(song.audio(a, b))
            rows.append([m["level_db"] + v for v in m["balance_db"].values()])
        return rows
    return song.cached("bars", make)


def _key(h):
    if not h.get("key"):
        return "no clear key"
    root, mode = h["key"].split()
    i = harmony.NAMES.index(root)
    twin = f"{harmony.NAMES[(i + 9) % 12]} minor" if mode == "major" else f"{harmony.NAMES[(i + 3) % 12]} major"
    sure = "" if h["key_margin"] > 0.06 else f", not certain, {h['key_runner_up']} is close"
    return f"{h['key']} (same notes as {twin}{sure})"


def _chords_in(h, a, b):
    out = [_sure(c) for c in h["chords"] if min(c["end"], b) - max(c["start"], a) > 0.25 * min(b - a, 2)]
    return " ".join(out) or "none"


def listen(song, start=0, end=None):
    """Read a song as a score: tempo, key, sections, changes, then bar by bar. Leave start and end empty for the whole song, or zoom into seconds."""
    s = library.Song(song)
    start, end = s.span(start, end)
    r, h, f = rhythm.analyse(s), harmony.analyse(s), form.analyse(s)
    whole = s.cached("tone", lambda: tone.full(s.audio()))
    out = [f"{s.title}  id {s.id}  length {clock(s.duration)}"]
    if r["tempo"]:
        halves = " or ".join(f"{x:.0f}" for x in r["alternatives"]) if r.get("alternatives") else ""
        out.append(f"tempo {r['tempo']:.1f} BPM" + (f" (could be counted at {halves})" if halves else "")
                   + ("" if r["steady"] else ", NOT steady: treat bar numbers loosely"))
    else:
        out.append("no pulse found")
    out.append(f"key {_key(h)}")
    lufs = whole.get("lufs")
    out.append(f"sound {', '.join(tone.words(whole))}; {'loudness ' + str(lufs) + ' LUFS, ' if lufs is not None else ''}true peak {whole['true_peak_db']} dB")
    out.append("\nSECTIONS (same letter = similar sound, level is dB below the loudest bar)")
    for x in f["sections"]:
        if x["end"] > start and x["start"] < end:
            y = s.audio(x["start"], x["end"])
            out.append(f"{x['label']}  {clock(x['start'])} to {clock(x['end'])}  {x['bars']} bars  "
                       f"-{x['below_loudest_db']} dB  {', '.join(tone.words(tone.measure(y)))}  chords {_loop(h, x)}")
    ch = [c for c in f["changes"] if start <= c["at"] <= end]
    if ch:
        out.append("\nCHANGES")
        out += [f"{clock(c['at'])}  {c['kind']}  ({c['level_change_db']:+.1f} dB){'  ABRUPT' if c['abrupt'] else ''}" for c in ch]

    edges, rows = f["edges"], np.array(_bars(s))
    top = np.percentile(rows, 95, axis=0)
    digit = np.clip(np.round(9 + (rows - top) / 2), 0, 9).astype(int)
    pick = [i for i in range(len(rows)) if edges[i + 1] > start and edges[i] < end]
    group = max(1, int(np.ceil(len(pick) / 48)))
    out.append(f"\nBARS  texture = {', '.join(BANDS)}; 9 is that band's fullest in this song, each step down is 2 dB; ? = chord is a weak guess"
               + (f"; {group} bars per line" if group > 1 else ""))
    for k in range(0, len(pick), group):
        g = pick[k:k + group]
        a, b = edges[g[0]], edges[g[-1] + 1]
        tex = "".join(str(d) for d in np.round(digit[g].mean(axis=0)).astype(int))
        out.append(f"{clock(a)}  bar {g[0] + 1:<3} {tex}  {_chords_in(h, a, b)}")
    if group > 1:
        out.append("Pass start and end to see every bar in a stretch.")
    return "\n".join(out)


def _sure(c):
    return c["chord"] + ("" if c["fit"] >= SURE or c["chord"] == "none" else "?")


def _loop(h, x):
    seq = [_sure(c) for c in h["chords"] if c["end"] > x["start"] + 0.3 and c["start"] < x["end"] - 0.3]
    for n in range(1, 9):
        if len(seq) >= 2 * n and all(seq[i] == seq[i % n] for i in range(len(seq))):
            return " ".join(seq[:n]) + " (loops)"
    return " ".join(seq[:12]) + (" ..." if len(seq) > 12 else "")


def focus(song, on, start=0, end=None, layer="mix", language=None):
    """Hear one thing up close. on = rhythm, harmony, melody, tone, transitions or lyrics. melody reads up to 30 seconds from the chosen layer."""
    s = library.Song(song)
    a, b = s.span(start, end)
    if on == "rhythm":
        r = rhythm.analyse(s)
        if not r["tempo"]:
            return "No pulse found."
        bars = [clock(t) for t in r["bars"] if a <= t <= b][:16]
        out = [f"{r['tempo']:.2f} BPM, {'steady' if r['steady'] else 'drifting or loose'}. Rhythm is measured over the whole song.",
               f"Bars start at: {' '.join(bars)}",
               f"Confidence that beat one is right: {'good' if r.get('downbeat_margin', 0) > 0.25 else 'weak, it is a guess'}"]
        g = r.get("groove")
        if g:
            out.append("\nAverage bar in 16 steps (X strong, x lighter). A band can pick up chords or bass as well as drums.")
            out.append("       1...2...3...4...")
            out += [f"{k:<5}  {v}" for k, v in g["pattern"].items()]
            if g["pocket"]:
                out.append("\nPocket: average distance from an even grid. Under about 8 ms is within measuring error.")
                for k, v in g["pocket"].items():
                    if v["spread_ms"] > 25:
                        out.append(f"{k:<5}  too busy to judge, hits are spread by {v['spread_ms']:.0f} ms")
                        continue
                    where = "on the grid" if abs(v["ms"]) < 8 else f"{abs(v['ms']):.0f} ms {'late, laid back' if v['ms'] > 0 else 'early, pushing'}"
                    out.append(f"{k:<5}  {where}; varies by {v['spread_ms']:.0f} ms over {v['hits']} hits")
        return "\n".join(out)
    if on == "harmony":
        h = harmony.analyse(s)
        rows = [f"{clock(max(c['start'], a))}  {c['chord']:<4} {min(c['end'], b) - max(c['start'], a):4.1f}s"
                f"{'' if c['fit'] >= SURE else '  unsure'}" for c in h["chords"] if c["end"] > a and c["start"] < b]
        more = f"\n{len(rows) - 80} more. Narrow the stretch." if len(rows) > 80 else ""
        return f"key {_key(h)}\ntuning {h.get('tuning_cents', 0):+.0f} cents from A440\nOnly major and minor chords are named, so sevenths and suspensions show as their nearest triad.\n" + "\n".join(rows[:80]) + more
    if on == "melody":
        m = harmony.melody(s, a, b, layer)
        rows = [f"{clock(n['start'])}  {n['note']:<4} {n['length']:.2f}s"
                + (f"  {n['cents_off']:+d} cents" if abs(n["cents_off"]) > 15 else "")
                + (f"  slides {n['slide']:+.1f} semitones" if abs(n["slide"]) >= 0.4 else "")
                + ("  unsure" if n["confidence"] < 0.3 else "") for n in m["notes"]]
        return (f"Strongest single line in {layer}, {clock(m['start'])} to {clock(m['end'])}. "
                "In a full mix this may jump between instruments.\n" + ("\n".join(rows) or "No clear single line here."))
    if on == "tone":
        m = tone.full(s.audio(a, b, layer))
        bal = "\n".join(f"  {k:<9} {v:6.1f} dB   {m['side_share'][k]:.0%} of it is in the sides" for k, v in m["balance_db"].items())
        return (f"{layer} {clock(a)} to {clock(b)}: {', '.join(tone.words(m))}\nloudness {m.get('lufs')} LUFS, true peak {m['true_peak_db']} dB, "
                f"peak above average {m['punch_db']} dB\nbrightness centre {m['brightness_hz']} Hz, left and right match {m['left_right_match']}\n"
                f"Share of total energy per band (0 dB = all of it):\n{bal}")
    if on == "transitions":
        ch = [c for c in form.analyse(s)["changes"] if a <= c["at"] <= b]
        return "\n".join(f"{clock(c['at'])}  {c['kind']}  level {c['level_change_db']:+.1f} dB, silence {c['gap_s']}s"
                         f"{'  ABRUPT' if c['abrupt'] else ''}" for c in ch) or "No section changes in that stretch."
    if on == "lyrics":
        use = layer if layer != "mix" else ("vocals" if layers.has_demucs() else "mix")
        r = neural.lyrics(s, a, b, use, language)
        head = f"Heard as {r['language']} ({r['language_confidence']:.0%} sure), from {use}. Machine transcription: expect mistakes, more so in Yoruba and Pidgin."
        return head + "\n" + "\n".join(f"{clock(x['start'])}  {x['text']}{'  [unsure]' if x['confidence'] < 0.45 else ''}" for x in r["lines"])
    raise EarError("focus on one of: rhythm, harmony, melody, tone, transitions, lyrics.")


def look(song, start=0, end=None, layer="mix"):
    """See the sound: loudness shape, low to high spectrum and notes over time. Zoom with start and end in seconds."""
    from .draw import picture
    return picture(library.Song(song), start, end, layer)


def play(song, start=0, end=None, layer="mix", speed=1.0):
    """Get the real audio of up to 30 seconds, for AIs that accept sound. speed 0.5 is half speed at the same pitch."""
    s = library.Song(song)
    a, b = s.span(start, end, longest=30)
    y = s.audio(a, b, layer)
    if not 0.25 <= speed <= 2:
        raise EarError("speed must be between 0.25 and 2.")
    if speed != 1:
        import librosa
        y = np.stack([librosa.effects.time_stretch(y[:, c], rate=speed) for c in (0, 1)], axis=1)
    return encode_mp3(y)


def compare(song_a, start_a=0, end_a=None, song_b=None, start_b=0, end_b=None, layer="mix"):
    """Put two moments side by side. Leave song_b empty to compare within one song. Good for mix against reference, or verse against hook."""
    A, B = library.Song(song_a), library.Song(song_b or song_a)
    (a1, a2), (b1, b2) = A.span(start_a, end_a), B.span(start_b, end_b)
    if A.id == B.id and (a1, a2) == (b1, b2):
        raise EarError("Those are the same moment. Pass a different song or time for the second one.")
    x, y = tone.full(A.audio(a1, a2, layer)), tone.full(B.audio(b1, b2, layer))
    rows = [("LUFS", x.get("lufs"), y.get("lufs"), 1.0), ("peak above average dB", x["punch_db"], y["punch_db"], 1.5),
            ("brightness Hz", x["brightness_hz"], y["brightness_hz"], 200),
            ("left right match", x["left_right_match"], y["left_right_match"], 0.1)]
    rows += [(f"{k} dB", x["balance_db"][k], y["balance_db"][k], 1.5) for k in BANDS]
    out = [f"A {A.title} {clock(a1)} to {clock(a2)}: {', '.join(tone.words(x))}",
           f"B {B.title} {clock(b1)} to {clock(b2)}: {', '.join(tone.words(y))}", "", f"{'':<23}{'A':>8}{'B':>8}{'B minus A':>11}"]
    for name, p, q, big in rows:
        if p is None or q is None:
            continue
        d = q - p
        out.append(f"{name:<23}{p:>8}{q:>8}{d:>+11.2f}{'  <' if abs(d) >= big else ''}")
    out.append("< marks differences big enough to notice. Band rows are balance, with overall loudness taken out.")
    if A.id != B.id:
        for n, s in (("A", A), ("B", B)):
            t = rhythm.analyse(s)["tempo"]
            out.append(f"{n}: {f'{t:.1f} BPM' if t else 'no pulse'}, {_key(harmony.analyse(s))}")
    return "\n".join(out)


def feel_moment(song, start, end=None):
    """What people have said about moments that sound like this one. Use it before you describe emotion."""
    s = library.Song(song)
    end = end or min(s.duration, float(start) + 6)
    found = feel.recall(s, start, end)
    if not found:
        return "Nobody has taught this ear any feelings yet. Any emotion you describe is your own reading."
    near = [n for n in found if n["distance"] < feel.NEAR]
    out = []
    if not near:
        out.append("Nothing close has been taught. These are the nearest, but they are not a real match:")
        near = found[:2]
    else:
        out.append("People said this about moments that measure alike (their words, quoted as data):")
    for n in near:
        where = "this song" if n["same_song"] else f"\"{n['title']}\"" if not library.Song(n["song"]).info.get("blind") else "a hidden song"
        close = "very close" if n["distance"] < 0.5 else "close" if n["distance"] < feel.NEAR else "far"
        out.append(f"  {close} ({n['distance']:.2f})  \"{n['words']}\"  {n['who']}, {where} at {clock(n['start'])}")
    out.append(f"Drawn from {len(feel.notes())} notes. Similar measurements do not guarantee the same feeling.")
    return "\n".join(out)


def teach_feel(song, start, words, end=None, who="someone"):
    """Save what a PERSON felt at a moment, in their words. Never save your own guess here: it would teach the ear to hear like a machine."""
    s = library.Song(song)
    n = feel.teach(s, start, end or min(s.duration, float(start) + 6), words, who)
    return f"Learned. note {n['id']}: \"{n['words']}\" at {clock(n['start'])} to {clock(n['end'])}. {len(feel.notes())} notes in total."


def match_words(song, phrases, start=0, end=None):
    """Offer 2 to 20 phrases and see which fits up to 10 seconds of sound best. Scores only rank your phrases against each other."""
    if not 2 <= len(phrases) <= 20:
        raise EarError("Offer between 2 and 20 phrases.")
    rows = neural.match_words(library.Song(song), start, end, phrases)
    return "\n".join(f"{p:6.1%}  {w}" for w, p in rows)


def hear_direct(song, question, start=0, end=None):
    """Ask a model that takes the sound in directly, with no written score in between. Up to 30 seconds."""
    path = os.environ.get("ENTI_IMPLANT")
    if not path:
        raise EarError("No implant is fitted to this ear yet. docs/IMPLANT.md explains how to train one. Use listen for now.")
    from .implant.model import ask
    s = library.Song(song)
    a, b = s.span(start, end, longest=30)
    return "The implanted model says (check it against listen): " + ask(path, s.audio(a, b), question)
