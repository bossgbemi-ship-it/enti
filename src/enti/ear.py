"""Every way to hear, as plain functions. The connector, web API and command line all call these.

Each returns text for the AI to read, except look (PNG bytes) and play (MP3 bytes).
"""

import os

import numpy as np

from . import balance, feel, form, harmony, layers, library, neural, players, rhythm, tone
from .audio import EarError, clock, encode_mp3

BANDS = tuple(tone.BANDS)
SURE = 0.45


def ways_to_hear():
    """Start here. Lists every way this ear can listen, what each is good for, and what is switched on."""
    on = lambda ok, how: "ON " if ok else f"OFF (needs {how})"
    implant = bool(os.environ.get("ENTI_IMPLANT"))
    return f"""Choose whichever fits the question. You can mix them and go back as often as you like.

listen       ON   The whole song or a stretch as a written score: tempo, key, sections, changes, bar by bar chords and texture. Start with this.
split        ON   Pull the song into vocals, drums, bass and other. Slow the first time, and it makes every other sense sharper. Do it whenever the answer matters.
focus        ON   One thing up close: rhythm, harmony, melody, tone, transitions, instruments (needs split).
             {on(neural.has("faster_whisper"), "enti[lyrics]")} focus on lyrics
balance      ON   Does anything overwhelm the mix? Judged against a target learned from music someone loves. Targets: {", ".join(balance.targets()) or "none yet"}.
learn_target ON   Teach a new target from one or more songs.
look         ON   A picture of the sound. Good if you can see images: builds, gaps, filter sweeps, crowded mixes.
play         ON   The real audio of a short clip, whole or one layer, at any speed. Only useful if you accept audio input.
compare      ON   Two moments side by side, from the same song or different songs.
feel         ON   What people said about moments that measure like this one ({len(feel.notes())} notes taught so far).
check        ON   Test your own description against the sound before you say it to anyone.
match_words  {on(neural.has("transformers") and neural.has("torch"), "enti[words]")} Which of your own phrases fits the sound best.
hear_direct  {on(implant, "a trained implant, see docs/IMPLANT.md")} Ask a model that has the sound wired straight in.

Layers you can isolate: {", ".join(layers.available())}
vocals, drums, bass and other are true stems. The rest are quick rough cuts.

How to listen well, borrowed from systems that do it best:
1. listen to the whole thing once. Then split it and listen again.
2. Work outward: first the plain facts (tempo, key, who plays), then how it moves (chords, groove, sections), then what it adds up to.
3. Go back to the moments that matter with focus, look, balance or compare.
4. Use feel before describing emotion. If it has nothing close, say the emotion is your reading, not a measurement.
5. Before you answer, run your main claims through check and drop or fix whatever it rejects.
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


def split(song):
    """Pull a song into vocals, drums, bass and other. Slow the first time, instant after. Chords, groove, sections and instruments all get sharper once it is done."""
    s = library.Song(song)
    layers.need_stems(s)
    lv = players.levels(s, 0, None)
    lead = max(lv.values())
    rows = [f"{n:<7} {v:6.1f} dB{'   barely there, treat as not playing' if v < lead - 25 else ''}" for n, v in lv.items()]
    return "Split. Average level of each part:\n" + "\n".join(rows) + "\nCall listen again for a sharper score."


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


def _drift(r):
    if r["steady"]:
        return ", steady as a click"
    local = [x for _, x in r.get("drift", [])]
    if len(local) > 1 and max(local) - min(local) > 0.8:
        return f", NOT steady: it moves between {min(local):.1f} and {max(local):.1f}"
    return ", loose: the hits do not sit on one even grid"


def listen(song, start=0, end=None):
    """Read a song as a score: tempo, key, sections, changes, then bar by bar. Leave start and end empty for the whole song, or zoom into seconds."""
    s = library.Song(song)
    start, end = s.span(start, end)
    r, h, f = rhythm.analyse(s), harmony.analyse(s), form.analyse(s)
    whole = s.cached("tone", lambda: tone.full(s.audio()))
    out = [f"{s.title}  id {s.id}  length {clock(s.duration)}"]
    if r["tempo"]:
        halves = " or ".join(f"{x:.0f}" for x in r["alternatives"]) if r.get("alternatives") else ""
        out.append(f"tempo {r['tempo']:.1f} BPM" + (f" (could be counted at {halves})" if halves else "") + _drift(r))
    else:
        out.append("no pulse found")
    out.append(f"key {_key(h)}")
    done = layers.split_done(s)
    out.append("heard from separated stems" if done else "heard from the full mix. Call split for sharper chords, sections and who is playing")
    if done:
        who = [w["label"] for w in players.summary(s) if w["best"] >= players.CLEAR and w["share"] >= 0.15]
        if who:
            out.append(f"instruments besides drums and bass: {', '.join(who[:6])}")
    lufs = whole.get("lufs")
    out.append(f"sound {', '.join(tone.words(whole))}; {'loudness ' + str(lufs) + ' LUFS, ' if lufs is not None else ''}true peak {whole['true_peak_db']} dB")
    out.append("\nSECTIONS (same letter = similar sound, level is dB below the loudest bar, [ ] = parts that are low or out)")
    for x in f["sections"]:
        if x["end"] > start and x["start"] < end:
            y = s.audio(x["start"], x["end"])
            out.append(f"{x['label']}  {clock(x['start'])} to {clock(x['end'])}  {x['bars']} bars  "
                       f"-{x['below_loudest_db']} dB  {', '.join(tone.words(tone.measure(y)))}{_who(x)}  chords {_loop(h, x)}")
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
    return c["chord"] + ("" if c["fit"] >= SURE or c["chord"] in ("none", "?") else "?")


def _who(x):
    changed = [f"{n} {v}" for n, v in x.get("players", {}).items() if v != "in"]
    return f"  [{', '.join(changed)}]" if changed else ""


def _loop(h, x):
    seq = [_sure(c) for c in h["chords"] if c["end"] > x["start"] + 0.3 and c["start"] < x["end"] - 0.3]
    for n in range(1, 9):
        if len(seq) >= 2 * n and all(seq[i] == seq[i % n] for i in range(len(seq))):
            return " ".join(seq[:n]) + " (loops)"
    return " ".join(seq[:12]) + (" ..." if len(seq) > 12 else "")


def focus(song, on, start=0, end=None, layer="mix", language=None):
    """Hear one thing up close. on = rhythm, harmony, melody, tone, transitions, instruments or lyrics. melody reads up to 60 seconds from the chosen layer (30 for vocals)."""
    s = library.Song(song)
    a, b = s.span(start, end)
    if on == "rhythm":
        r = rhythm.analyse(s)
        if not r["tempo"]:
            return "No pulse found."
        bars = [clock(t) for t in r["bars"] if a <= t <= b][:16]
        out = [f"{r['tempo']:.2f} BPM, {_drift(r).lstrip(', ')}. {'Groove read from the drum stem' if r.get('from_drums') else 'Groove read from the full mix, so chords and bass blur it. Split first for the drums alone'}.",
               f"Bars start at: {' '.join(bars)}",
               f"Confidence that beat one is right: {'good' if r.get('downbeat_margin', 0) > 0.25 else 'weak, it is a guess'}"]
        g = r.get("groove")
        if g:
            out.append("\nA typical bar in 16 steps (X = hit in most bars, x = in some). A band can pick up chords or bass as well as drums.")
            out.append("       1...2...3...4...")
            out += [f"{k:<5}  {v}" for k, v in g["pattern"].items()]
            push = g["push"]
            if push["hits"]:
                hits = ", ".join(f"{'kick or low' if q['band'] == 'low' else 'snare or mid'} on step {q['step']}" for q in push["hits"])
                out.append(f"\nSyncopation score {push['score']}: {hits}. These land early and leave the stronger beat open, "
                           "which is what makes a body fill the gap. Listening studies found a medium amount moves people most, "
                           "but this score has no fixed best value: compare it with songs that already work.")
            else:
                out.append("\nSyncopation score 0: every hit lands on the strong steps. Solid, but nothing pulls ahead.")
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
        return f"key {_key(h)}\ntuning {h.get('tuning_cents', 0):+.0f} cents from A440\nTwo methods voted on the key: {', '.join(f'{k} say {v}' for k, v in h.get('key_votes', {}).items())}.\n" + "\n".join(rows[:80]) + more
    if on == "melody":
        done = layers.split_done(s)
        use = layer if layer != "mix" or not done else "other"
        if use == "vocals":
            m = harmony.line(s, a, b, use)
            rows = [f"{clock(n['start'])}  {n['note']:<4} {n['length']:.2f}s"
                    + (f"  {n['cents_off']:+d} cents" if abs(n["cents_off"]) > 15 else "")
                    + (f"  slides {n['slide']:+.1f} semitones" if abs(n["slide"]) >= 0.4 else "")
                    + ("  unsure" if n["confidence"] < 0.3 else "") for n in m["notes"]]
            return f"The voice, {clock(m['start'])} to {clock(m['end'])}\n" + ("\n".join(rows) or "No clear singing here.")
        found = harmony.notes(s, a, min(b, a + 60), use)
        rows, last = [], None
        for n in found:
            text = f"{n['note']} {n['length']:.2f}s{'?' if n['strength'] < 0.4 else ''}"
            if last is not None and n["start"] - last < 0.04:
                rows[-1] += f" + {text}"
            else:
                rows.append(f"{clock(n['start'])}  {text}")
                last = n["start"]
        extra = f"\n{len(rows) - 90} more. Narrow the stretch." if len(rows) > 90 else ""
        note = "" if done or layer != "mix" else " This is the full mix, so drums and voices leak in. Split first for a clean read."
        return f"Every note heard in {use}, {clock(a)} to {clock(min(b, a + 60))}. + means together, ? means faint.{note}\n" + ("\n".join(rows[:90]) or "No clear notes here.") + extra
    if on == "instruments":
        rows = players.summary(s, a, b)
        text = [f"{r['label']:<34} {'clear' if r['best'] >= players.CLEAR else 'maybe'} ({r['best']:.2f}), in {r['share']:.0%} of the stretch, clearest around {clock(r['at'])}" for r in rows]
        lv = players.levels(s, a, b)
        return ("Parts, average level: " + ", ".join(f"{k} {v} dB" for k, v in lv.items()) + "\nHeard in what is left after drums, bass and voice are removed:\n"
                + ("\n".join(text) or "Nothing it can name.") + "\nThis names real instruments better than synth copies of them. Not listed does not mean not there.")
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
        use = layer if layer != "mix" else ("vocals" if layers.split_done(s) else "mix")
        r = neural.lyrics(s, a, b, use, language)
        head = f"Heard as {r['language']} ({r['language_confidence']:.0%} sure), from {use}. Machine transcription: expect mistakes, more so in Yoruba and Pidgin."
        return head + "\n" + "\n".join(f"{clock(x['start'])}  {x['text']}{'  [unsure]' if x['confidence'] < 0.45 else ''}" for x in r["lines"])
    raise EarError("focus on one of: rhythm, harmony, melody, tone, transitions, instruments, lyrics.")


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


def check_balance(song, against=None, start=0, end=None):
    """Does any part overwhelm the mix, and is there room for a voice? Judges every second against a target learned from music someone loves. against = a target name from ways_to_hear."""
    s = library.Song(song)
    known = balance.targets()
    if not known:
        raise EarError("No targets yet. Use learn_target with songs whose mix you love.")
    name = against or ("oga-stay-and-play" if "oga-stay-and-play" in known else next(iter(known)))
    if name not in known:
        raise EarError(f"No target called {name}. Choose from: {', '.join(known)}.")
    a, b = s.span(start, end)
    t = known[name]
    rows = balance.judge(s, t, a, b)
    out = [f"{s.title} {clock(a)} to {clock(b)} against '{name}' ({t['songs']} song{'s' if t['songs'] > 1 else ''})", "",
           f"{'part':<12}{'now':>7}{'target':>8}{'range':>16}  verdict"]
    for r in rows:
        out.append(f"{r['part']:<12}{r['now']:>7.1f}{r['target']:>8.1f}{r['low']:>8.1f} to {r['high']:>5.1f}  {r['verdict']}"
                   + (f" by {max(r['now'] - r['high'], r['low'] - r['now']):.1f} dB" if r["verdict"] != "fits" else "")
                   + (f", outside {r['outside']:.0%} of the time" if r["outside"] > 0.3 else ""))
    hogs = [h for h in balance.takeovers(s, a, b)]
    out.append("")
    if hogs:
        out.append("Takes over the mix: " + "; ".join(f"{'instruments' if h['part'] == 'other' else h['part']} {clock(h['start'])} to {clock(h['end'])}" for h in hogs[:12]))
    else:
        out.append("No single part takes over for three seconds or more.")
    out.append("dB compared with the whole mix, so overall loudness does not matter. other = instruments besides drums and bass. "
               "voice space = how much those instruments fill 300 to 3400 Hz, so too much means a singer has to fight. "
               "Outside the range is a difference from the target, not always a mistake: intros and breakdowns move on purpose.")
    return "\n".join(out)


def learn_target(name, songs):
    """Learn a mix target from one or more songs on the shelf that someone loves the sound of. Only numbers are kept."""
    t = balance.learn(name, [library.Song(x) for x in songs])
    return f"Learned '{name}' from {t['songs']} song(s), {t['seconds']} seconds of music.\n" + "\n".join(
        f"{k:<12} usually {v[1]:.1f} dB, between {v[0]:.1f} and {v[2]:.1f}" for k, v in t["ranges"].items())


def check(song, tempo=None, key=None, chords=None, instruments=None, louder=None, change_at=None):
    """Test your description before you share it. Give any of: tempo in BPM, key like "C minor", chords as a list, instruments as a list, louder as [time that is louder, time that is quieter], change_at as a list of seconds where you say a section changes."""
    s = library.Song(song)
    rows = []
    add = lambda claim, ok, why: rows.append((claim, {True: "HOLDS", False: "REJECTED", None: "CAN'T TELL"}[ok], why))
    if tempo is not None:
        r = rhythm.analyse(s)
        if not r["tempo"]:
            add(f"tempo {tempo}", None, "no pulse found")
        else:
            same = [m for m in (1, 0.5, 2) if abs(tempo / (r["tempo"] * m) - 1) < 0.015]
            add(f"tempo {tempo}", bool(same), f"measured {r['tempo']:.1f}" + (", counted at half or double" if same and same[0] != 1 else ""))
    if key is not None:
        h = harmony.analyse(s)
        said = _same_key(key)
        if not h.get("key"):
            add(f"key {key}", None, "no clear key")
        elif said == h["key"]:
            add(f"key {key}", True, "best match")
        elif said == h["key_runner_up"] and h["key_margin"] < 0.05:
            add(f"key {key}", None, f"a close second to {h['key']}")
        else:
            add(f"key {key}", False, f"heard {_key(h)}")
    if chords:
        h = harmony.analyse(s)
        time = {}
        for c in h["chords"]:
            time[c["chord"]] = time.get(c["chord"], 0) + c["end"] - c["start"]
        for c in chords:
            near = {n: v for n, v in time.items() if n == c}
            family = {n: v for n, v in time.items() if n != c and _root(n) == _root(c)}
            if near:
                add(f"chord {c}", True, f"heard for {near[c]:.0f}s")
            elif family:
                add(f"chord {c}", None, f"heard {max(family, key=family.get)} instead, same root")
            else:
                add(f"chord {c}", False, "not heard")
    if instruments:
        best = {n: v for r in players.summary(s) for n, v in r["members"].items()}
        lv = players.levels(s, 0, None)
        for i in instruments:
            low = i.lower()
            stem = {"drums": "drums", "bass": "bass", "vocals": "vocals", "voice": "vocals", "singing": "vocals"}.get(low)
            if stem:
                there = lv[stem] > max(lv.values()) - 25
                add(f"instrument {i}", there, f"{stem} stem at {lv[stem]} dB, loudest stem {max(lv.values())} dB")
                continue
            hit = max((v for n, v in best.items() if low in n or n in low), default=0)
            add(f"instrument {i}", True if hit >= players.CLEAR else None,
                f"score {hit:.2f}" + ("" if hit >= players.CLEAR else ", too weak to back you up. It may be a synth copy, or not there"))
    if louder:
        up, down = (tone.measure(s.audio(*s.span(max(0, t - 2), t + 2)))["level_db"] for t in louder)
        d = up - down
        add(f"{clock(louder[0])} louder than {clock(louder[1])}", True if d > 1 else None if d > -1 else False, f"{d:+.1f} dB")
    for t in change_at or []:
        at = [c["at"] for c in form.analyse(s)["changes"]]
        gap = min((abs(x - t) for x in at), default=999)
        add(f"section change at {clock(t)}", gap < 3, f"nearest measured change is {clock(min(at, key=lambda x: abs(x - t)))}" if at else "no changes found")
    if not rows:
        raise EarError("Give at least one claim to test.")
    held = sum(r[1] == "HOLDS" for r in rows)
    return "\n".join(f"{b:<11} {a}: {c}" for a, b, c in rows) + f"\n{held} of {len(rows)} hold. Fix or drop the rest, or say plainly that you are not sure."


def _root(chord):
    return chord[:2] if chord[1:2] in ("b", "#") else chord[:1]


FLATS = {"Db": "C#", "D#": "Eb", "Gb": "F#", "G#": "Ab", "A#": "Bb"}


def _same_key(text):
    parts = text.replace("min", " min").replace("maj", " maj").split()
    root = parts[0] if parts else ""
    minor = root.endswith("m") and len(root) > 1 or any(p.startswith("min") for p in parts[1:])
    root = root.rstrip("m")
    root = root[:1].upper() + root[1:]
    return f"{FLATS.get(root, root)} {'minor' if minor else 'major'}"
