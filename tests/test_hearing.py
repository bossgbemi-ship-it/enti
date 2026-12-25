"""Does it hear what is really there? The songs are synthetic, so the answers are known."""

import numpy as np
import pytest
import soundfile as sf

from enti import ear, feel, form, harmony, library, rhythm
from enti.audio import EarError

TRUTH = {"clean": (104, "C major", ["Am", "F", "C", "G"]), "gap": (92, "F major", ["Dm", "Bb", "F", "C"]),
         "fast": (128, "E major", ["E", "B", "C#m", "A"])}


@pytest.mark.parametrize("name", TRUTH)
def test_tempo_key_chords(shelf, name):
    bpm, key, chords = TRUTH[name]
    r, h = rhythm.analyse(shelf[name]), harmony.analyse(shelf[name])
    assert r["tempo"] == pytest.approx(bpm, abs=0.1)
    assert h["key"] == key
    # Ask what chord is playing in the middle of each bar. Added sixths and sevenths are fine, a wrong root is not.
    bar = 240 / bpm
    right = 0
    for i in range(24):
        now = next(c["chord"] for c in h["chords"] if c["start"] <= (i + 0.5) * bar < c["end"])
        right += now.replace("maj7", "").replace("7", "").replace("6", "") == chords[i % 4]
    assert right >= 21, f"{right} of 24 bars"


@pytest.mark.parametrize("name", TRUTH)
def test_beat_one(shelf, name):
    bar = 240 / TRUTH[name][0]
    off = np.array(rhythm.analyse(shelf[name])["bars"]) / bar
    assert np.abs(off - np.round(off)).max() * bar < 0.03


@pytest.mark.parametrize("name,late", [("clean", 0), ("gap", 25), ("fast", 12)])
def test_pocket(shelf, name, late):
    assert rhythm.analyse(shelf[name])["groove"]["pocket"]["high"]["ms"] == pytest.approx(late, abs=8)


@pytest.mark.parametrize("name", TRUTH)
def test_sections(shelf, name):
    got = [(s["label"], s["bars"]) for s in form.analyse(shelf[name])["sections"]]
    assert [b for _, b in got] == [4, 8, 4, 8]
    assert got[1][0] == got[3][0] != got[0][0]


def test_dead_gap(shelf):
    changes = form.analyse(shelf["gap"])["changes"]
    assert [c["abrupt"] for c in changes] == [False, False, True]
    assert changes[2]["gap_s"] == pytest.approx(0.4, abs=0.05)
    assert all(c["gap_s"] < 0.1 for c in form.analyse(shelf["clean"])["changes"])


def test_notes_and_voice(shelf, tmp_path):
    import synth
    y = np.concatenate([synth.tone(m, 0.5) for m in (57, 60, 64, 69)]) * 0.2
    y = np.concatenate([y, sum(synth.tone(m, 1.0) for m in (57, 60, 64)) * 0.1])
    sf.write(tmp_path / "tune.wav", y, synth.SR)
    s = library.add_file(tmp_path / "tune.wav")
    assert [n["note"] for n in harmony.line(s, 0, 2, "mix")["notes"]] == ["A3", "C4", "E4", "A4"]
    got = harmony.notes(s, 0, None, "mix")
    assert [n["note"] for n in got if n["start"] < 1.95] == ["A3", "C4", "E4", "A4"]
    assert {n["note"] for n in got if n["start"] > 1.95} == {"A3", "C4", "E4"}


def test_syncopation():
    straight = {"low": "X...X...X...X...", "mid": "....X.......X...", "high": "." * 16}
    pushed = {"low": "X..X..X...X.....", "mid": "....X.......X...", "high": "." * 16}
    assert rhythm._push(straight)["score"] == 0 < rhythm._push(pushed)["score"]


def test_check_catches_wrong_claims(shelf):
    out = ear.check(shelf["gap"].id, tempo=92, key="F major", chords=["Dm", "F#"], louder=[20, 3], change_at=[41.7, 25])
    lines = out.splitlines()
    assert [x.split()[0] for x in lines[:-1]] == ["HOLDS", "HOLDS", "HOLDS", "REJECTED", "HOLDS", "HOLDS", "REJECTED"], out
    assert "REJECTED" in ear.check(shelf["gap"].id, tempo=120, key="F# minor")


def fake_stems(song, **gain):
    """Hand made stems, so mix judging can be tested without the big models."""
    from enti import layers
    y = song.audio()
    t = np.arange(len(y))[:, None] / 44100
    parts = {"drums": np.random.default_rng(0).standard_normal((len(y), 1)) * 0.1, "bass": np.sin(2 * np.pi * 60 * t) * 0.2,
             "other": np.sin(2 * np.pi * 800 * t) * 0.1, "vocals": t * 0}
    parts = {k: np.repeat(v * gain.get(k, 1), 2, 1).astype(np.float32) for k, v in parts.items()}
    for k, v in parts.items():
        sf.write(song.dir / f"{k}-{layers.VERSION}.wav", v, 44100, subtype="FLOAT")
    sf.write(song.dir / "mix.wav", sum(parts.values()), 44100, subtype="FLOAT")


def test_balance_finds_what_overwhelms(shelf, tmp_path):
    import synth
    from enti import balance
    songs = []
    for i, gain in enumerate(({}, {}, {"other": 6})):
        sf.write(tmp_path / f"{i}.wav", synth.song(bpm=90 + i, plan="FFFF"), synth.SR)
        songs.append(library.add_file(tmp_path / f"{i}.wav"))
        fake_stems(songs[-1], **gain)
    ear.learn_target("test-mix", [songs[0].id])
    fits = {r["part"]: r["verdict"] for r in balance.judge(songs[1], balance.targets()["test-mix"])}
    loud = {r["part"]: r["verdict"] for r in balance.judge(songs[2], balance.targets()["test-mix"])}
    assert set(fits.values()) == {"fits"}
    assert loud["other"] == loud["voice space"] == "too much" and loud["bass"] == "too little"
    text = ear.check_balance(songs[2].id, "test-mix")
    assert "Takes over the mix: instruments" in text


def test_feel_finds_the_alike_moment(shelf):
    feel.teach(shelf["gap"], 12, 18, "shoulders start moving", "test")
    feel.teach(shelf["gap"], 2, 8, "lonely, floating", "test")
    full, thin = feel.recall(shelf["clean"], 14, 20), feel.recall(shelf["clean"], 1, 7)
    assert full[0]["words"] == "shoulders start moving" and full[0]["distance"] < full[1]["distance"]
    assert thin[0]["words"] == "lonely, floating" and thin[0]["distance"] < thin[1]["distance"]


def test_odd_sounds_do_not_break_it(tmp_path, shelf):
    rng = np.random.default_rng(0)
    for name, y in {"silence": np.zeros(44100 * 6), "short": rng.standard_normal(30000) * 0.1,
                    "noise": rng.standard_normal(44100 * 12) * 0.1}.items():
        sf.write(tmp_path / f"{name}.wav", y, 44100)
        s = library.add_file(tmp_path / f"{name}.wav")
        assert ear.listen(s.id)
        for on in ("rhythm", "harmony", "melody", "tone", "transitions"):
            assert ear.focus(s.id, on)
        assert ear.look(s.id).startswith(b"\x89PNG")
        assert ear.play(s.id)
    (tmp_path / "fake.mp3").write_text("not music")
    with pytest.raises(EarError):
        library.add_file(tmp_path / "fake.mp3")


def test_blind_hides_title(tmp_path, shelf):
    import synth
    sf.write(tmp_path / "Secret Name.wav", synth.song(bpm=99, plan="FFFF"), synth.SR)
    s = library.add_file(tmp_path / "Secret Name.wav", blind=True)
    feel.teach(s, 1, 4, "bouncy", "test")
    texts = [ear.listen(s.id), ear.songs(), ear.compare(s.id, 0, 3, shelf["clean"].id, 10, 13), ear.feel_moment(s.id, 1),
             ear.feel_moment(shelf["clean"].id, 12)]
    assert not any("Secret" in t for t in texts)


def test_every_layer(shelf):
    from enti import layers
    for name in ("mix",) + layers.ROUGH:
        assert shelf["clean"].audio(10, 12, name).shape == (88200, 2)
    with pytest.raises(EarError):
        shelf["clean"].audio(0, 1, "../../x")
