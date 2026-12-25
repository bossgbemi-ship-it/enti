from pathlib import Path

import pytest
import soundfile as sf
import synth


@pytest.fixture(scope="session")
def shelf(tmp_path_factory):
    """One shelf of made-up songs shared by the whole run."""
    import os
    root = tmp_path_factory.mktemp("enti")
    os.environ["ENTI_HOME"] = str(root / "home")
    # Big models are shared between runs. Set ENTI_OFFLINE=1 to test without them.
    os.environ.setdefault("ENTI_MODELS", str(Path.home() / ".cache" / "enti-models"))
    from enti import library

    def add(name, **kw):
        path = root / f"{name}.wav"
        sf.write(path, synth.song(**kw), synth.SR)
        return library.add_file(path)

    return {
        "clean": add("clean", bpm=104),
        "gap": add("gap", bpm=92, chords=("Dm", "Bb", "F", "C"), gap_before=16, hat_late_ms=25),
        "fast": add("fast", bpm=128, chords=("E", "B", "C#m", "A"), hat_late_ms=12),
    }
