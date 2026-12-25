"""Trained ears. Small ones ship with Entị. Big ones download once, checked against a fixed fingerprint."""

import hashlib
import json
import os
import threading
import urllib.request
from functools import lru_cache
from pathlib import Path

from .audio import EarError

HERE = Path(__file__).parent / "weights"
UVR = "https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/"
BIG = {
    "drums": (UVR + "kuielab_b_drums.onnx", "a6fecee758059b33ed99f6dabba297439b3e7cacfac4b1097bd324aff8052208"),
    "bass": (UVR + "kuielab_b_bass.onnx", "b4b7080fe501d0bece62076c5d4eda4d6590c5207ed78ec84a57bac0740a061d"),
    "vocals": (UVR + "kuielab_b_vocals.onnx", "9b7dcb9d878acb0f3e64ff3fd27750faae96577013f6d50f5996875bf4250713"),
    "beats": ("https://github.com/mosynthkey/beat_this_cpp/archive/07ab790a9ec2eda8093d52d249e3ec4f0510ee72.tar.gz", "c5c1466e08abdb03fdeb50668a06f244b787d564c212490482231a9cfbe9ccbd"),
}
_lock = threading.RLock()


def folder():
    from .library import home
    p = Path(os.environ.get("ENTI_MODELS", home() / "models"))
    p.mkdir(parents=True, exist_ok=True)
    return p


def _digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def fetch(name):
    """Path to a big model, downloading it the first time."""
    url, want = BIG[name]
    path = folder() / f"{name}.onnx"
    if path.exists():
        return path
    if os.environ.get("ENTI_OFFLINE"):
        raise EarError(f"The {name} model is not on this machine and downloads are switched off.")
    tmp = path.with_suffix(f".{os.getpid()}.part")
    try:
        with urllib.request.urlopen(url, timeout=60) as r:
            if url.endswith(".tar.gz"):
                import tarfile
                with tarfile.open(fileobj=r, mode="r|gz") as tar:
                    for item in tar:
                        if item.name.endswith("/onnx/beat_this.onnx"):
                            tmp.write_bytes(tar.extractfile(item).read())
                            break
            else:
                with open(tmp, "wb") as f:
                    while chunk := r.read(1 << 20):
                        f.write(chunk)
        if _digest(tmp) != want:
            raise EarError(f"The {name} model did not match its fingerprint, so it was thrown away.")
        os.replace(tmp, path)
    except OSError as e:
        raise EarError(f"Could not download the {name} model: {e}")
    finally:
        tmp.unlink(missing_ok=True)
    return path


def ready(name):
    return (folder() / f"{name}.onnx").exists()


@lru_cache(maxsize=None)
def _open(path):
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    return ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])


def session(name):
    with _lock:
        path = HERE / f"{name}.onnx"
        return _open(str(path if path.exists() else fetch(name)))


@lru_cache(maxsize=1)
def labels():
    return json.loads((HERE / "labels.json").read_text())
