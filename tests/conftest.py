"""CPU test environment shim: provide a minimal wave-backed soundfile on hosts
without libsndfile; real soundfile is used whenever installed (e.g. r10)."""
import sys
import types

try:  # pragma: no cover - exercised only on minimal Windows CPU hosts
    import soundfile  # noqa: F401
except Exception:  # pragma: no cover
    import wave
    import numpy as np

    _mod = types.ModuleType("soundfile")

    def _write(path, data, sr):
        x = np.clip(np.asarray(data) * 32767.0, -32768, 32767).astype("<i2")
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(int(sr))
            wf.writeframes(x.tobytes())

    def _read(path, dtype="float32"):
        with wave.open(str(path), "rb") as wf:
            sr = wf.getframerate()
            ch = wf.getnchannels()
            raw = wf.readframes(wf.getnframes())
        x = np.frombuffer(raw, dtype="<i2").astype("float32") / 32768.0
        if ch > 1:
            x = x.reshape(-1, ch).mean(axis=1)
        return x, sr

    import importlib.machinery
    _mod.write = _write
    _mod.read = _read
    _mod.__spec__ = importlib.machinery.ModuleSpec("soundfile", loader=None)
    _mod.__version__ = "0.0.0-wave-shim"
    sys.modules["soundfile"] = _mod


try:  # pragma: no cover - minimal Windows CPU host without peft
    import peft  # noqa: F401
except Exception:  # pragma: no cover
    import importlib.machinery as _im
    _peft = types.ModuleType("peft")

    class _Unavailable:
        def __init__(self, *a, **kw):
            raise RuntimeError("peft is not installed on this CPU test host")

    class LoraConfig(_Unavailable):
        pass

    class PeftModel(_Unavailable):
        @classmethod
        def from_pretrained(cls, *a, **kw):
            raise RuntimeError("peft is not installed on this CPU test host")

    def get_peft_model(*a, **kw):
        raise RuntimeError("peft is not installed on this CPU test host")

    _peft.LoraConfig = LoraConfig
    _peft.PeftModel = PeftModel
    _peft.get_peft_model = get_peft_model
    _peft.__spec__ = _im.ModuleSpec("peft", loader=None)
    _peft.__version__ = "0.0.0-stub"
    sys.modules["peft"] = _peft
