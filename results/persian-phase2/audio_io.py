from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import soundfile as sf


def playback_gain(audio):
    """Leave clean audio at its original level and give over-range audio headroom."""
    peak = float(np.max(np.abs(audio)))
    return 0.98 / peak if peak >= 1.0 else 1.0


def validate_audio(audio, source):
    if audio.ndim != 1 or not audio.size or not np.isfinite(audio).all():
        raise ValueError(f"expected finite, nonempty mono audio: {source}")
    if np.std(audio, dtype=np.float64) <= 1 / 32768:
        raise ValueError(f"silent or constant audio: {source}")


def read_audio(path, sample_rate):
    audio, rate = sf.read(path, dtype="float32")
    if rate != sample_rate:
        raise ValueError(f"expected {sample_rate} Hz, got {rate} Hz: {path}")
    validate_audio(audio, path)
    return audio


def write_wav(path, audio, sample_rate):
    validate_audio(audio, path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".wav", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        sf.write(temporary, audio, sample_rate, subtype="PCM_16")
        decoded = read_audio(temporary, sample_rate)
        if len(decoded) != len(audio):
            raise ValueError(f"WAV sample count changed after encoding: {path}")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return decoded
