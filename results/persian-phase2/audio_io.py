from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryFile

import numpy as np
import soundfile as sf


def playback_gain(audio):
    """Leave clean audio at its original level and give over-range audio headroom."""
    peak = float(np.max(np.abs(audio)))
    return 0.98 / peak if peak >= 1.0 else 1.0


def speech_level(audio, sample_rate):
    """Estimate the level of active speech independently of padding and pauses."""
    if not audio.size:
        return 0.0
    hop = sample_rate // 50
    windows = audio[:len(audio) // hop * hop].reshape(-1, hop)
    if not len(windows):
        windows = audio[None, :]
    levels = np.sqrt(np.mean(windows ** 2, axis=1))
    active = levels[levels >= 10 ** (-45 / 20)]
    return float(np.percentile(active, 75)) if len(active) else 0.0


def match_speech_level(audio, sample_rate, target):
    level = speech_level(audio, sample_rate)
    if not level:
        return audio
    gain = min(float(np.clip(target / level, .25, 4.0)), .97 / float(np.max(np.abs(audio))))
    return audio * gain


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


def write_sequence(path, blocks, sample_rate):
    """Write a sequence with one playback gain and bounded waveform memory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryFile(dir=path.parent) as raw:
        samples, peak = 0, 0.0
        for block in blocks:
            values = np.asarray(block, dtype=np.float32)
            if values.ndim != 1 or not values.size or not np.isfinite(values).all():
                raise ValueError(f"expected finite, nonempty mono audio: {path}")
            samples += values.size
            peak = max(peak, float(np.max(np.abs(values))))
            values.tofile(raw)
        if not samples:
            raise ValueError("no readable utterances")
        gain = 0.98 / peak if peak >= 1.0 else 1.0
        raw.seek(0)
        with NamedTemporaryFile(dir=path.parent, suffix=".wav", delete=False) as stream:
            temporary = Path(stream.name)
        try:
            with sf.SoundFile(temporary, "w", sample_rate, channels=1, subtype="PCM_16") as writer:
                while (values := np.fromfile(raw, dtype=np.float32, count=65536)).size:
                    writer.write(values * gain)
            with sf.SoundFile(temporary) as reader:
                if reader.frames != samples or reader.samplerate != sample_rate:
                    raise ValueError(f"WAV sample count or rate changed after encoding: {path}")
                summed, squared = 0.0, 0.0
                for values in reader.blocks(blocksize=65536, dtype="float64"):
                    summed += values.sum()
                    squared += np.square(values).sum()
                if squared / samples - (summed / samples) ** 2 <= (1 / 32768) ** 2:
                    raise ValueError(f"silent or constant audio: {path}")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    return samples, peak, gain
