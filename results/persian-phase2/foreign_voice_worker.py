"""Run native voice inference in the installed ONNX runtime."""

from functools import lru_cache
import base64
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import sherpa_onnx

ROOT = Path(sys.argv[1]).resolve().parent
VOICES = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
DEFAULT_DATA = Path(__file__).resolve().parents[2] / "models/piper/vits-piper-en_US-lessac-medium/espeak-ng-data"


def piper_files(locale):
    voice = VOICES[locale]
    model = ROOT / voice["model"]
    tokens = ROOT / voice["tokens"]
    data = ROOT / voice["data_dir"] if voice.get("data_dir") else DEFAULT_DATA
    if not model.is_file() or not tokens.is_file() or not data.is_dir():
        raise ValueError(f"missing local files for the {locale} voice")
    return model, tokens, data


@lru_cache(maxsize=6)
def piper(locale):
    model, tokens, data = piper_files(locale)
    lexicon = model.parent / "lexicon.txt"
    vits = sherpa_onnx.OfflineTtsVitsModelConfig(
        model=str(model), tokens=str(tokens), data_dir=str(data),
        lexicon=str(lexicon) if lexicon.is_file() else "")
    rules = ",".join(str(path) for path in sorted(model.parent.glob("*.fst")))
    config = sherpa_onnx.OfflineTtsConfig(
        model=sherpa_onnx.OfflineTtsModelConfig(vits=vits, provider="cpu", num_threads=2), rule_fsts=rules)
    if not config.validate():
        raise ValueError(f"invalid local voice files for {locale}")
    return sherpa_onnx.OfflineTts(config)


@lru_cache(maxsize=1)
def french_siwis():
    from french_voice import FrenchVoice

    return FrenchVoice(*piper_files("fr-FR"))


@lru_cache(maxsize=1)
def supertonic(folder, style):
    model = sherpa_onnx.OfflineTtsSupertonicModelConfig(
        duration_predictor=str(folder / "duration_predictor.int8.onnx"),
        text_encoder=str(folder / "text_encoder.int8.onnx"),
        vector_estimator=str(folder / "vector_estimator.int8.onnx"),
        vocoder=str(folder / "vocoder.int8.onnx"),
        tts_json=str(folder / "tts.json"),
        unicode_indexer=str(folder / "unicode_indexer.bin"),
        voice_style=str(style),
    )
    config = sherpa_onnx.OfflineTtsConfig(
        model=sherpa_onnx.OfflineTtsModelConfig(supertonic=model, provider="cpu", num_threads=2))
    if not config.validate():
        raise ValueError(f"invalid shared multilingual voice files: {folder}")
    return sherpa_onnx.OfflineTts(config)


def generate(locale, text, speed):
    voice = VOICES[locale]
    if voice["engine"] == "piper":
        if locale == "fr-FR" and Path(voice["model"]).name == "fr_FR-siwis-medium.onnx":
            engine = french_siwis()
            return SimpleNamespace(samples=engine.generate(text, speed), sample_rate=engine.sample_rate)
        return piper(locale).generate(text=text, sid=voice.get("speaker", 0), speed=speed)
    if voice["engine"] == "supertonic":
        model = supertonic((ROOT / voice["model"]).resolve(), (ROOT / voice["style"]).resolve())
        settings = sherpa_onnx.GenerationConfig()
        settings.sid = voice.get("speaker", 0)
        settings.num_steps = 8
        settings.speed = speed
        settings.extra = {"lang": locale.split("-")[0]}
        return model.generate(text, settings)
    raise ValueError(f"unknown foreign voice engine for {locale}")


def serve():
    for line in sys.stdin:
        try:
            request = json.loads(line)
            audio = generate(request["locale"], request["text"], request["speed"])
            wave = np.asarray(audio.samples, dtype="<f4")
            if wave.ndim != 1 or not wave.size or not np.isfinite(wave).all() or np.max(np.abs(wave)) < .0001:
                raise ValueError(f"empty or invalid output for {request['locale']}")
            result = {"audio": base64.b64encode(wave.tobytes()).decode("ascii"), "rate": audio.sample_rate}
        except (ValueError, KeyError, TypeError, RuntimeError, ImportError, OSError) as error:
            result = {"error": str(error)}
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    serve()
