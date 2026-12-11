"""Evaluate multilingual narration with one reference voice."""

import argparse
import json
import re
from pathlib import Path

from spoken_text import inline_tags


MODEL_DIR = Path(__file__).resolve().parents[2] / "models" / "omnivoice"
LANGUAGE_TAG = re.compile(r"\[\[(?P<code>[a-z]{2,3}(?:-[a-zA-Z0-9]{2,8})*):(?P<text>[^\[\]\n]+)\]\]")
TAG_START = re.compile(r"\[\[[a-z]{2,3}[-:]", re.I)
LEADING_PAUSE = re.compile(r"^\s*([،؛؟.,;:!?…。！？]+)")


def language_parts(text, default):
    spans = []
    end = 0
    for tag in inline_tags(text, LANGUAGE_TAG):
        spans.append((text[end:tag.start()], default, False))
        spans.append((tag["text"], tag["code"], True))
        end = tag.end()
    spans.append((text[end:], default, False))

    parts = []
    for written, language, tagged in spans:
        if not tagged:
            if inline_tags(written, TAG_START):
                raise ValueError("invalid inline language tag, use [[code:text]]")
            pause = LEADING_PAUSE.match(written)
            if pause and parts:
                previous, previous_language = parts[-1]
                parts[-1] = (previous + pause[1], previous_language)
                written = written[pause.end():]
        if any(char.isalnum() for char in written):
            parts.append((written.strip(), language))
        elif tagged:
            raise ValueError("inline language tags need text with a letter or digit")
    return parts


def generate(model, parts, reference_audio, reference_text):
    import numpy as np
    from audio_io import validate_audio

    languages = model.supported_language_ids()
    resolved = []
    for written, language in parts:
        code = language
        if language is not None and language not in languages:
            code = language.split("-", 1)[0]
            if code not in languages:
                raise ValueError(f"unsupported language code: {language}")
        resolved.append((written, code))

    reference = model.create_voice_clone_prompt(ref_audio=str(reference_audio), ref_text=reference_text)
    boundary = {} if len(resolved) == 1 else dict(pad_duration=0.025, fade_duration=0.025)
    chunks = []
    for written, language in resolved:
        audio, = model.generate(text=written, language=language, voice_clone_prompt=reference, **boundary)
        validate_audio(audio, language or "multilingual text")
        chunks.append(audio)
    return chunks[0] if len(chunks) == 1 else np.concatenate(chunks)


def main():
    parser = argparse.ArgumentParser(description="Read multilingual text with one reference voice (research mode).")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text")
    source.add_argument("--text-file", type=Path, help="UTF-8 input text")
    parser.add_argument("--reference-audio", required=True, type=Path, help="short recording of the narrator")
    parser.add_argument("--reference-text", required=True, help="transcript of the reference recording")
    parser.add_argument("--language", help="language code for untagged text, omit to infer from the input")
    parser.add_argument("--model-dir", default=MODEL_DIR, type=Path, help="local OmniVoice model and audio tokenizer")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--out", required=True, type=Path, help="output WAV file")
    args = parser.parse_args()

    model_dir = args.model_dir.resolve()
    output = args.out.resolve()
    if output.is_relative_to(model_dir):
        parser.error("--out must be outside the model directory")
    for path in (args.text_file, args.reference_audio):
        if path is None:
            continue
        if path.resolve() == output or (path.exists() and output.exists() and path.samefile(output)):
            parser.error("input and output files must be different")
    if not args.reference_audio.is_file() or not args.reference_text.strip():
        parser.error("supply a reference recording and its transcript")
    try:
        text = args.text if args.text_file is None else args.text_file.read_text(encoding="utf-8-sig")
        parts = language_parts(text, args.language)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if not parts:
        parser.error("supply text with at least one letter or digit")

    for relative_path in ("model.safetensors", "audio_tokenizer/model.safetensors"):
        if not (model_dir / relative_path).is_file():
            parser.error(f"missing local model file: {model_dir / relative_path}")
    try:
        import torch
        from omnivoice import OmniVoice
        from audio_io import playback_gain, write_wav
    except ImportError as error:
        parser.error(f"install the multilingual research environment: {error}")

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable, choose --device cpu or check the CUDA runtime")
    try:
        model = OmniVoice.from_pretrained(
            str(model_dir), device_map=args.device, local_files_only=True, use_safetensors=True,
            dtype=torch.float16 if args.device == "cuda" else torch.float32,
        )
        audio = generate(model, parts, args.reference_audio, args.reference_text.strip())
        wave = write_wav(args.out, audio * playback_gain(audio), model.sampling_rate)
    except (OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))

    print(json.dumps({"audio_seconds": len(wave) / model.sampling_rate, "sample_rate": model.sampling_rate}))


if __name__ == "__main__":
    main()
