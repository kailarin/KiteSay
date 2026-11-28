import argparse
import json
import re
import time
from pathlib import Path

import torch

from audio_io import playback_gain, write_wav
from learned_delivery import load_accent
from learned_timing import load_timing
from math_reading import DELIMITED_MATH, SYMBOL_NAMES
from persian_runtime import apply_weights, load_start, mix_voice
from prepare import PersianFrontend, SR
from programming_reading import code_line_markup, code_regions
from pronunciation import CLOSERS, TERMINALS, normalize_verbal_spaces, terminal_marks
from prosody import PROFILES, delivery_profile, infer_style, join_utterances, render_expressive, split_sentences, utterance_gaps


def phonemize(frontend, text, *, preserve_pauses=False):
    if not (any(char.isalnum() for char in text) or text.strip() in SYMBOL_NAMES
            or DELIMITED_MATH.fullmatch(text.strip()) or code_regions(text)):
        raise ValueError("supply text with at least one letter or digit")
    row = frontend.batch([text], preserve_pauses=preserve_pauses)[0]
    if len(row["ipa"]) > 2 * len(row["normalized"]):
        original = row
        retry_text = text.strip() if row.get("structured_spans") else row["normalized"]
        if not retry_text.endswith(("؟", "?", "!", ".", "…")):
            retry_text = retry_text.rstrip("،؛: ") + "."
        row = frontend.batch([retry_text], preserve_pauses=preserve_pauses, no_repeat_ngram_size=12)[0]
        if len(row["ipa"]) > 2 * len(row["normalized"]):
            marks = terminal_marks(original["normalized"])
            sentence = retry_text.rstrip(CLOSERS)
            trial_marks = terminal_marks(sentence)
            if marks and trial_marks and trial_marks != ".":
                trial = frontend.batch([sentence[:-len(trial_marks)] + "."], preserve_pauses=preserve_pauses,
                                       no_repeat_ngram_size=12)[0]
                if len(trial["ipa"]) <= 2 * len(trial["normalized"]):
                    row = {**trial, "normalized": original["normalized"],
                           "ipa": trial["ipa"].rstrip(".?!…") + marks.translate(TERMINALS)}
            if len(row["ipa"]) > 2 * len(row["normalized"]):
                row = frontend.batch([text], preserve_pauses=preserve_pauses, split_clauses=True)[0]
            if len(row["ipa"]) > 2 * len(row["normalized"]):
                raise ValueError("phoneme sequence is unusually long; provide a shorter text segment")
    if "frontend_error" in row:
        raise ValueError(row["frontend_error"])
    return row


def phonemize_with_pauses(frontend, text):
    row = phonemize(frontend, text, preserve_pauses=True)
    parts = re.split(r"([،؛,;])", row["normalized"])
    marks = {"،": ", ", "؛": "; ", ",": ", ", ";": "; "}
    expected = [marks[mark].strip() for mark in parts[1::2]]
    actual = re.findall(r"[,;]", row["ipa"])
    if actual == expected:
        return row
    segments = [piece.strip() for piece in parts[::2]]
    if not expected or not all(segments):
        return row
    if row.get("structured_spans"):
        if len(actual) < len(expected):
            separated = frontend.batch([text], preserve_pauses=True, split_clauses=True)[0]
            if (not separated.get("frontend_error") and len(separated["ipa"]) <= 2 * len(separated["normalized"])
                    and re.findall(r"[,;]", separated["ipa"]) == expected):
                return separated
        return row
    try:
        clauses = [phonemize(frontend, piece)["ipa"].strip() for piece in segments]
    except ValueError:
        return row
    phrases = [clause.rstrip(".,;?! ") + marks[mark] for clause, mark in zip(clauses, parts[1::2])]
    return {**row, "ipa": frontend.validate("".join(phrases) + clauses[-1], frontend.vocab)}


COLLOQUIAL = {
    "نمی‌دانم": "نمی‌دونم", "می‌دانم": "می‌دونم", "می‌دانی": "می‌دونی",
    "می‌خواهی": "می‌خوای", "می‌خواهم": "می‌خوام", "می‌توانی": "می‌تونی",
    "می‌توانم": "می‌تونم", "می‌توانیم": "می‌تونیم", "می‌روم": "می‌رم", "می‌روی": "می‌ری",
    "می‌آیم": "میام", "می‌آیی": "میای", "خوب است": "خوبه", "همین حالا": "همین الان",
}
COLLOQUIAL_WORDS = re.compile(r"(?<![\w\u200c])(?:" + "|".join(map(re.escape, COLLOQUIAL)) + r")(?![\w\u200c])")


def colloquial_text(text):
    def prose(value):
        return COLLOQUIAL_WORDS.sub(lambda match: COLLOQUIAL[match[0]], normalize_verbal_spaces(value))

    parts, start = [], 0
    for region in code_regions(text):
        parts.extend((prose(text[start:region.start]), text[region.start:region.end]))
        start = region.end
    return "".join([*parts, prose(text[start:])])


COLLOQUIAL_PHONES = (
    (r"خونه", r"(?<![^\W\d_])xɒne(?=je|e|[^\w]|$)", "xune"),
    (r"نمی[‌ ]?دونم", r"nemidonæm", "nemidunæm"),
    (r"می[‌ ]?خوای", r"(?<![^\W\d_])mixæj(?![^\W\d_])", "mixɒj"),
    (r"می[‌ ]?ذارمش", r"mizæɾæmæʃ", "mizɒɾæmeʃ"),
)


def colloquial_pronunciation(text, phones, *, clear=False):
    patterns = COLLOQUIAL_PHONES
    if clear:
        patterns += ((r"یه کم", r"(?<![^\W\d_])jekæm", "je kæm"),)
    for written, source, replacement in patterns:
        words = re.findall(r"(?<![\w\u200c])(?:" + written + r")(?![\w\u200c])", text)
        matches = re.findall(source, phones)
        if words and len(words) == len(matches):
            phones = re.sub(source, replacement, phones)
    return phones


def phonemize_for_delivery(frontend, text, *, preserve_pauses, register):
    clear = register == "colloquial-clear"
    colloquial = register != "verbatim"
    spoken = colloquial_text(text) if colloquial else text
    row = (phonemize_with_pauses(frontend, spoken) if preserve_pauses
           else phonemize(frontend, spoken))
    if colloquial:
        ipa = colloquial_pronunciation(row["normalized"], row["ipa"], clear=clear)
        row = {**row, "ipa": frontend.validate(ipa, frontend.vocab)}
    return row


def synthesis_pieces(text, *, split_prose):
    def prose(value):
        return split_sentences(value) if split_prose else [value.strip()] if value.strip() else []

    start = 0
    for region in code_regions(text):
        if region.fenced:
            yield from prose(text[start:region.start])
            yield from (code_line_markup(line, region.language) for line in region.body.splitlines() if line.strip())
            start = region.end
    yield from prose(text[start:])


def utterances(args):
    if args.dialogue:
        turns = json.loads(args.dialogue.read_text(encoding="utf-8"))
        if not isinstance(turns, list) or not 1 <= len(turns) <= 32:
            raise ValueError("dialogue must be a list of 1 to 32 turns")
    else:
        turns = [{"text": args.text}]
    planned = []
    for turn in turns:
        if not isinstance(turn, dict) or turn.keys() - {"text", "style", "intensity"}:
            raise ValueError("each turn accepts text, style and intensity")
        text = turn.get("text")
        style = turn.get("style", args.style)
        intensity = turn.get("intensity", args.intensity)
        if not isinstance(text, str) or not text.strip():
            raise ValueError("supply nonempty dialogue text")
        if style != "auto":
            delivery_profile(style)
        if isinstance(intensity, bool) or not isinstance(intensity, (int, float)) or not 0 <= intensity <= 1.5:
            raise ValueError("intensity must be between zero and 1.5")
        for piece in synthesis_pieces(text, split_prose=style != "neutral" or args.dialogue):
            if len(piece) > 350:
                raise ValueError("each utterance must contain at most 350 characters")
            planned.append((piece, infer_style(piece) if style == "auto" else style, intensity))
    if not planned or len(planned) > 32 or sum(len(piece) for piece, _, _ in planned) > 4200:
        raise ValueError("provide at most 32 utterances and 4,200 characters")
    return planned


def main():
    parser = argparse.ArgumentParser(description="Synthesize a short Persian passage with the Kokoro checkpoint.")
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--source", choices=("base", "reference"), default="base")
    parser.add_argument("--voice-file", type=Path)
    parser.add_argument("--voice-mix", type=float, nargs=2, default=(0.0, 0.0), metavar=("ACOUSTIC", "PROSODY"))
    parser.add_argument("--preserve-pauses", action="store_true", help="preserve commas and semicolons between clauses")
    text_source = parser.add_mutually_exclusive_group(required=True)
    text_source.add_argument("--text")
    text_source.add_argument("--dialogue", type=Path, help="JSON turns containing text and optional style and intensity")
    parser.add_argument("--style", default="neutral", help="auto, " + ", ".join(PROFILES) + ", or two styles joined by +")
    parser.add_argument("--delivery", choices=("classic", "dialogue"), default="classic")
    parser.add_argument("--accent-model", type=Path, help="apply a saved predictor of phrase accent")
    parser.add_argument("--accent-strength", type=float, default=.5)
    parser.add_argument("--timing-model", type=Path)
    parser.add_argument("--timing-strength", type=float, default=.7)
    parser.add_argument("--register", choices=("verbatim", "colloquial", "colloquial-clear"), default="verbatim")
    parser.add_argument("--intensity", type=float, default=0.65)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu","cuda"), default="cpu")
    parser.add_argument("--speed", type=float, default=1.0,
                        help="speech rate from 0.5 to 2.0; 1.0 uses the model's default timing")
    args = parser.parse_args()
    try:
        planned = utterances(args)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    if not 0.5 <= args.speed <= 2.0:
        parser.error("--speed must be between 0.5 and 2.0")
    if not 0 <= args.accent_strength <= 1:
        parser.error("--accent-strength must be between zero and one")
    if not 0 <= args.timing_strength <= 1:
        parser.error("--timing-strength must be between zero and one")
    if not all(0 <= value <= 1 for value in args.voice_mix):
        parser.error("--voice-mix values must be between zero and one")
    if args.voice_file and not any(args.voice_mix):
        parser.error("--voice-file requires a nonzero --voice-mix")

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    frontend = PersianFrontend(args.assets, args.device)
    model, voice, identity = load_start(args.assets, args.device, args.source)
    apply_weights(model, args.checkpoint, identity)
    voice = mix_voice(voice, args.assets, *args.voice_mix, args.voice_file)
    accent = load_accent(args.accent_model, args.device) if args.accent_model else None
    timing = load_timing(args.timing_model, args.device) if args.timing_model else None

    timings = []
    repeats = 4 if len(planned) == 1 else 1
    for repeat in range(repeats):
        start = time.perf_counter()
        try:
            rows = [phonemize_for_delivery(frontend, text, preserve_pauses=args.preserve_pauses, register=args.register)
                    for text, _, _ in planned]
        except ValueError as error:
            parser.error(str(error))
        phonemized = time.perf_counter()
        rendered = [render_expressive(model, voice, {**row, "id": f"input-{i}"}, style=style,
                                      speed=args.speed, intensity=intensity, delivery=args.delivery,
                                      accent=accent, accent_strength=args.accent_strength,
                                      timing=timing, timing_strength=args.timing_strength)
                    for i, (row, (_, style, intensity)) in enumerate(zip(rows, planned))]
        audio = join_utterances([(item[0], turn[1]) for item, turn in zip(rendered, planned)], delivery=args.delivery,
                                gaps=utterance_gaps([turn[0] for turn in planned]))
        if repeat or repeats == 1:
            timings.append(dict(phonemization_s=phonemized-start,
                                acoustic_s=sum(stats["load_free_s"] for _, stats in rendered),
                                total_s=time.perf_counter()-start))
    gain = playback_gain(audio)
    write_wav(args.out, audio * gain, SR)
    print(json.dumps(dict(normalized=" ".join(row["normalized"] for row in rows),
                          ipa=" ".join(row["ipa"] for row in rows), speed=args.speed,
                          styles=[turn[1] for turn in planned], delivery=args.delivery, register=args.register,
                          audio_seconds=len(audio)/SR,
                          peak=max(stats["peak"] for _, stats in rendered),
                          clipped_samples=sum(stats["clipped_samples"] for _, stats in rendered), output_gain=gain,
                          timings=timings),ensure_ascii=False))


if __name__=="__main__":
    main()
