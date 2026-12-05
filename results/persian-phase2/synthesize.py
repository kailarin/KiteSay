import argparse
from bisect import bisect_right
from functools import lru_cache
import json
import re
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from audio_io import match_speech_level, playback_gain, speech_level, write_wav
from learned_delivery import load_accent
from learned_timing import load_timing
from math_reading import DELIMITED_MATH, SYMBOL_NAMES
from multilingual import ForeignSpeech, VoiceRouter, spoken_letter, tag_spans
from persian_runtime import apply_weights, load_start, mix_voice
from prepare import PersianFrontend, SR
from programming_reading import code_line_markup, code_regions
from pronunciation import CLOSERS, TERMINALS, normalize_verbal_spaces, terminal_marks, written_link_spans
from prosody import (
    DELIVERIES, PROFILES, delivery_profile, infer_style, join_utterances, render_expressive, shorten_edges, split_sentences,
    utterance_gaps,
)
from spoken_text import DIGITS, TOKEN, context_spans, notation_tokens, url_spans


UTTERANCE_LIMIT = 350
DOCUMENT_DIVIDER = re.compile(r"([-*_])(?:[ \t]*\1){2,}")
FOREIGN_TRAILING_MARKS = re.compile(r"""^[ \t»”’"')\]]*([،؛：:,.!?؟…！？。]+)""")
FOREIGN_PUNCTUATION = str.maketrans("،؛：؟！？。", ",;:?!?.")


def has_spoken_content(text):
    return (any(char.isalnum() for char in text) or text.strip() in SYMBOL_NAMES
            or DELIMITED_MATH.fullmatch(text.strip()) is not None or bool(code_regions(text)))


def phonemize(frontend, text, *, preserve_pauses=False):
    if not has_spoken_content(text):
        raise ValueError("supply text with at least one letter or digit")
    row = frontend.batch([text], preserve_pauses=preserve_pauses)[0]
    if row.get("frontend_error") == "phoneme sequence repeats a phrase absent from the text":
        row = frontend.batch([text], preserve_pauses=preserve_pauses, split_clauses=True)[0]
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
        clauses = [phonemize(frontend, piece, preserve_pauses=True)["ipa"].strip() for piece in segments]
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


def synthesis_pieces(text, *, split_prose, foreign_tags=False):
    def prose(value):
        if split_prose:
            return split_sentences(value, protected_spans=tag_spans(value) if foreign_tags else ())
        return [value.strip()] if value.strip() else []

    start = 0
    for region in code_regions(text):
        if region.fenced:
            yield from prose(text[start:region.start])
            yield from (code_line_markup(line, region.language) for line in region.body.splitlines() if line.strip())
            start = region.end
    yield from prose(text[start:])


def split_long_piece(text, limit=UTTERANCE_LIMIT, *, foreign_tags=False):
    """Split prose without cutting a number, term, URL, formula or code span."""
    if len(text) <= limit:
        yield text
        return
    digits = text.translate(DIGITS)
    tokens = tuple(TOKEN.finditer(digits))
    protected = [match.span() for match in tokens if match.lastgroup != "url"]
    protected.extend(url_spans(tokens))
    evidence = context_spans(digits, tokens)
    protected.extend((start, end) for start, end, _, _ in notation_tokens(digits, tokens, str,
                                                                         context_bounds=evidence))
    protected.extend(evidence)
    protected.extend(written_link_spans(text))
    if foreign_tags:
        protected.extend(tag_spans(text))
    protected.extend((region.start, region.end) for region in code_regions(digits))
    protected.extend(match.span() for match in DELIMITED_MATH.finditer(digits))
    bounds = sorted(protected)
    cuts = []
    right = 0
    spans = iter(bounds)
    active = next(spans, None)
    for match in re.finditer(r"\s+", text):
        cut = match.start()
        while active is not None and active[0] < cut:
            right = max(right, active[1])
            active = next(spans, None)
        if cut and cut >= right:
            cuts.append((cut, match.end(), text[cut - 1] in "،؛,;:—"))

    positions = [cut[0] for cut in cuts]
    start = 0
    while len(text) - start > limit:
        first = bisect_right(positions, start)
        last = bisect_right(positions, start + limit, lo=first)
        candidates = cuts[first:last]
        if not candidates:
            raise ValueError("a document segment is too long to split without cutting protected text")
        preferred = [cut for cut in candidates if cut[2] and cut[0] - start >= limit // 2]
        left, end, _ = (preferred or candidates)[-1]
        yield text[start:left]
        start = end
    if start < len(text):
        yield text[start:]


def utterances(args):
    document = getattr(args, "text_file", None)
    foreign_tags = bool(getattr(args, "foreign_voices", None))
    if args.dialogue:
        turns = json.loads(args.dialogue.read_text(encoding="utf-8"))
        if not isinstance(turns, list) or not 1 <= len(turns) <= 32:
            raise ValueError("dialogue must be a list of 1 to 32 turns")
    elif document is not None:
        turns = [{"text": document.read_text(encoding="utf-8-sig")}]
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
        for piece in synthesis_pieces(text, split_prose=style != "neutral" or args.dialogue or document,
                                     foreign_tags=foreign_tags):
            if document is not None and (DOCUMENT_DIVIDER.fullmatch(piece) or not has_spoken_content(piece)):
                continue
            if document is None and len(piece) > UTTERANCE_LIMIT:
                raise ValueError(f"each utterance must contain at most {UTTERANCE_LIMIT} characters")
            for chunk in split_long_piece(piece, foreign_tags=foreign_tags) if document is not None else (piece,):
                planned.append((chunk, infer_style(chunk) if style == "auto" else style, intensity))
    if not planned:
        raise ValueError("no readable utterances were found")
    if document is None and (len(planned) > 32 or sum(len(piece) for piece, _, _ in planned) > 4200):
        raise ValueError("provide at most 32 utterances and 4,200 characters")
    return planned


def phonemize_plan(frontend, planned, *, preserve_pauses, register, split_document=False):
    for text, style, intensity in planned:
        try:
            row = phonemize_for_delivery(frontend, text, preserve_pauses=preserve_pauses, register=register)
        except ValueError as error:
            if not split_document or not str(error).startswith("phoneme sequence"):
                raise
            try:
                pieces = list(split_long_piece(text, max(1, len(text) // 2)))
            except ValueError:
                raise error from None
            retry = [(piece, style, intensity) for piece in pieces]
            yield from phonemize_plan(frontend, retry, preserve_pauses=preserve_pauses,
                                      register=register, split_document=True)
        else:
            yield (text, style, intensity), row


@lru_cache(maxsize=2)
def english_phonemizer(locale):
    from misaki.espeak import EspeakFallback
    return EspeakFallback(british=locale == "en-GB")


def shared_speaker_plan(args, router, planned, frontend, vocab):
    for text, style, intensity in planned:
        rows = []
        spans = router.plan(text)
        if not any(has_spoken_content(span.text) for span in spans):
            continue
        for span in spans:
            written = span.text.strip()
            if span.locale == "fa" and has_spoken_content(written):
                rows.extend(row for _, row in phonemize_plan(
                    frontend, [(written, style, intensity)], preserve_pauses=args.preserve_pauses,
                    register=args.register, split_document=args.text_file is not None))
                continue
            if span.locale == "fa":
                phones = "".join(c for c in written.translate(FOREIGN_PUNCTUATION) if c in vocab)
            elif span.locale in {"en-US", "en-GB"}:
                token = SimpleNamespace(text=spoken_letter(span.locale, written.translate(FOREIGN_PUNCTUATION)))
                phones, _ = english_phonemizer(span.locale)(token)
                if not phones or set(phones) - vocab.keys():
                    raise ValueError(f"unpronounceable English text for the shared speaker: {written}")
            else:
                raise ValueError(f"shared speaker does not support {span.locale}")
            if phones:
                rows.append(dict(normalized=written, ipa=phones))
        # Keep a switch inside one decoder pass whenever it fits the acoustic context.
        group = []
        length = 0
        for row in rows:
            size = len(row["ipa"])
            if size > 510:
                raise ValueError("phoneme sequence exceeds 510 symbols; shorten the segment")
            if group and length + 1 + size > 510:
                yield combine_shared_rows(group, style, intensity)
                group, length = [], 0
            length += size + bool(group)
            group.append(row)
        if group:
            yield combine_shared_rows(group, style, intensity)


def combine_shared_rows(group, style, intensity):
    written = re.sub(r" +(?=[،؛؟.,;:!?…])", "", " ".join(row["normalized"] for row in group))
    phones = re.sub(r" +(?=[.,;:!?…])", "", " ".join(row["ipa"] for row in group))
    return (written, style, intensity), dict(normalized=written, ipa=phones)


def render_multilingual(args, router, planned, frontend, model, voice, accent, timing):
    phrases, metadata, normalized, ipa, stats = [], [], [], [], []
    with ForeignSpeech(router.manifest, args.foreign_python) as foreign:
        for text, style, intensity in planned:
            parts = []
            spans = router.plan(text)
            for span in spans:
                if not has_spoken_content(span.text):
                    continue
                if span.locale == "fa":
                    for _, row in phonemize_plan(
                            frontend, [(span.text.strip(), style, intensity)], preserve_pauses=args.preserve_pauses,
                            register=args.register, split_document=args.text_file is not None):
                        wave, measured = render_expressive(
                            model, voice, {**row, "id": f"input-{len(stats)}"}, style=style, speed=args.speed,
                            intensity=intensity, delivery=args.delivery, accent=accent,
                            accent_strength=args.accent_strength, timing=timing, timing_strength=args.timing_strength)
                        parts.append((span, wave))
                        stats.append(measured)
                        normalized.append(row["normalized"])
                        ipa.append(row["ipa"])
                else:
                    marks = FOREIGN_TRAILING_MARKS.match(text[span.end:])
                    foreign_text = span.text
                    if marks and foreign_text[-1] not in "،؛：:,.!?؟…！？。":
                        foreign_text += marks[1].translate(FOREIGN_PUNCTUATION)
                    parts.append((span, foreign.render(span.locale, foreign_text, args.speed)))
                    normalized.append(span.text)
                metadata.append({"locale": span.locale, "text": span.text.strip()})
            if not parts:
                continue
            if any(span.locale != "fa" for span, _ in parts):
                persian_levels = [speech_level(wave, SR) for span, wave in parts
                                  if span.locale == "fa" and len(wave) >= SR // 3]
                target = float(np.clip(np.median(persian_levels), .06, .14)) if persian_levels else .1
                parts = [(span, match_speech_level(wave, SR, target) if span.locale != "fa" else wave)
                         for span, wave in parts]
            if len(parts) == 1:
                phrase = parts[0][1]
            else:
                previous, first = parts[0]
                layers = [shorten_edges(first)]
                for span, part in parts[1:]:
                    boundary = previous.text.rstrip()[-1:] + text[previous.end:span.start] + span.text.lstrip()[:1]
                    pause = .08 if any(mark in boundary for mark in "،؛:,.!?؟…") else .035
                    layers.extend((np.zeros(round(SR * pause), dtype=np.float32), shorten_edges(part)))
                    previous = span
                phrase = np.concatenate(layers)
            phrases.append((phrase, style, text))
    if not phrases:
        raise ValueError("no readable utterances")
    audio = join_utterances([(wave, style) for wave, style, _ in phrases], delivery=args.delivery,
                            gaps=utterance_gaps([text for _, _, text in phrases]))
    gain = playback_gain(audio)
    write_wav(args.out, audio * gain, SR)
    return dict(normalized=" ".join(normalized), ipa=" ".join(ipa), language_spans=metadata,
                speed=args.speed, styles=[style for _, style, _ in phrases], delivery=args.delivery,
                register=args.register, audio_seconds=len(audio)/SR, peak=float(np.max(np.abs(audio))),
                clipped_samples=int(np.count_nonzero(np.abs(audio * gain) >= 1)), output_gain=gain)


def main():
    parser = argparse.ArgumentParser(description="Synthesize a short Persian passage with the Kokoro checkpoint.")
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--checkpoint", type=Path, help="Override the selected narrator with an explicit checkpoint")
    parser.add_argument("--source", choices=("base", "reference"), default="base")
    parser.add_argument("--voice-file", type=Path)
    parser.add_argument("--voice-mix", type=float, nargs=2, default=(0.0, 0.0), metavar=("ACOUSTIC", "PROSODY"))
    parser.add_argument("--preserve-pauses", action="store_true", help="preserve commas and semicolons between clauses")
    text_source = parser.add_mutually_exclusive_group(required=True)
    text_source.add_argument("--text")
    text_source.add_argument("--text-file", type=Path, help="UTF-8 prose or code document, split at safe boundaries")
    text_source.add_argument("--dialogue", type=Path, help="JSON turns containing text and optional style and intensity")
    parser.add_argument("--style", default="neutral", help="auto, " + ", ".join(PROFILES) + ", or two styles joined by +")
    parser.add_argument("--delivery", choices=tuple(DELIVERIES), default="classic")
    parser.add_argument("--accent-model", type=Path, help="apply a saved predictor of phrase accent")
    parser.add_argument("--accent-strength", type=float, default=.5)
    parser.add_argument("--timing-model", type=Path)
    parser.add_argument("--timing-strength", type=float, default=.7)
    parser.add_argument("--register", choices=("verbatim", "colloquial", "colloquial-clear"), default="verbatim")
    parser.add_argument("--intensity", type=float, default=0.65)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--foreign-voices", type=Path,
                        help="local voice manifest; enables language switches and inline [[locale:text]]")
    parser.add_argument("--foreign-default", default="en-US", help="locale for ambiguous Latin text")
    parser.add_argument("--shared-speaker", action="store_true",
                        help="read Persian and English with one voice and one acoustic model")
    parser.add_argument("--foreign-python", type=Path,
                        default=Path(__file__).resolve().parents[2] / ".venv/bin/python",
                        help="Python executable with the local ONNX voice runtime")
    parser.add_argument("--device", choices=("cpu","cuda"), default="cpu")
    parser.add_argument("--speed", type=float, default=1.0,
                        help="speech rate from 0.5 to 2.0; 1.0 uses the model's default timing")
    args = parser.parse_args()
    if args.checkpoint is None:
        phase = Path(__file__).resolve().parent
        profile = json.loads((phase / "evaluation-selected-voice-confirmation/voice-one.json").read_text())
        for key in ("checkpoint", "voice_file", "accent_model", "timing_model", "foreign_voices"):
            profile[key] = phase.parents[1] / profile[key]
        for key in ("sample_rate", "checkpoint_sha256"):
            del profile[key]
        parser.set_defaults(**profile)
        args = parser.parse_args()
    if args.shared_speaker and not args.foreign_voices:
        parser.error("--shared-speaker requires --foreign-voices for language routing")
    output = args.out.resolve()
    inputs = (args.text_file, args.dialogue, args.checkpoint, args.voice_file, args.accent_model, args.timing_model,
              args.foreign_voices)
    try:
        router = VoiceRouter(args.foreign_voices, args.foreign_default) if args.foreign_voices else None
        if router:
            inputs += tuple(router.asset_paths())
        for path in inputs:
            if path is None:
                continue
            if path.resolve() == output or (output.exists() and path.exists() and output.samefile(path)):
                parser.error("input files and WAV output must use different paths")
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.error(str(error))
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

    if router and not args.shared_speaker:
        try:
            result = render_multilingual(args, router, planned, frontend, model, voice, accent, timing)
        except (ValueError, OSError) as error:
            parser.error(str(error))
        print(json.dumps(result, ensure_ascii=False))
        return

    timings = []
    repeats = 4 if len(planned) == 1 and not args.shared_speaker else 1
    for repeat in range(repeats):
        start = time.perf_counter()
        try:
            delivered = (list(shared_speaker_plan(args, router, planned, frontend, model.vocab))
                         if args.shared_speaker else
                         list(phonemize_plan(frontend, planned, preserve_pauses=args.preserve_pauses,
                                             register=args.register, split_document=args.text_file is not None)))
            if not delivered:
                raise ValueError("no readable utterances")
        except ValueError as error:
            parser.error(str(error))
        phonemized = time.perf_counter()
        actual, rows = zip(*delivered, strict=True)
        rendered = [render_expressive(model, voice, {**row, "id": f"input-{i}"}, style=style,
                                      speed=args.speed, intensity=intensity, delivery=args.delivery,
                                      accent=accent, accent_strength=args.accent_strength,
                                      timing=timing, timing_strength=args.timing_strength)
                    for i, (row, (_, style, intensity)) in enumerate(zip(rows, actual, strict=True))]
        audio = join_utterances([(item[0], turn[1]) for item, turn in zip(rendered, actual, strict=True)],
                                delivery=args.delivery, gaps=utterance_gaps([turn[0] for turn in actual]))
        if repeat or repeats == 1:
            timings.append(dict(phonemization_s=phonemized-start,
                                acoustic_s=sum(stats["load_free_s"] for _, stats in rendered),
                                total_s=time.perf_counter()-start))
    gain = playback_gain(audio)
    write_wav(args.out, audio * gain, SR)
    print(json.dumps(dict(normalized=" ".join(row["normalized"] for row in rows),
                          ipa=" ".join(row["ipa"] for row in rows), speed=args.speed,
                          styles=[turn[1] for turn in actual], delivery=args.delivery, register=args.register,
                          audio_seconds=len(audio)/SR,
                          peak=max(stats["peak"] for _, stats in rendered),
                          clipped_samples=sum(stats["clipped_samples"] for _, stats in rendered), output_gain=gain,
                          timings=timings, **({"speaker_mode": "shared"} if args.shared_speaker else {})),
                     ensure_ascii=False))


if __name__=="__main__":
    main()
