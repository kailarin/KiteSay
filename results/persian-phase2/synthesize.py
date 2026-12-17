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

from audio_io import match_speech_level, speech_level, write_sequence
from decoder_noise import decorrelate_frames
from learned_delivery import load_accent
from learned_timing import load_timing
from math_reading import DELIMITED_MATH, SYMBOL_NAMES
from multilingual import DEFAULT_FOREIGN_CACHE_BYTES, ForeignSpeech, LANGUAGE_TAG, VoiceRouter, spoken_letter, tag_spans
from persian_runtime import REFERENCE, REFERENCE_HASHES, apply_weights, load_start, mix_voice
from prepare import PersianFrontend, ROOT, SR, phone_boundaries
from programming_reading import code_line_markup, code_regions
from pronunciation import CLOSERS, TERMINALS, normalize_verbal_spaces, terminal_marks, written_link_spans
from prosody import (
    DELIVERIES, PROFILES, QUOTE_CLOSE, QUOTE_OPEN, delivery_profile, infer_style, render_expressive, shorten_edges, split_sentences,
    utterance_blocks,
)
from spoken_text import DIGITS, TOKEN, context_spans, notation_tokens, url_spans
from train import digest


UTTERANCE_LIMIT = 350
DOCUMENT_DIVIDER = re.compile(r"([-*_])(?:[ \t]*\1){2,}")
FOREIGN_TRAILING_MARKS = re.compile(r"""^[ \t»”’"')\]]*([،؛：:,.!?؟…！？。]+)""")
FOREIGN_PUNCTUATION = str.maketrans("،؛：؟！？。", ",;:?!?.")
LEADING_CLAUSE_MARKS = re.compile(r"""^[»”’"']*\s*([،,؛;]+)\s*""")
FOREIGN_EZAFE_HEAD = re.compile(r"(?<![\w‌])(?:روی|توی|جلوی|بالای|روبه‌روی|کنار|پشت|زیر|داخل)$")
SHARED_LOCALES = frozenset({"fa", "en-US", "en-GB"})
PERSIAN_LETTER_NAMES = dict(zip(
    "آابپتثجچحخدذرزژسشصضطظعغفقکگلمنوهی",
    "آ الف بِ پِ تِ ثِ جیم چِ حِ خِ دال ذال رِ زِ ژِ سین شین صاد ضاد طا ظا عین غین فِ قاف کاف گاف لام میم نون واو هِ یِ".split(),
    strict=True,
))


def has_spoken_content(text):
    return (any(char.isalnum() for char in text) or text.strip() in SYMBOL_NAMES
            or DELIMITED_MATH.fullmatch(text.strip()) is not None or bool(code_regions(text)))


def phonemize(frontend, text, *, preserve_pauses=False, **options):
    if not has_spoken_content(text):
        raise ValueError("supply text with at least one letter or digit")
    row = frontend.batch([text], preserve_pauses=preserve_pauses, **options)[0]
    if row.get("frontend_error") == "phoneme sequence repeats a phrase absent from the text":
        row = frontend.batch([text], preserve_pauses=preserve_pauses, split_clauses=True, **options)[0]
    if "frontend_error" in row or len(row["ipa"]) > 2 * len(row["normalized"]):
        letter = re.fullmatch(r"([آ-ی])([.؟?!…]*)", text.strip())
        if letter and (name := PERSIAN_LETTER_NAMES.get(letter[1])):
            row = frontend.batch([name + letter[2]], preserve_pauses=preserve_pauses, **options)[0]
    if len(row["ipa"]) > 2 * len(row["normalized"]):
        original = row
        retry_text = text.strip() if row.get("structured_spans") else row["normalized"]
        if not retry_text.endswith(("؟", "?", "!", ".", "…")):
            retry_text = retry_text.rstrip("،؛: ") + "."
        row = frontend.batch([retry_text], preserve_pauses=preserve_pauses, no_repeat_ngram_size=12, **options)[0]
        if len(row["ipa"]) > 2 * len(row["normalized"]):
            marks = terminal_marks(original["normalized"])
            sentence = retry_text.rstrip(CLOSERS)
            trial_marks = terminal_marks(sentence)
            if marks and trial_marks and trial_marks != ".":
                trial = frontend.batch([sentence[:-len(trial_marks)] + "."], preserve_pauses=preserve_pauses,
                                       no_repeat_ngram_size=12, **options)[0]
                if len(trial["ipa"]) <= 2 * len(trial["normalized"]):
                    row = {**trial, "normalized": original["normalized"],
                           "ipa": trial["ipa"].rstrip(".?!…") + marks.translate(TERMINALS)}
            if len(row["ipa"]) > 2 * len(row["normalized"]):
                row = frontend.batch([text], preserve_pauses=preserve_pauses, split_clauses=True, **options)[0]
            if len(row["ipa"]) > 2 * len(row["normalized"]):
                raise ValueError("phoneme sequence is unusually long; provide a shorter text segment")
    if "frontend_error" in row:
        raise ValueError(row["frontend_error"])
    return row


def phonemize_with_pauses(frontend, text, **options):
    row = phonemize(frontend, text, preserve_pauses=True, **options)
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
            separated = frontend.batch([text], preserve_pauses=True, split_clauses=True, **options)[0]
            if (not separated.get("frontend_error") and len(separated["ipa"]) <= 2 * len(separated["normalized"])
                    and re.findall(r"[,;]", separated["ipa"]) == expected):
                return separated
        return row
    try:
        clauses = [phonemize(frontend, piece, preserve_pauses=True, **options) for piece in segments]
    except ValueError:
        return row
    phrases, ezafe_breaks, offset = [], [], 0
    for clause, mark in zip(clauses, [*parts[1::2], None], strict=True):
        ipa = clause["ipa"].strip()
        if mark:
            ipa = ipa.rstrip(".,;?! ") + marks[mark]
        phrases.append(ipa)
        ezafe_breaks.extend(offset + point for point in clause.get("ezafe_breaks", ()))
        offset += len(ipa.replace(" ", ""))
    return {**row, "ipa": frontend.validate("".join(phrases), frontend.vocab), "ezafe_breaks": ezafe_breaks}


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
    (r"خونه(?:‌(?:ام|ات|اش))?", r"(?<![^\W\d_])xɒne(?=je|e|ʔ(?:æm|æt|æʃ)(?![^\W\d_])|[^\w]|$)", "xune"),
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


def count_vowel_boundaries(text, phones):
    """Locate short /e/ between voiceless fricatives across a count boundary."""
    written = re.findall(r"(?<![\w‌])سه\s+(?=[سصثشخف])", text)
    spoken = {match.end() for match in re.finditer(r"(?<!\S)se(?= [sʃxf])", phones)}
    if not written or len(written) != len(spoken):
        return []
    return [point for point, pos in phone_boundaries(phones).items() if pos in spoken]


def phonemize_for_delivery(frontend, text, *, preserve_pauses, register):
    clear = register == "colloquial-clear"
    colloquial = register != "verbatim"
    spoken = colloquial_text(text) if colloquial else text
    options = {"separate_ezafe": True} if clear else {}
    row = (phonemize_with_pauses(frontend, spoken, **options) if preserve_pauses
           else phonemize(frontend, spoken, **options))
    if colloquial:
        ipa = colloquial_pronunciation(row["normalized"], row["ipa"], clear=clear)
        row = {**row, "ipa": frontend.validate(ipa, frontend.vocab)}
    if getattr(frontend, "counted_phrases", False):
        points = count_vowel_boundaries(row["normalized"], row["ipa"])
        if points:
            row = {**row, "count_breaks": points}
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
            tag = LANGUAGE_TAG.match(text, start) if foreign_tags else None
            if tag and tag.end() - start > limit:
                prefix = text[start:tag.start("text")]
                for piece in split_long_piece(tag["text"], limit - len(prefix) - 2):
                    yield f"{prefix}{piece}]]"
                start = tag.end()
                while start < len(text) and text[start].isspace():
                    start += 1
                continue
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
            if not has_spoken_content(piece) or (document is not None and DOCUMENT_DIVIDER.fullmatch(piece)):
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


def spoken_spans(spans):
    for index, span in enumerate(spans):
        written = span.text.strip()
        if span.locale == "fa":
            # A bracket enclosing a foreign span belongs to the language switch.
            if index and spans[index - 1].locale != "fa":
                written = written.lstrip(" \t\r\n)]）］")
            if index + 1 < len(spans) and spans[index + 1].locale != "fa":
                written = written.rstrip(" \t\r\n([（［")
                if FOREIGN_EZAFE_HEAD.search(written):
                    written += "ِ"
        yield span, written


def english_rows(locale, written, vocab, *, document, initialism_start=None):
    # For spelling, use the phonemizer's single-letter dictionary. Respelling
    # the name as a word can change the vowel or cause a second spelling pass.
    token = SimpleNamespace(text=written if initialism_start is not None else
                            spoken_letter(locale, written.translate(FOREIGN_PUNCTUATION)))
    phones, _ = english_phonemizer(locale)(token)
    if not phones or set(phones) - vocab.keys():
        raise ValueError(f"unpronounceable English text for the shared speaker: {written}")
    if len(phones) <= 510:
        row = dict(normalized=written, ipa=phones)
        if initialism_start is not None:
            row["initialism_start"] = initialism_start
        yield row
        return
    if document:
        try:
            pieces = list(split_long_piece(written, max(1, len(written) // 2)))
        except ValueError:
            pass
        else:
            for piece in pieces:
                yield from english_rows(locale, piece, vocab, document=True)
            return
    raise ValueError("phoneme sequence exceeds 510 symbols; shorten the segment")


def routed_turns(router, planned, shared, *, require_shared=False):
    for turn in planned:
        spans = router.plan(turn[0])
        unsupported = next((span.locale for span in spans if span.locale not in SHARED_LOCALES), None)
        if require_shared and unsupported:
            raise ValueError(f"shared speaker does not support {unsupported}")
        yield turn, spans, shared and unsupported is None


def shared_speaker_plan(args, router, planned, frontend, vocab, *, routed=None):
    plans = ((turn, router.plan(turn[0]), True) for turn in planned) if routed is None else routed
    for (source, style, intensity), spans, _ in plans:
        rows = []
        if not any(has_spoken_content(span.text) for span in spans):
            continue
        for span, written in spoken_spans(spans):
            if span.locale == "fa" and rows and args.preserve_pauses:
                if marks := LEADING_CLAUSE_MARKS.match(written):
                    rows[-1]["normalized"] += marks[1]
                    rows[-1]["ipa"] += marks[1].translate(FOREIGN_PUNCTUATION)
                    written = written[marks.end():]
            if span.locale == "fa" and has_spoken_content(written):
                rows.extend(row for _, row in phonemize_plan(
                    frontend, [(written, style, intensity)], preserve_pauses=args.preserve_pauses,
                    register=args.register, split_document=args.text_file is not None))
                continue
            if span.locale in {"en-US", "en-GB"}:
                rows.extend(english_rows(span.locale, written, vocab, document=args.text_file is not None,
                                         initialism_start=span.initialism_start))
                continue
            if span.locale != "fa":
                raise ValueError(f"shared speaker does not support {span.locale}")
            phones = "".join(c for c in written.translate(FOREIGN_PUNCTUATION) if c in vocab)
            if phones:
                rows.append(dict(normalized=written, ipa=phones))
        # Keep a switch inside one decoder pass whenever it fits the acoustic context.
        group = []
        length = 0
        first = True
        for row in rows:
            size = len(row["ipa"])
            if size > 510:
                raise ValueError("phoneme sequence exceeds 510 symbols; shorten the segment")
            if group and length + 1 + size > 510:
                yield combine_shared_rows(group, style, intensity, start=source if first else "")
                first = False
                group, length = [], 0
            length += size + bool(group)
            group.append(row)
        if group:
            yield combine_shared_rows(group, style, intensity, start=source if first else "", end=source)


LETTER_VOWELS = frozenset("AIOQWYaeiouæɑɒɛɔɪʊəʌ")


def letter_transitions(group):
    """Link adjacent vowels inside one spelled token, keeping separate bare vowels distinct."""
    parts, boundaries = [], []
    offset = 0
    for index, row in enumerate(group):
        ipa = row["ipa"]
        token = row.get("initialism_start")
        if index and token is not None and group[index-1].get("initialism_start") == token:
            left = parts[-1]
            right = ipa.lstrip("ˈˌ")
            # A following coda supplies a separate cue to the second name.
            # Retain the stress and spacing for repeated and vowel-only names.
            if (left and len(right) > 1 and left[-1] in LETTER_VOWELS and right[0] in LETTER_VOWELS
                    and left[-1] != right[0] and right[1].isalpha()
                    and right[1] not in LETTER_VOWELS and right[1] != "ː"):
                ipa = right
                boundaries.append(offset)
        parts.append(ipa)
        offset += len(ipa.replace(" ", ""))
    return parts, boundaries


def combine_shared_rows(group, style, intensity, *, start="", end=""):
    written = re.sub(r" +(?=[،؛؟.,;:!?…])", "", " ".join(row["normalized"] for row in group))
    parts, letter_breaks = letter_transitions(group)
    phones = re.sub(r" +(?=[.,;:!?…])", "", " ".join(parts))
    ezafe_breaks, count_breaks, offset = [], [], 0
    for row, part in zip(group, parts, strict=True):
        ezafe_breaks.extend(offset + point for point in row.get("ezafe_breaks", ()))
        count_breaks.extend(offset + point for point in row.get("count_breaks", ()))
        offset += len(part.replace(" ", ""))
    # Normalization strips quotation marks. Preserve them only for gap selection.
    boundary_text = written
    if start.startswith(tuple(QUOTE_OPEN)) and not written.startswith(tuple(QUOTE_OPEN)):
        boundary_text = start[0] + boundary_text
    if end.endswith(tuple(QUOTE_CLOSE)) and not written.endswith(tuple(QUOTE_CLOSE)):
        boundary_text += end[-1]
    result = dict(normalized=written, ipa=phones, ezafe_breaks=ezafe_breaks)
    if count_breaks:
        result["count_breaks"] = count_breaks
    if letter_breaks:
        result["letter_breaks"] = letter_breaks
    return (boundary_text, style, intensity), result


def separate_voice_rows(args, turn, spans, frontend):
    _, style, intensity = turn
    for span, written in spoken_spans(spans):
        if not has_spoken_content(written):
            continue
        if span.locale != "fa":
            yield span, None
            continue
        for _, row in phonemize_plan(frontend, [(written, style, intensity)], preserve_pauses=args.preserve_pauses,
                                     register=args.register, split_document=args.text_file is not None):
            yield span, row


def render_multilingual(args, router, routed, frontend, model, voice, accent, timing, *,
                        cache_bytes=DEFAULT_FOREIGN_CACHE_BYTES):
    styles, metadata, normalized, ipa = [], [], [], []
    clipped = 0

    def render(row, style, intensity):
        nonlocal clipped
        wave, stats = render_expressive(
            model, voice, {**row, "id": f"input-{len(ipa)}"}, style=style, speed=args.speed,
            intensity=intensity, delivery=args.delivery, accent=accent,
            accent_strength=args.accent_strength, timing=timing, timing_strength=args.timing_strength,
            register=args.register, suppress_frame_tones=getattr(args, "suppress_frame_tones", False),
            soften_h_onsets=getattr(args, "soften_h_onsets", False))
        clipped += stats["clipped_samples"]
        normalized.append(row["normalized"])
        ipa.append(row["ipa"])
        return decorrelate_frames(wave) if getattr(args, "reduce_periodicity", False) else wave

    def phrases(foreign):
        for turn, spans, shared in routed:
            text, style, intensity = turn
            metadata.extend({"locale": span.locale, "text": span.text.strip()} for span in spans
                            if has_spoken_content(span.text))
            if shared:
                for delivered, row in shared_speaker_plan(args, router, (), frontend, model.vocab,
                                                          routed=[(turn, spans, shared)]):
                    styles.append(style)
                    yield render(row, style, intensity), style, delivered[0]
                continue
            parts = []
            for span, row in separate_voice_rows(args, turn, spans, frontend):
                if row is not None:
                    parts.append((span, render(row, style, intensity)))
                else:
                    marks = FOREIGN_TRAILING_MARKS.match(text[span.end:])
                    foreign_text = span.text
                    if marks and foreign_text[-1] not in "،؛：:,.!?؟…！？。":
                        foreign_text += marks[1].translate(FOREIGN_PUNCTUATION)
                    parts.append((span, foreign.render(span.locale, foreign_text, args.speed)))
                    normalized.append(span.text)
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
            styles.append(style)
            yield phrase, style, text

    with ForeignSpeech(router.manifest, args.foreign_python, cache_bytes=cache_bytes,
                       cache_directory=args.out.parent) as foreign:
        blocks = utterance_blocks(phrases(foreign), delivery=args.delivery,
                                  quiet_tones=getattr(args, "reduce_quiet_tones", False),
                                  quiet_edges=getattr(args, "quiet_edges", False))
        count, peak, gain = write_sequence(args.out, blocks, SR)
    return dict(normalized=" ".join(normalized), ipa=" ".join(ipa), language_spans=metadata,
                speed=args.speed, styles=styles, delivery=args.delivery, register=args.register,
                audio_seconds=count/SR, peak=peak, clipped_samples=clipped, output_gain=gain,
                speaker_mode="mixed" if any(shared for _, _, shared in routed) else "separate")


def main():
    parser = argparse.ArgumentParser(description="Synthesize a short Persian passage with the Kokoro checkpoint.")
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--profile", type=Path, help="Select a narrator profile and verify its checkpoint")
    parser.add_argument("--checkpoint", type=Path, help="Override the selected narrator with an explicit checkpoint")
    parser.add_argument("--source", choices=("base", "reference"), default="base")
    parser.add_argument("--voice-file", type=Path)
    parser.add_argument("--voice-mix", type=float, nargs=2, default=(0.0, 0.0), metavar=("ACOUSTIC", "PROSODY"))
    noise = parser.add_mutually_exclusive_group()
    noise.add_argument("--reduce-periodicity", action="store_true",
                       help="vary the high-band delay to reduce frame-synchronous tones")
    noise.add_argument("--suppress-frame-tones", nargs="?", const="standard", default=False,
                       choices=("standard", "adaptive"),
                       help="reduce high-band decoder tones; adaptive also treats local 25/50 ms repetition")
    parser.add_argument("--soften-h-onsets", nargs="?", const="standard", default=False,
                        choices=("standard", "enhanced"),
                        help="soften initial /hæ/ hiss; enhanced also reduces residual breath in /hæɾ/")
    parser.add_argument("--reduce-quiet-tones", action="store_true",
                        help="reduce repeating high-band noise in quiet intervals after edge trimming")
    parser.add_argument("--quiet-edges", action="store_true",
                        help="fade repeating low-level noise before and after each sentence")
    parser.add_argument("--no-voice-cleanup", action="store_true",
                        help="skip the narrator's default noise treatments, keeping explicit options")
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
    parser.add_argument("--counted-phrases", action="store_true",
                        help="separate a location from a following counted object")
    parser.add_argument("--spell-initialisms", action="store_true",
                        help="read standalone uppercase English abbreviations letter by letter")
    parser.add_argument("--foreign-default", default="en-US", help="locale for ambiguous Latin text")
    parser.add_argument("--shared-speaker", action=argparse.BooleanOptionalAction,
                        help="read Persian and English with one voice and one acoustic model")
    parser.add_argument("--foreign-python", type=Path,
                        default=Path(__file__).resolve().parents[2] / ".venv/bin/python",
                        help="Python executable with the local ONNX voice runtime")
    parser.add_argument("--foreign-cache-bytes", type=int, default=DEFAULT_FOREIGN_CACHE_BYTES,
                        help="RAM budget for reused foreign audio segments (default: 16 MiB, 0: spill all to disk)")
    parser.add_argument("--device", choices=("cpu","cuda"), default="cpu")
    parser.add_argument("--speed", type=float, default=1.0,
                        help="speech rate from 0.5 to 2.0; 1.0 uses the model's default timing")
    args = parser.parse_args()
    speaker_override = args.shared_speaker
    expected_checkpoint = None
    profile_path = None
    if args.profile and args.checkpoint:
        parser.error("--profile and --checkpoint are mutually exclusive")
    if args.checkpoint is None:
        phase = Path(__file__).resolve().parent
        profile_path = args.profile or phase / "evaluation-selected-voice-confirmation/voice-one.json"
        profile = json.loads(profile_path.read_text(encoding="utf-8"))
        for key in ("checkpoint", "voice_file", "accent_model", "timing_model", "foreign_voices"):
            profile[key] = phase.parents[1] / profile[key]
        expected_checkpoint = profile["checkpoint_sha256"]
        for key in ("sample_rate", "checkpoint_sha256"):
            del profile[key]
        if args.no_voice_cleanup or args.reduce_periodicity:
            for key in ("suppress_frame_tones", "soften_h_onsets", "reduce_quiet_tones", "quiet_edges"):
                profile.pop(key, None)
        parser.set_defaults(**profile)
        args = parser.parse_args()
        local_files = [args.checkpoint, args.voice_file, args.accent_model, args.timing_model, args.foreign_voices]
        if args.source == "reference":
            local_files.extend(REFERENCE / name for name in REFERENCE_HASHES)
        missing = [str(path) for path in local_files if path is not None and not path.is_file()]
        if missing:
            parser.error("install the assets required by the selected narrator profile\nmissing:\n  "
                         + "\n  ".join(missing))
    if args.spell_initialisms and not args.foreign_voices:
        parser.error("--spell-initialisms requires --foreign-voices")
    if args.shared_speaker and not args.foreign_voices:
        parser.error("--shared-speaker requires --foreign-voices for language routing")
    output = args.out.resolve()
    inputs = (args.text_file, args.dialogue, args.checkpoint, args.voice_file, args.accent_model, args.timing_model,
              args.foreign_voices, args.foreign_python if args.foreign_voices else None,
              profile_path, args.assets, ROOT / "models")
    try:
        router = (VoiceRouter(args.foreign_voices, args.foreign_default, spell_initialisms=args.spell_initialisms)
                  if args.foreign_voices else None)
        if router:
            inputs += tuple(router.asset_paths())
        for path in inputs:
            if path is None:
                continue
            if (path.resolve() == output or (path.is_dir() and output.is_relative_to(path.resolve()))
                    or (output.exists() and path.exists() and output.samefile(path))):
                parser.error("input files and WAV output must use different paths, including model assets")
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.error(str(error))
    try:
        planned = utterances(args)
        routed = list(routed_turns(router, planned, args.shared_speaker, require_shared=speaker_override is True)) if router else None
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
    if args.foreign_cache_bytes < 0:
        parser.error("--foreign-cache-bytes cannot be negative")
    if expected_checkpoint:
        try:
            if digest(args.checkpoint) != expected_checkpoint:
                parser.error("selected narrator checkpoint does not match the voice profile")
        except OSError as error:
            parser.error(str(error))

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    frontend = PersianFrontend(args.assets, args.device, counted_phrases=args.counted_phrases)
    model, voice, identity = load_start(args.assets, args.device, args.source)
    apply_weights(model, args.checkpoint, identity)
    voice = mix_voice(voice, args.assets, *args.voice_mix, args.voice_file)
    accent = load_accent(args.accent_model, args.device) if args.accent_model else None
    timing = load_timing(args.timing_model, args.device) if args.timing_model else None

    if router and not all(shared for _, _, shared in routed):
        try:
            result = render_multilingual(args, router, routed, frontend, model, voice, accent, timing,
                                         cache_bytes=args.foreign_cache_bytes)
        except (ValueError, OSError) as error:
            parser.error(str(error))
        print(json.dumps(result, ensure_ascii=False))
        return

    start = time.perf_counter()
    phonemization_s = 0.0
    normalized, ipa, styles, measurements = [], [], [], []

    def phrases():
        nonlocal phonemization_s
        delivered = (shared_speaker_plan(args, router, planned, frontend, model.vocab, routed=routed)
                     if args.shared_speaker else
                     phonemize_plan(frontend, planned, preserve_pauses=args.preserve_pauses,
                                    register=args.register, split_document=args.text_file is not None))
        started = time.perf_counter()
        for i, ((text, style, intensity), row) in enumerate(delivered):
            phonemization_s += time.perf_counter() - started
            audio, stats = render_expressive(
                model, voice, {**row, "id": f"input-{i}"}, style=style, speed=args.speed, intensity=intensity,
                delivery=args.delivery, accent=accent, accent_strength=args.accent_strength,
                timing=timing, timing_strength=args.timing_strength, register=args.register,
                suppress_frame_tones=args.suppress_frame_tones, soften_h_onsets=args.soften_h_onsets)
            normalized.append(row["normalized"])
            ipa.append(row["ipa"])
            styles.append(style)
            measurements.append(stats)
            yield decorrelate_frames(audio) if args.reduce_periodicity else audio, style, text
            started = time.perf_counter()

    try:
        blocks = utterance_blocks(phrases(), delivery=args.delivery, quiet_tones=args.reduce_quiet_tones,
                                  quiet_edges=args.quiet_edges)
        count, _, gain = write_sequence(args.out, blocks, SR)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    timings = [dict(phonemization_s=phonemization_s,
                    acoustic_s=sum(stats["load_free_s"] for stats in measurements),
                    total_s=time.perf_counter()-start)]
    print(json.dumps(dict(normalized=" ".join(normalized), ipa=" ".join(ipa), speed=args.speed,
                          styles=styles, delivery=args.delivery, register=args.register, audio_seconds=count/SR,
                          peak=max(stats["peak"] for stats in measurements),
                          clipped_samples=sum(stats["clipped_samples"] for stats in measurements), output_gain=gain,
                          timings=timings, **({"speaker_mode": "shared"} if args.shared_speaker else {})),
                     ensure_ascii=False))


if __name__=="__main__":
    main()
