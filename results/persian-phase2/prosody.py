import math
from itertools import chain
import re
import time
import unicodedata
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from audio_io import validate_audio
from learned_delivery import apply_accent
from learned_timing import apply_timing
from prepare import SR, phone_boundaries
from math_reading import DELIMITED_MATH
from spoken_text import DIGITS, TOKEN, url_spans
from programming_reading import code_expression_spans, code_regions
from train import features, render


AM_WORD_BREAK = re.compile(r"æm (?=[^\W\d_])")
AM_WORD_BREAK_FRAMES = 2
KARDAM_ENDING = re.compile(r"kæɾd(æ)m(?![^\W\d_])")
EZAFE_GLIDE = re.compile(r"eje (?=[^\W\d_])")


@dataclass(frozen=True)
class Profile:
    rate: float
    pitch_range: float
    pitch: tuple[float, ...]
    level: tuple[float, ...]
    phrase_end: float = 1.0
    pause: float = 1.0


# Pitch in semitones and level in dB at the start, three interior points and the end.
PROFILES = {
    "neutral": Profile(1, 1, (0, 0, 0, 0, 0), (0, 0, 0, 0, 0)),
    "conversational": Profile(1.02, 1.10, (0, .5, -.35, .35, -.65), (-.4, .4, 0, .35, -.5), 1.04),
    "question": Profile(1.00, 1.06, (0, .3, -.55, 1.35, 3.6), (0, 0, -.35, .15, .6), 1.12),
    "wh-question": Profile(1.00, 1.08, (1.1, 1.5, .35, -.15, -.85), (.1, .7, 0, -.1, -.35), 1.05),
    "surprise": Profile(1.04, 1.20, (2.7, 3.1, 1.15, -.2, -.75), (1.1, 1.3, .4, 0, -.5), 1.05),
    "anger": Profile(1.08, 1.02, (1.25, 1.55, .85, .8, -1.4), (1.2, 1.9, 1.2, 1.25, -.25), .96, .80),
    "joy": Profile(1.07, 1.19, (1.05, 2.1, .65, 1.75, .35), (.4, 1.1, .35, .9, -.2), 1.04, .86),
    "sadness": Profile(.89, .80, (-.5, -.7, -1.2, -1.5, -1.9), (-.95, -.85, -1.2, -1.7, -2.2), 1.12, 1.23),
    "fear": Profile(1.04, 1.20, (1.5, .45, 1.9, .55, 1.3), (.1, -.4, .55, -.45, -.1), 1.08, 1.13),
    "calm": Profile(.92, .87, (-.3, .15, -.2, -.25, -.95), (-.55, 0, -.35, -.5, -1.1), 1.09, 1.12),
    "emphasis": Profile(.98, 1.12, (0, .15, .8, 1.6, -.45), (0, .15, .65, 1.5, -.15), 1.12),
    "hesitation": Profile(.94, .99, (.25, -.4, .6, -.25, 1.0), (-.15, -.6, .05, -.65, -.15), 1.12, 1.36),
}


DIALOGUE_PROFILES = {
    **PROFILES,
    "conversational": Profile(1.04, 1.16, (.25, 1.45, -.7, .85, -1.35), (.15, 1.1, -.45, .8, -.9), 1.10, 1.14),
    "question": Profile(.98, 1.10, (-.1, .4, -.7, 2.75, 5.5), (-.2, .2, -.6, .75, 1.2), 1.25, 1.05),
    "wh-question": Profile(1.02, 1.13, (2.1, 2.55, 0, -1.25, -1.1), (.35, 1.15, 0, -.55, -.4), 1.12),
    "surprise": Profile(1.03, 1.30, (3.2, 4.6, 1.5, -.7, -1.2), (1.4, 2.0, .3, -.15, -.8), 1.10, 1.15),
    "anger": Profile(1.12, .85, (2.8, 2.4, 1.10, .25, -3.2), (2.4, 2.65, 1.6, 1.25, -.4), .88, .78),
    "joy": Profile(1.09, 1.26, (1.0, 3.3, .95, 2.45, .4), (.65, 1.6, .3, 1.05, -.45), 1.08, .94),
    "sadness": Profile(.86, .78, (-.65, -1.05, -1.6, -1.95, -2.5), (-.85, -1.1, -1.55, -2.05, -2.6), 1.17, 1.28),
    "calm": Profile(.92, .84, (-.55, .10, -.45, -.6, -1.45), (-.7, .15, -.4, -.8, -1.35), 1.13, 1.18),
}

NARRATION_PROFILES = {
    **DIALOGUE_PROFILES,
    "conversational": Profile(1.02, 1.06, (.08, .14, .10, -.10, -.85), (0, .15, .12, 0, -.45), 1.05, 1),
    "question": Profile(.99, 1.06, (0, .2, -.25, 1.3, 3.2), (0, 0, -.1, .2, .4), 1.12, 1.05),
    "wh-question": Profile(1, 1.07, (.7, 1.2, .2, -.50, -.8), (.2, .5, 0, -.12, -.3), 1.08, 1.05),
}

DELIVERIES = {"classic": PROFILES, "dialogue": DIALOGUE_PROFILES, "narration": NARRATION_PROFILES}

def delivery_profile(style, delivery="classic"):
    if not isinstance(style, str):
        raise ValueError("style must be text")
    if delivery not in DELIVERIES:
        raise ValueError("unknown delivery profile")
    profiles = DELIVERIES[delivery]
    names = style.split("+")
    if len(names) > 2 or len(set(names)) != len(names) or any(name not in profiles for name in names):
        raise ValueError(f"unknown style: {style}")
    first = profiles[names[0]]
    if len(names) == 1:
        return first
    second = profiles[names[1]]
    return Profile((first.rate + second.rate) / 2, (first.pitch_range + second.pitch_range) / 2,
                   tuple((a + b) / 2 for a, b in zip(first.pitch, second.pitch)),
                   tuple((a + b) / 2 for a, b in zip(first.level, second.level)),
                   (first.phrase_end + second.phrase_end) / 2, (first.pause + second.pause) / 2)


QUESTION_WORDS = frozenset("چرا کجا کدام کدوم چطور چگونه چقدر چه چی کی چند چجوری".split())
QUOTE_OPEN = '«“"'
QUOTE_CLOSE = '»”"'
END_CLOSERS = QUOTE_CLOSE + ")]}"
QUOTE_PAIRS = dict(zip(QUOTE_OPEN, QUOTE_CLOSE, strict=True))
SENTENCE_BOUNDARY = re.compile(r'[؟?!！…]+[»”"\)\]}]*|\.+[»”"\)\]}]*(?=\s|$)|\n+')
PAUSE_FRAMES = {",": 3, ";": 5, ":": 3, "—": 3, "…": 6}


def infer_style(text):
    text = text.strip().rstrip(END_CLOSERS).strip()
    if re.search(r"[؟?]\s*[!！]$|[!！]\s*[؟?]$", text):
        return "surprise"
    if text.endswith(("؟", "?")):
        plain = "".join(char for char in text if not unicodedata.combining(char))
        words = re.findall(r"[^\W\d_]+", plain)
        return "wh-question" if "آیا" not in words[:3] and QUESTION_WORDS.intersection(words) else "question"
    if re.match(r"^(?:وای|عجب)(?:[\s،!]|$)", text):
        return "surprise"
    if re.match(r"^(?:تبریک|آفرین|چه عالی)(?:[\s،!]|$)", text):
        return "joy"
    return "emphasis" if text.endswith(("!", "！")) else "conversational"


def token_scales(phones, profile, intensity, device):
    scale = torch.ones(len(phones) + 2, device=device)
    lexical = [i for i, phone in enumerate(phones, 1) if phone.isalpha() or phone == "ʔ"]
    for i in lexical[-4:]:
        scale[i] = 1 + (profile.phrase_end - 1) * intensity
    for i, phone in enumerate(phones, 1):
        if phone in PAUSE_FRAMES:
            scale[i] = 1 + (profile.pause - 1) * intensity
    return scale


def minimum_pauses(durations, phones):
    floors = durations.new_tensor([0, *(PAUSE_FRAMES.get(phone, 0) for phone in phones), 0])
    return torch.maximum(durations, floors)


def am_word_breaks(phones):
    # Match the space token's position after accounting for the leading token.
    return [match.end() for match in AM_WORD_BREAK.finditer(phones)]


def kardam_endings(phones):
    return [match.start(1) + 1 for match in KARDAM_ENDING.finditer(phones)]


def contour(points, phase):
    phase = phase * (len(points) - 1)
    index = phase.long().clamp(max=len(points)-2)
    blend = phase - index
    blend = blend.square() * (3 - 2 * blend)
    values = phase.new_tensor(points)
    return torch.lerp(values[index], values[index+1], blend)


def change_pitch(f0, profile, intensity, *, max_shift=5):
    active = (f0[0] >= 55) & (f0[0] <= 440)
    voiced = active.nonzero().flatten()
    if voiced.numel() < 3:
        return f0, torch.linspace(0, 1, f0.shape[-1], device=f0.device), {}
    frame = torch.arange(f0.shape[-1], device=f0.device, dtype=f0.dtype)
    phase = ((frame - voiced[0]) / (voiced[-1] - voiced[0])).clamp(0, 1)
    middle = f0[0, active].median()
    side = (f0.clamp_min(1.0) / middle).log2().clamp(-1, 1)
    shift = intensity * (contour(profile.pitch, phase) + 12 * side * (profile.pitch_range - 1))
    shift = shift.clamp(-max_shift, max_shift)
    result = torch.where(active[None, :], f0 * torch.exp2(shift / 12), f0)
    return result, phase, dict(pitch_shift_median_st=float(shift[0, active].median()),
                               pitch_shift_start_st=float(shift[0, voiced[0]]),
                               pitch_shift_end_st=float(shift[0, voiced[-1]]))


def render_expressive(model, voice, row, *, style, speed, intensity, delivery="classic", accent=None, accent_strength=.5,
                      timing=None, timing_strength=.7, register="verbatim"):
    profile = delivery_profile(style, delivery)
    if (not 0.5 <= speed <= 2 or not 0 <= intensity <= 1.5
            or not 0 <= accent_strength <= 1.0 or not 0 <= timing_strength <= 1.0):
        raise ValueError("invalid delivery settings")
    learned = accent is not None and accent_strength > 0
    learned_timing = timing is not None and timing_strength > 0
    phones = row["ipa"]
    explicit_pauses = delivery in {"dialogue", "narration"} and intensity > 0 and any(
        phone in PAUSE_FRAMES for phone in phones)
    spoken = delivery == "dialogue" and style != "neutral" and intensity > 0
    word_breaks = am_word_breaks(phones) if spoken else []
    verb_endings = kardam_endings(phones) if spoken else []
    ezafe_transitions = []
    ezafe_breaks = []
    if register == "colloquial-clear":
        ezafe_transitions = [match.start() + offset for match in EZAFE_GLIDE.finditer(phones) for offset in (1, 2)]
        points = phone_boundaries(phones)
        ordered = tuple(points)
        inserted = set(row.get("ezafe_breaks", ()))
        chains = {point for left, right in zip(ordered, ordered[1:])
                  if left in inserted and right in inserted and phones[:points[left]].endswith("eje")
                  for point in (left, right)}
        first_boundary = next(iter(points), None)
        ezafe_breaks = [points[point] + 1 for point in ordered if point in chains and point != first_boundary]
    if ((style == "neutral" or intensity == 0) and not learned and not learned_timing and not explicit_pauses
            and not ezafe_transitions and not ezafe_breaks):
        return render(model, voice, row, speed=speed)
    if not 1 <= len(phones) <= 510 or not set(phones) <= model.vocab.keys():
        raise ValueError(f"invalid phonemes for {row['id']}")
    rate = min(2.0, max(.5, speed * math.pow(profile.rate, intensity)))
    devices = [model.device.index] if model.device.type == "cuda" else []
    if devices:
        torch.cuda.synchronize(model.device)
    start = time.perf_counter()
    with torch.random.fork_rng(devices=devices), torch.inference_mode():
        torch.random.default_generator.manual_seed(27)
        if devices:
            torch.cuda.default_generators[devices[0]].manual_seed(27)
        scale = token_scales(phones, profile, intensity, model.device)
        adjust_timing = None
        if learned_timing or explicit_pauses or word_breaks or verb_endings or ezafe_transitions or ezafe_breaks:
            def adjust_timing(hidden, durations, symbols):
                if learned_timing:
                    durations = apply_timing(timing, hidden, durations, symbols, timing_strength)
                if word_breaks:
                    durations[word_breaks] += AM_WORD_BREAK_FRAMES
                if verb_endings:
                    durations[verb_endings] += 1
                if ezafe_transitions:
                    # Give the stem vowel and glide time to distinguish it from a consonant-final stem.
                    durations[ezafe_transitions] = durations[ezafe_transitions].clamp_min(2)
                if ezafe_breaks:
                    # Keep adjoining cues brief after a vowel-final stem with an audible glide.
                    durations[ezafe_breaks] = 1
                return minimum_pauses(durations, symbols) if explicit_pauses else durations
        hidden, encoded, f0, noise, decoder_style, alignment = features(
            model, phones, voice, None, speed=rate, token_scale=scale, return_alignment=True, timing=adjust_timing)
        learned_level = 0
        if learned:
            f0, learned_level = apply_accent(accent, hidden, f0, alignment, phones, accent_strength)
        f0, phase, pitch = change_pitch(f0, profile, intensity, max_shift=6 if delivery == "dialogue" else 5)
        wave = model.decoder(encoded, f0, noise, decoder_style).flatten()
        gain = torch.pow(10, (contour(profile.level, phase) * intensity + learned_level) / 20)
        envelope = F.interpolate(gain.view(1, 1, -1), size=wave.numel(), mode="linear", align_corners=False)
        audio = (wave * envelope.flatten()).cpu().numpy()
    elapsed = time.perf_counter() - start
    validate_audio(audio, row["id"])
    seconds = audio.size / SR
    return audio, dict(seconds=seconds, load_free_s=elapsed, rtf=elapsed / seconds, effective_speed=rate,
                       peak=float(np.max(np.abs(audio))), clipped_samples=int(np.count_nonzero(np.abs(audio) >= 1)),
                       **pitch)


def split_sentences(text, *, protected_spans=()):
    tokens = tuple(TOKEN.finditer(text.translate(DIGITS)))
    protected = url_spans(tokens)
    protected.extend(protected_spans)
    protected.extend(token.span() for token in tokens if token.lastgroup == "clock")
    protected.extend(match.span() for match in re.finditer(r"(?<!\w)(?:[A-Z]\.){2,}(?=\s+[a-z])", text))
    protected.extend((region.start, region.end) for region in code_regions(text))
    protected.extend(code_expression_spans(text))
    protected.extend(match.span() for match in DELIMITED_MATH.finditer(text))
    protected.extend(match.span() for match in re.finditer(r"!=|(?<=[\d)\]])!(?=\s*[-+*/=×÷<>,])", text))
    cuts = {match.end() for match in SENTENCE_BOUNDARY.finditer(text)
            if not any(start <= match.start() < end for start, end in protected)}
    openings = []
    for quote in re.finditer(r'[«»“”"]', text):
        if any(start <= quote.start() < end for start, end in protected):
            continue
        mark = quote[0]
        if openings and openings[-1][0] == mark:
            _, start = openings.pop()
            if terminal_inside_quote(text[start:quote.end()]):
                cuts.update((start, quote.end()))
        elif mark in QUOTE_PAIRS:
            openings.append((QUOTE_PAIRS[mark], quote.start()))
    bounds = [0, *sorted(cuts - {0, len(text)}), len(text)]
    pieces = [piece for a, b in zip(bounds, bounds[1:]) if (piece := text[a:b].strip())]
    while len(pieces) > 1 and not pieces[-1].strip("–—-،؛,; "):
        pieces.pop()
    return pieces


def terminal_inside_quote(text):
    return text.rstrip(QUOTE_CLOSE).rstrip().endswith(("؟", "?", "!", "！"))


def utterance_gaps(texts):
    """Tighter transitions between narration and a delimited direct quote."""
    return [(.105 if following.startswith(tuple(QUOTE_OPEN)) else
             .15 if previous.endswith(tuple(QUOTE_CLOSE)) and terminal_inside_quote(previous) else None)
            for previous, following in zip(texts, texts[1:])]


def shorten_edges(audio, *, lead=.08333, trail=.1):
    hop = SR // 100
    if len(audio) < 4 * hop:
        return audio
    windows = audio[:len(audio) // hop * hop].reshape(-1, hop)
    active = np.flatnonzero(np.mean(windows**2, axis=1) >= 10**(-48 / 10))
    if not len(active):
        return audio
    first = max(0, int(active[0]) * hop - round(SR * lead))
    last = min(len(audio), (int(active[-1]) + 1) * hop + round(SR * trail))
    clip = audio[first:last].copy()
    fade = min(hop, len(clip) // 4)
    if fade:
        ramp = np.linspace(0, 1, fade, dtype=np.float32)
        clip[:fade] *= ramp
        clip[-fade:] *= ramp[::-1]
    return clip


def join_utterances(utterances, *, delivery="classic", gaps=None):
    if len(utterances) == 1:
        return utterances[0][0]
    return np.concatenate(list(utterance_blocks(((audio, style, "") for audio, style in utterances),
                                                delivery=delivery, gaps=gaps)))


def utterance_blocks(utterances, *, delivery="classic", gaps=None):
    utterances = iter(utterances)
    first = next(utterances, None)
    if first is None:
        return
    second = next(utterances, None)
    if second is None:
        yield first[0]
        return
    narration = delivery == "narration"
    previous_style, previous_text = None, ""
    for index, (audio, style, text) in enumerate(chain((first, second), utterances)):
        if previous_style is not None:
            question = bool(set(previous_style.split("+")) & {"question", "wh-question", "surprise"})
            if narration:
                base_pause = .19 if question else .14
            else:
                base_pause = .35 if question else .24
            gap = gaps[index-1] if gaps is not None else utterance_gaps((previous_text, text))[0]
            if gap is not None:
                base_pause = gap
            yield np.zeros(round(SR * base_pause * delivery_profile(previous_style, delivery).pause), dtype=np.float32)
        yield shorten_edges(audio, lead=.045, trail=.060) if narration else shorten_edges(audio)
        previous_style, previous_text = style, text
