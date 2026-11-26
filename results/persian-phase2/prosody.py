import math
import re
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from audio_io import validate_audio
from learned_delivery import apply_accent
from learned_timing import apply_timing
from prepare import SR
from train import features, render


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


def delivery_profile(style, delivery="classic"):
    if not isinstance(style, str):
        raise ValueError("style must be text")
    if delivery not in {"classic", "dialogue"}:
        raise ValueError("unknown delivery profile")
    profiles = DIALOGUE_PROFILES if delivery == "dialogue" else PROFILES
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


def infer_style(text):
    text = text.strip().strip('«»“”"')
    if re.search(r"[؟?]\s*[!！]|[!！]\s*[؟?]", text):
        return "surprise"
    if text.endswith(("؟", "?")):
        words = set(re.findall(r"[^\W\d_]+", text))
        return "wh-question" if words & {"چرا", "کجا", "کدام", "چطور", "چگونه", "چقدر", "چه"} else "question"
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
        if phone in ",;:…":
            scale[i] = 1 + (profile.pause - 1) * intensity
    return scale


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
                      timing=None, timing_strength=.7):
    profile = delivery_profile(style, delivery)
    if (not 0.5 <= speed <= 2 or not 0 <= intensity <= 1.5
            or not 0 <= accent_strength <= 1.0 or not 0 <= timing_strength <= 1.0):
        raise ValueError("invalid delivery settings")
    learned = accent is not None and accent_strength > 0
    learned_timing = timing is not None and timing_strength > 0
    if (style == "neutral" or intensity == 0) and not learned and not learned_timing:
        return render(model, voice, row, speed=speed)
    phones = row["ipa"]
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
        if learned_timing:
            def adjust_timing(hidden, durations, symbols):
                return apply_timing(timing, hidden, durations, symbols, timing_strength)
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


def split_sentences(text):
    boundary = r"\n+|(?<=[؟!?！…])\s*(?=[^\s؟!?！…»”\"])|(?<=\.)\s+"
    return [part.strip() for part in re.split(boundary, text) if part.strip()]


def shorten_edges(audio):
    hop = SR // 100
    if len(audio) < 4 * hop:
        return audio
    windows = audio[:len(audio) // hop * hop].reshape(-1, hop)
    active = np.flatnonzero(np.mean(windows**2, axis=1) >= 10**(-48 / 10))
    if not len(active):
        return audio
    first = max(0, int(active[0]) * hop - SR // 12)
    last = min(len(audio), (int(active[-1]) + 1) * hop + SR // 10)
    clip = audio[first:last].copy()
    fade = min(hop, len(clip) // 4)
    if fade:
        ramp = np.linspace(0, 1, fade, dtype=np.float32)
        clip[:fade] *= ramp
        clip[-fade:] *= ramp[::-1]
    return clip


def join_utterances(utterances, *, delivery="classic"):
    if len(utterances) == 1:
        return utterances[0][0]
    parts = []
    for i, (audio, style) in enumerate(utterances):
        if i:
            previous_style = utterances[i-1][1]
            base_pause = .35 if set(previous_style.split("+")) & {"question", "wh-question", "surprise"} else .24
            parts.append(np.zeros(round(SR * base_pause * delivery_profile(previous_style, delivery).pause), dtype=np.float32))
        parts.append(shorten_edges(audio))
    return np.concatenate(parts)
