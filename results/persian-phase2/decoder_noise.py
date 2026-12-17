"""Reduce frame-synchronous tones and excess initial aspiration at 24 kHz."""
import numpy as np
from scipy.ndimage import convolve1d, map_coordinates, minimum_filter1d, uniform_filter1d
from scipy.signal import butter, firwin2, sosfiltfilt


# One duration token spans two 300-sample pitch frames.
PERIOD = 600
HIGH_BAND = butter(6, 3000, btype="highpass", fs=24000, output="sos")
VOWEL_BAND = butter(4, 900, btype="lowpass", fs=24000, output="sos")
# Measured excess in the initial /hæ/ aspiration relative to the following
# vowel. A symmetric FIR keeps the correction aligned with the original samples.
H_ATTENUATION = firwin2(
    193, [0, 700, 1500, 2200, 2550, 2870, 3050, 3300, 3650, 4050, 4800, 5300, 12000],
    1 - 10 ** (-np.array([0, 0, 2, 2, 0, 9, 9, 0, 0, 7, 8, 0, 0]) / 20), fs=24000)
# Residual breath in /hæɾ/ is strongest around 1–2 and 5–8 kHz. Keep
# the low-frequency onset cues and avoid deepening the two narrow notches.
HAR_ATTENUATION = firwin2(
    193, [0, 750, 1400, 2100, 2600, 4200, 5000, 7600, 9000, 12000],
    1 - 10 ** (-np.array([0, 0, 4, 4, 3, 2, 6, 6, 3, 2]) / 20), fs=24000)


def soften_initial_h(audio, phones, *, enhanced=False):
    """Tame excessive aspiration only before a phrase-initial /æ/ vowel."""
    if not phones.startswith("hæ") or len(audio) < 4800:
        return audio

    # The breath starts before the predicted phone boundary. Locate the
    # first vowel by the rise in low-band power, allowing for leading silence.
    low = sosfiltfilt(VOWEL_BAND, audio[:24000])
    power = uniform_filter1d(low * low, 240)
    voiced = np.flatnonzero(power > 10 ** (-34 / 10))
    if not len(voiced):
        return audio
    region = power[:voiced[0] + 2880]
    onset = np.argmax(region > region.max() * 10 ** (-12 / 10))
    if onset < 2880 or onset + 2160 > len(audio):
        return audio

    # Compare 4–5 kHz energy in the preceding 60 ms to the vowel RMS.
    # Ramp from bypass at -41 dB to full correction at -34 dB.
    breath = audio[onset - 1440:onset]
    window = np.hanning(len(breath))
    spectrum = np.fft.rfft(breath * window)
    hiss = 2 * np.sum(abs(spectrum[240:300]) ** 2) / (len(breath) * np.sum(window ** 2))
    vowel = np.mean(audio[onset + 240:onset + 2160].astype(float) ** 2)
    if vowel <= 1e-8 or hiss <= vowel * 10 ** (-41 / 10):
        return audio
    strength = min(1., (10 * np.log10(hiss / vowel) + 41) / 7)

    # Keep the first active 10 ms window intact for edge trimming. Fade
    # out completely by voicing and leave the rest of the waveform untouched.
    frames = audio[:onset // 240 * 240].reshape(-1, 240)
    active = np.flatnonzero(np.mean(frames ** 2, axis=1) >= 10 ** (-48 / 10))
    if not len(active):
        return audio
    start = onset - 2880
    samples = np.arange(start, onset)
    fade = np.interp((samples - onset) / 24, [-85, -50, -12, 0], [0, 1, 1, 0])
    fade = .5 - .5 * np.cos(np.pi * fade)
    fade *= np.sin(np.clip(samples / 240 - active[0] - 1, 0, 1) * np.pi / 2) ** 2

    def attenuate(signal, kernel, amount):
        half = len(kernel) // 2
        residual = np.convolve(signal[start:onset + half], kernel, mode="same")
        signal[start:onset] -= amount * fade * residual[:len(fade)]

    result = audio.copy()
    attenuate(result, H_ATTENUATION, strength)
    if enhanced and phones.startswith("hæɾ") and (len(phones) == 3 or phones[3] in " .,;:!?…"):
        # Measure the remaining breath after the first pass. Back off for
        # quiet onsets, reaching full strength only above -24 dB re vowel.
        remaining = result[onset - len(window):onset] * window
        ratio = (remaining @ remaining) / ((window @ window) * vowel)
        if ratio > 10 ** (-27 / 10):
            amount = min(strength, (10 * np.log10(ratio) + 27) / 3)
            attenuate(result, HAR_ATTENUATION, amount)
    return result


def _synchronous_band(audio):
    if len(audio) < 20 * PERIOD:
        return None
    high = sosfiltfilt(HIGH_BAND, audio)
    frames = high[:len(audio)//PERIOD*PERIOD].reshape(-1, PERIOD)
    # Require the same phase pattern in both halves. Bound the influence of quiet frames.
    unit = frames / np.maximum(.001, np.linalg.norm(frames, axis=1, keepdims=True))
    first, second = np.array_split(unit, 2)
    if first.mean(axis=0) @ second.mean(axis=0) < .02:
        return None
    return high


def _reduce_local_repetition(audio):
    """Reduce short runs of repeated noise left in fricatives and soft transitions."""
    high = sosfiltfilt(HIGH_BAND, audio)

    def mean(values):
        return uniform_filter1d(values, 480)  # 20 ms

    power = np.maximum(mean(high * high), 1e-12)
    estimate = np.zeros_like(high)
    persistence = np.zeros_like(high)
    for lag, weight in ((PERIOD, 1.), (2 * PERIOD, .36)):
        left, right = high[:-lag], high[lag:]
        p, q = power[:-lag], power[lag:]
        cross = mean(left * right)
        scale = np.sqrt(p * q)
        # A single correlated burst is insufficient. Require sustained
        # correlation over 100 ms and discount pairs below -60 dBFS.
        support = uniform_filter1d(cross / np.maximum(scale, 1e-6), 2400)
        persistence[lag:] = np.maximum(persistence[lag:], support)
        persistence[:-lag] = np.maximum(persistence[:-lag], support)
        rho = np.clip(cross / scale, 0., 1.)
        gain = weight * rho * np.clip((rho - .25) / .18, 0., 1.)
        estimate[lag:] += left * gain * np.minimum(5., np.sqrt(q / p))
        estimate[:-lag] += right * gain * np.minimum(5., np.sqrt(p / q))

    if persistence.max() <= .14:
        return audio
    reference = np.maximum(mean(estimate * estimate), 1e-12)
    limit = np.minimum(1., .85 * np.sqrt(power / reference))
    removal = .78 * estimate * np.clip(mean(high * estimate) / reference, 0., limit)
    # Restore some of the natural consonant envelope using only the
    # remaining high band. Do not amplify the predictable component.
    rest = high - removal
    envelope = np.sqrt(power / np.maximum(mean(rest * rest), 1e-12))
    removal -= .92 * rest * np.clip(envelope - 1., 0., .45)
    removal *= np.clip((persistence - .14) / .18, 0., 1.)

    # A nearby frame must not supply sound to an actual digital pause.
    # Protect runs of at least 5 ms, without treating zero crossings as gaps.
    if np.any(audio == 0):
        silent = minimum_filter1d(audio == 0, 121)
        if silent.any():
            outside = minimum_filter1d((~silent).astype(float), 241)
            removal *= uniform_filter1d(outside, 119)

    # Keep threshold decisions for pause insertion and edge trimming.
    # Smooth the bypass around affected windows, including the final one.
    def active(x, hop):
        end = len(x) // hop * hop
        return np.mean(x[:end].reshape(-1, hop) ** 2, axis=1) >= 10 ** (-48 / 10)

    def protect(candidate, ramp):
        for hop in (120, 240):
            changed = active(audio, hop) != active(candidate, hop)
            if changed.any():
                mask = np.ones(len(audio))
                mask[:len(changed) * hop] = np.repeat(~changed, hop)
                mask = minimum_filter1d(mask, 2 * ramp + 1)
                removal[:] *= uniform_filter1d(mask, ramp)
                candidate = (audio - removal).astype(audio.dtype)
        return candidate

    def crossed(candidate):
        return any(np.any(active(audio, h) != active(candidate, h)) for h in (120, 240))

    candidate = protect((audio - removal).astype(audio.dtype), 120)
    # A ramp for a 10 ms window can move a marginal 5 ms window across
    # the threshold. Protect both prediction lags around that transition
    # before giving up on the rest of the utterance.
    if crossed(candidate):
        candidate = protect(candidate, 2 * PERIOD)
        if crossed(candidate):
            return audio
    return candidate


def suppress_frame_noise(audio, *, adaptive=False):
    """Subtract the part of the high band predictable from adjacent decoder frames."""
    high = _synchronous_band(audio)
    if high is None:
        return audio

    # Compare samples at identical phases of the 25 ms cycle. Exclude the
    # current frame so an isolated consonant cannot predict itself.
    offsets = np.arange(-12, 13)
    kernel = np.exp(-.5 * (offsets / 3) ** 2)  # 75 ms standard deviation
    kernel[offsets == 0] = 0

    def neighbors(values):
        frames = np.pad(values, (0, -len(values) % PERIOD)).reshape(-1, PERIOD)
        return convolve1d(frames, kernel, axis=0, mode="constant").ravel()[:len(values)]

    # Use 10 ms local power. Downweight loud transients in the estimate,
    # and normalize by the actual support even at the two ends.
    power = np.maximum(uniform_filter1d(high * high, 240), 0.)
    weight = np.maximum(power, 1e-8) ** -.25
    pattern = neighbors(high * weight) / neighbors(weight)
    # Local least-squares projection. Never invert an unrelated pattern
    # or copy a loud event into a pause. Limit gain and removed RMS.
    cross = uniform_filter1d(high * pattern, 240)
    reference = np.maximum(uniform_filter1d(pattern * pattern, 240), 1e-10)
    limit = np.minimum(2., .85 * np.sqrt(power / reference))
    gain = np.clip(cross / reference, 0., limit)
    correction = gain * pattern

    # Pause placement and trimming detect -48 dBFS in 5 and 10 ms windows.
    # In a quiet 10 ms window neither half can exceed twice that power.
    # Protect both sides of a potential crossing, fading only outside it.
    def level(signal):
        return uniform_filter1d(np.square(signal, dtype=np.float64), 120)

    quiet = np.minimum(level(audio), level(audio - correction)) <= 2 * 10 ** (-48 / 10)
    active = minimum_filter1d((~quiet).astype(float), 241)
    fade = uniform_filter1d(active, 120)
    result = (audio - fade * correction).astype(audio.dtype)
    return _reduce_local_repetition(result) if adaptive else result


def reduce_quiet_tones(audio):
    """Remove predictable high-band noise in quiet regions after trimming."""
    if len(audio) < 10 * PERIOD or not np.any(audio):
        return audio

    def power(signal, size=360):
        return np.maximum(uniform_filter1d(np.square(signal, dtype=np.float64), size), 1e-15)

    high = sosfiltfilt(HIGH_BAND, audio)
    rms = np.sqrt(power(high))
    left, right = high[:-PERIOD], high[PERIOD:]
    earlier, later = rms[:-PERIOD], rms[PERIOD:]
    cross = uniform_filter1d(left * right, 360)
    coherence = np.clip(cross / (earlier * later), 0., 1.)
    # Sustained correlation over 40 ms distinguishes repeating noise from
    # a single consonant release. Limit the level borrowed from either side.
    sustained = uniform_filter1d(coherence, 960)
    if sustained.max() <= .5:
        return audio
    weight = np.clip((sustained - .5) / .27, 0., 1.) * np.clip((coherence - .28) / .45, 0., 1.)
    estimate = np.zeros_like(high)
    estimate[:-PERIOD] = weight * right * np.minimum(3., earlier / later)
    estimate[PERIOD:] += weight * left * np.minimum(3., later / earlier)
    support = np.zeros_like(high)
    support[:-PERIOD] = weight
    support[PERIOD:] = np.maximum(support[PERIOD:], weight)
    reference = power(estimate)
    projection = uniform_filter1d(high * estimate, 360) / reference
    gain = np.clip(projection, 0., np.minimum(2., .93 * rms / np.sqrt(reference)))

    # Fade away between -44 and -39 dBFS. Keep genuine silence and the
    # stronger speech on both sides of a quiet transition unchanged.
    mask = np.clip((-39 - 10 * np.log10(power(audio, 240))) / 5, 0., 1.)
    mask *= np.clip((20 * np.log10(rms) + 79) / 7, 0., 1.)
    envelope = uniform_filter1d(minimum_filter1d(mask, 121), 120)
    return (audio - estimate * gain * support * envelope).astype(audio.dtype)


def quiet_sentence_edges(audio):
    """Fade frame-synchronous residue outside speech without shortening pauses."""
    hop = 120  # 5 ms at 24 kHz
    end = len(audio) // hop * hop
    if end < 2 * PERIOD:
        return audio
    frames = audio[:end].reshape(-1, hop)
    active = np.flatnonzero(np.mean(frames ** 2, axis=1) >= 10 ** (-48 / 10))
    if not len(active):
        return audio

    # Work outwards, preserving 10 ms beyond each detected speech boundary.
    # Only paired windows with matching waveform AND fine structure qualify.
    # A smooth low-frequency vowel alone can have high lag correlation.
    result = audio.copy()
    first = max(0, (active[0] - 2) * hop)
    last = (active[-1] + 3) * hop
    if end < len(audio) and np.mean(audio[end:] ** 2) >= 10 ** (-48 / 10):
        last = len(audio)
    for edge in (result[:first][::-1], result[last:]):
        # Narration retains only 45 ms on the leading side, including
        # the 10 ms guard. Two matching 10 ms windows still fit there.
        if len(edge) < PERIOD + 2 * hop:
            continue

        def mean(y):
            return uniform_filter1d(y, 3 * hop, mode="constant")

        def coherence(x):
            left, right = x[:-PERIOD], x[PERIOD:]
            power = np.sqrt(np.maximum(mean(left * left) * mean(right * right), 0.))
            return mean(left * right) / np.maximum(power, 1e-10)

        signal = edge.astype(np.float64)
        shape = coherence(signal)
        slope = np.diff(signal, prepend=signal[0])
        detail = coherence(slope)
        evidence = np.clip((shape - .32) / .25, 0., 1.) * np.clip((detail - .08) / .20, 0., 1.)
        # Coincidental matches in room tone and breaths tend to be short.
        # Require sustained evidence over 10 ms on this side of the speech.
        if uniform_filter1d(evidence, 2 * hop, mode="constant").max() < .6:
            continue
        mask = np.zeros(len(edge))
        mask[:-PERIOD] = evidence
        mask[PERIOD:] = np.maximum(mask[PERIOD:], evidence)
        if len(evidence) < PERIOD:
            mask[len(evidence):PERIOD] = np.median(evidence)
        roughness = mean(slope * slope) / np.maximum(mean(signal * signal), 1e-10)
        mask *= np.clip((roughness - .01) / .02, 0., 1.)
        fade = .5 - .5 * np.cos(np.pi * np.minimum(np.arange(len(edge)) / PERIOD, 1.))
        edge *= 1. - fade * uniform_filter1d(mask, 3 * hop)
    return result


def decorrelate_frames(audio):
    """Leave uncorrelated speech alone. Vary only high-band delay by up to 1/6 ms."""
    high = _synchronous_band(audio)
    if high is None:
        return audio
    step = PERIOD // 2
    grid = np.arange(0, len(audio)+step, step)
    delays = np.random.default_rng(27).uniform(-4, 4, len(grid))
    samples = np.arange(len(audio))
    offset = np.interp(samples, grid, delays)
    shifted = map_coordinates(high, [samples + offset], order=5, mode="reflect")
    return (audio - high + shifted).astype(audio.dtype)
