"""Experimental two-band synthesis using the same aligned latent sequence in both paths."""
import numpy as np
import torch
from scipy.ndimage import maximum_filter1d, minimum_filter1d, uniform_filter1d
from scipy.signal import butter, istft, sosfiltfilt, stft

from prepare import SR
from trial_vocoders import Replacement


LOW = butter(4, 850, fs=SR, output="sos")


def voice_weight(source):
    """Continuous voicing confidence from local energy and spectral balance."""
    x = source.astype(np.float64)
    bass = sosfiltfilt(LOW, x)
    # Estimate power over 15 ms, short enough to preserve consonant attacks.
    power = uniform_filter1d(bass**2, 360).clip(1e-12)
    residual = uniform_filter1d((x-bass)**2, 360).clip(1e-12)
    audibility = (10*np.log10(power) + 47) / 13
    dominance = (10*np.log10(power/residual) + 2) / 10
    confidence = np.minimum(audibility, dominance).clip(0, 1)
    # Close sub-10 ms dips within a pitch period, then fade over 8 ms.
    stable = minimum_filter1d(maximum_filter1d(confidence, 240), 240)
    return uniform_filter1d(stable, 192).clip(0, 1)


def combine(resampled, source, pitch):
    """Keep one low-frequency phase even when the voicing confidence changes."""
    if resampled.shape != source.shape or source.ndim != 1 or len(source) < 600:
        raise ValueError("expected aligned mono decoder outputs")
    if pitch.ndim != 1 or len(pitch)*300 != len(source) or not np.isfinite(pitch).all():
        raise ValueError("pitch must track each 12.5 ms frame")
    # Spectral dominance alone also fires on quiet periodic noise. Check for
    # voicing in the pitch track and adequate energy in the independent FIR path.
    voiced = np.clip((pitch.astype(float)-55)/50, 0, 1)
    ramp = np.interp(np.arange(len(source)), (np.arange(len(pitch))+.5)*300, voiced)
    bass = sosfiltfilt(LOW, resampled.astype(float))
    power = uniform_filter1d(bass**2, 480).clip(1e-12)
    support = np.clip((10*np.log10(power)+40)/10, 0, 1)
    support = uniform_filter1d(maximum_filter1d(support, 120), 240).clip(0, 1)
    angle = np.minimum(voice_weight(source), support*ramp) * (np.pi/2)
    mixed = np.cos(angle)*resampled + np.sin(angle)*source
    # Restore the low harmonics only while the excitation remains voiced.
    return (mixed + sosfiltfilt(LOW, ramp*(source-mixed))).astype(source.dtype)


def match_envelope(resampled, mixed):
    """Restore the resampling path's spectral envelope without mixing carrier phases."""
    if resampled.shape != mixed.shape or mixed.ndim != 1 or len(mixed) < 600:
        raise ValueError("expected aligned mono decoder outputs")
    # A 40 ms window resolves harmonics. Average power over 325 Hz so that
    # the correction follows formants rather than individual pitch harmonics.
    window = 960
    overlap = window - 120
    def spectrum(x):
        padded = np.pad(x, (0, max(0, window-len(x))))
        return stft(padded, nperseg=window, noverlap=overlap)[2]

    def power(x):
        return uniform_filter1d(np.abs(x).astype(float)**2, 13, axis=0).clip(1e-12)

    carrier = spectrum(mixed)
    gain = np.sqrt(power(spectrum(resampled)) / power(carrier)).clip(.4, 2.5)
    restored = istft(carrier*gain, nperseg=window, noverlap=overlap)[1]
    return restored[:len(mixed)].astype(mixed.dtype)


class VoicedDecoder(Replacement):
    """Share the encoder and all pre-upsampling blocks. Both heads run at 24 kHz."""
    def __init__(self, decoder, checkpoint, *, restore_envelope=False):
        super().__init__(decoder, checkpoint)
        self.restore_envelope = restore_envelope
        if self.model.kind != "fir":
            raise ValueError("resampling decoder required")

    @torch.inference_mode()
    def synthesize(self, h, f0, style, excitation_noise):
        resampled = self.model(h, f0, excitation_noise)
        features = self.decoder.decode[-1](h, style)
        source = self.decoder.generator(features, style, f0).reshape_as(resampled)
        pairs = zip(resampled.cpu().numpy(), source.cpu().numpy(), f0.cpu().numpy(), strict=True)
        waves = []
        for x, y, pitch in pairs:
            mixed = combine(x, y, pitch)
            waves.append(match_envelope(x, mixed) if self.restore_envelope else mixed)
        return torch.from_numpy(np.stack(waves)).to(resampled)[:, None, :]
