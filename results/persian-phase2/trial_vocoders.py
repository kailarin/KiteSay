"""Standalone 24 kHz experimental decoders with a common 40 Hz conditioning interface."""
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from decoder_pairs import context, PROFILE
from train import digest


def excitation(f0, noise):
    """Band-limited harmonic sum with a continuous phase and aperiodic source."""
    f0 = f0.float().clamp(0, 600)
    phase = F.interpolate((f0.cumsum(1) / 80)[:, None], scale_factor=300,
                          mode="linear", align_corners=False)[:, 0] * math.pi
    freq = F.interpolate(f0[:, None], scale_factor=300, mode="linear", align_corners=False)[:, 0]
    count = (10500 / freq.clamp_min(100)).floor().clamp(1, 60)
    den = phase.sin()
    pulse = ((phase * (2 * count + 1)).sin() / torch.where(den.abs() < 1e-5,
             torch.ones_like(den), den) - 1) * (2 * count).rsqrt()
    pulse = torch.where(den.abs() < 1e-5, (2 * count).sqrt(), pulse)
    strength = ((freq - 40) / 60).clamp(0, 1)
    return strength * (pulse + .6 * torch.sin(2 * phase)) + (1 - .96 * strength) * noise


class Resample(nn.Module):
    """Polyphase implementation of zero insertion and a fixed windowed sinc filter."""
    def __init__(self, rate):
        super().__init__()
        phase = (torch.arange(rate) + .5) / rate - .5
        t = torch.arange(-6, 7).float()[None] - phase[:, None]
        w = torch.sinc(t * .93) * (.5 + .5 * torch.cos(t * math.pi / 6.5))
        self.register_buffer("bank", (w / w.sum(-1, keepdim=True))[:, None])

    def forward(self, x):
        b, c, n = x.shape
        y = F.conv1d(F.pad(x.reshape(b*c, 1, n), (6, 6), mode="replicate"), self.bank)
        return y.transpose(1, 2).reshape(b, c, -1)


class Block(nn.Module):
    def __init__(self, c, dil=1):
        super().__init__()
        self.net = nn.Sequential(nn.GroupNorm(1, c), nn.Conv1d(c, c*2, 3, padding=dil, dilation=dil),
                                 nn.SiLU(), nn.Conv1d(c*2, c, 1))

    def forward(self, x):
        return x + self.net(x)


class PlaneBlock(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.body = nn.Sequential(nn.GroupNorm(1, width),
                                  nn.Conv2d(width, width, 3, padding=(dilation, 1), dilation=(dilation, 1)),
                                  nn.SiLU(), nn.Conv2d(width, width, 1))

    def forward(self, x):
        return x + self.body(x)


class Generator(nn.Module):
    def __init__(self, kind):
        super().__init__()
        if kind not in ("fir", "complex"):
            raise ValueError(kind)
        self.kind = kind
        self.hop = 30 if kind == "fir" else 120
        self.nfft = 4 * self.hop
        bins = self.nfft // 2 + 1
        self.register_buffer("window", torch.hann_window(self.nfft))
        self.embed = nn.Sequential(nn.Conv1d(1092, 256, 1), Block(256), Block(256, 2), Block(256),
                                   nn.GroupNorm(1, 256), nn.Conv1d(256, 192, 1))
        if kind == "fir":
            self.upsample = nn.Sequential(Resample(5), nn.Conv1d(192, 192, 7, padding=3),
                                          Block(192), Block(192, 3), nn.Conv1d(192, 128, 1),
                                          Resample(4), nn.Conv1d(128, 128, 7, padding=3))
            self.synth = nn.Sequential(nn.Conv1d(128 + 3*bins, 160, 1), Block(160), Block(160, 2),
                                       Block(160, 4), nn.GroupNorm(1, 160), nn.Conv1d(160, 3*bins, 1))
        else:
            self.condition = nn.Sequential(nn.Conv1d(192, 256, 3, padding=1), Block(256),
                                            nn.Conv1d(256, 8*bins, 1))
            self.synth = nn.Sequential(nn.Conv2d(12, 24, 3, padding=1),
                                       *(PlaneBlock(24, d) for d in [1, 2, 4, 1]),
                                       nn.GroupNorm(1, 24), nn.Conv2d(24, 3, 1))

    def forward(self, h, f0, noise):
        length = f0.shape[1] * 300
        prior = excitation(f0, noise)
        z = torch.stft(prior, self.nfft, self.hop, window=self.window, return_complex=True)
        mag = z.abs().clamp_min(1e-5)
        unit = z / mag
        inputs = [unit.real, unit.imag, (mag.log() - 1.5) * .5]
        x = self.embed(torch.cat([h.float(), f0.float().reshape(len(h), -1, 2).transpose(1, 2)/100], 1))
        if self.kind == "fir":
            up = F.pad(self.upsample(x), (0, 1), mode="replicate")
            gain, re, im = self.synth(torch.cat([up, *inputs], 1)).float().chunk(3, 1)
        else:
            frame = F.interpolate(x, size=z.shape[2], mode="linear", align_corners=True)
            cond = self.condition(frame).reshape(len(h), 8, *z.shape[1:])
            freq = torch.linspace(-1, 1, z.shape[1], device=x.device)[None, :, None].expand_as(mag)
            plane = torch.cat([cond, torch.stack([*inputs, freq], 1)], 1)
            gain, re, im = self.synth(plane).float().unbind(1)
        # The excitation supplies phase. Learn a complex transfer function.
        spectrum = unit * torch.complex(1 + re, im) * (gain * 2 - 3).clamp(-13, 3).exp()
        return torch.istft(spectrum, self.nfft, self.hop, window=self.window, length=length)


class Replacement(nn.Module):
    def __init__(self, decoder, checkpoint):
        super().__init__()
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["parent"] != digest(PROFILE):
            raise ValueError("wrong narrator profile")
        self.model = Generator(state["kind"])
        self.model.load_state_dict(state["weights"])
        self.model.to(next(decoder.parameters()).device).eval().requires_grad_(False)
        self.decoder = decoder

    def forward(self, encoded, f0, noise, style):
        h = context(self.decoder, encoded, f0, noise, style)
        g = torch.Generator(device=h.device).manual_seed(27)
        excitation_noise = torch.randn((h.shape[0], h.shape[-1]*600), device=h.device, generator=g)
        return self.synthesize(h, f0, style, excitation_noise)

    def synthesize(self, h, f0, style, excitation_noise):
        return self.model(h, f0, excitation_noise)[:, None, :]
