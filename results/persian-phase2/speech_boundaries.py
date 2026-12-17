"""Separate acoustic gaps from lexical timing on a 5 ms grid."""
import numpy as np
import torch

from prepare import FRAME, MARKS, SR

STEP = SR // 200
SUB = FRAME // STEP


def acoustic_regions(audio):
    """Label quiet and low-energy aperiodic regions. These are acoustic proxies."""
    x = np.asarray(audio, dtype=np.float64)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError("invalid waveform")
    frames = np.pad(x, (0, -len(x) % STEP)).reshape(-1, STEP)
    energy = np.mean(frames**2, axis=1)
    edge = max(10**(-53/10), energy.max()*1e-5)
    quiet = energy < edge
    change = np.mean(np.diff(frames, axis=1)**2, axis=1)
    airy = (~quiet) & (energy < edge*80) & (change > .055*energy)
    return quiet, airy, energy


def _quiet_run(quiet, start, end):
    edges = np.flatnonzero(np.diff(np.r_[False, quiet[start:end], False]))
    # Find each side independently; a second quiet run must never steal the first.
    runs = [(start+lo, start+hi) for lo, hi in zip(edges[::2], edges[1::2]) if hi-lo >= 6]
    if runs:
        return runs[0][0], runs[-1][1]


def speech_targets(audio, phones, hits, positions):
    """Keep blank runs on boundary tokens, including zero-width optional gaps."""
    quiet, airy, energy = acoustic_regions(audio)
    size = len(quiet)
    spans = {}
    for index, group in zip(positions, hits, strict=True):
        if not 1 <= index <= len(phones) or phones[index-1] in MARKS or not len(group):
            raise ValueError("invalid phone evidence")
        spans.setdefault(index, []).extend(group)
    seen = [i for i, ch in enumerate(phones, 1) if ch not in MARKS]
    if not seen or list(spans) != seen:
        raise ValueError("incomplete phone evidence")
    # The recognizer emits one score every 20 ms, centered at 12.5 ms.
    centers = np.array([round(np.mean(spans[i])*4+2.5) for i in seen], dtype=int)
    if centers[0] < 0 or centers[-1] >= size or np.any(np.diff(centers) < 1):
        raise ValueError("inconsistent alignment")
    active = np.flatnonzero(~quiet)
    if not len(active):
        raise ValueError("empty recording")
    edges = np.zeros(len(phones)+3, dtype=int)
    first = min(centers[0], max(active[0], centers[0]-16))
    last = max(centers[-1]+1, min(active[-1]+1, centers[-1]+19))
    edges[1:seen[0]+1] = first
    edges[seen[-1]+1:-1] = last
    edges[-1] = size
    for a, b, left, right in zip(seen, seen[1:], centers, centers[1:]):
        mid = (left+right+1)//2
        if b == a+1:
            edges[b] = mid
            continue
        # Punctuation and spaces share one gap. A short transition stays speech.
        gap = _quiet_run(quiet, left+1, right)
        if gap:
            lo, hi = min(gap[0], left+14), max(gap[1], right-14)
        else:
            lo, hi = min(mid, left+14), max(mid, right-14)
        edges[a+1:b+1] = np.rint(np.linspace(lo, hi, b-a)).astype(int)
    units = np.diff(edges)
    if np.any(units < 0) or np.any(units[seen] < 1) or sum(units) != size:
        raise ValueError("invalid boundary allocation")
    labels = np.repeat(np.arange(len(units)), units)
    nonlexical = ~np.isin(labels, seen)
    # Classify only inside gaps so that consonants are never gated as breaths.
    levels = np.bincount(labels, energy, minlength=len(units))/np.maximum(1, units)
    db = 10*np.log10(np.maximum(levels, 1e-10))
    db -= np.percentile(db[seen], 75)
    breath = np.bincount(labels, nonlexical & airy, minlength=len(units))
    silence = np.bincount(labels, nonlexical & quiet, minlength=len(units))
    return units, db.clip(-48, 9), breath, silence


def fractional_expansion(duration):
    """Average five subframes per decoder tick without left-to-right tie allocation."""
    units = (duration*SUB).round().long().clamp_min(0)
    if not units.numel() or units.sum() < SUB:
        raise ValueError("insufficient timing units")
    units = units.clone()
    units[-1] += (-units.sum()) % SUB
    ticks = torch.repeat_interleave(torch.arange(len(units), device=units.device), units)
    blocks = ticks.view(-1, SUB)
    weights = torch.zeros(len(units), len(blocks), device=units.device)
    weights.scatter_add_(0, blocks.T, torch.full_like(blocks.T, 1/SUB, dtype=torch.float32))
    return weights, blocks[:, SUB//2]
