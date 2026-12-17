import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.fft import irfft, next_fast_len, rfft
from scipy.signal import resample_poly

from audio_io import read_audio
from persian_runtime import apply_weights, load_start, mix_voice
from prepare import FRAME, OUT, ROOT, SR, pin_recordings, save_json
from train import digest, features, prepare_selection, save_weights


VOWELS = frozenset("aeiouyæɑɒɛɔɪʊəɨøœʌ")


class AccentPredictor(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input = nn.Sequential(nn.LayerNorm(input_size), nn.Linear(input_size, 80), nn.GELU())
        self.context = nn.Sequential(nn.Conv1d(80, 80, 5, padding=2), nn.GELU(),
                                     nn.Conv1d(80, 64, 3, padding=2, dilation=2), nn.GELU(), nn.Conv1d(64, 2, 1))

    def forward(self, hidden):
        return self.context(self.input(hidden).transpose(1, 2)).transpose(1, 2)


PHRASE_BREAKS = frozenset(",;:.!?…—")


def phrase_positions(phones, device):
    features = torch.zeros(1, len(phones) + 2, 4, device=device)
    ends = [i for i, phone in enumerate(phones, 1) if phone in PHRASE_BREAKS]
    starts = [0, *ends]
    ends.append(len(phones) + 1)
    features[0, :, 0] = torch.linspace(0, 1, len(phones) + 2, device=device)
    for start, end in zip(starts, ends, strict=True):
        size = end - start - 1
        if size:
            features[0, start+1:end, 1] = torch.linspace(0, 1, size, device=device)
            features[0, start+1:end, 2] = min(size / 48, 1)
        if end <= len(phones):
            features[0, start+1:end+1, 3] = float(phones[end-1] == "?")
    return features


class PhraseAccentPredictor(AccentPredictor):
    def __init__(self, input_size):
        super().__init__(input_size + 4)

    def forward(self, hidden, phones):
        return super().forward(torch.cat((hidden, phrase_positions(phones, hidden.device)), dim=-1))


def predict_accent(model, hidden, phones):
    return model(hidden, phones) if isinstance(model, PhraseAccentPredictor) else model(hidden)


def frame_tokens(alignment, size):
    frame = torch.arange(size, device=alignment.device) * alignment.numel() // size
    return alignment[frame]


def natural_targets(audio, duration, phones):
    signal = resample_poly(audio, 1, 2)
    rate = SR // 2
    hop = FRAME // 4
    size = round(rate * .044)
    padded = np.pad(signal, (size//2, size//2))
    frames = np.lib.stride_tricks.sliding_window_view(padded, size)[::hop].copy()
    frames -= frames.mean(axis=1, keepdims=True)
    energy = np.sqrt(np.mean(frames**2, axis=1))
    frames /= np.maximum(energy[:, None], 1e-6)
    low, high = round(rate/400), round(rate/65)
    width = next_fast_len(2*size-1)
    correlation = irfft(np.abs(rfft(frames, n=width, axis=1))**2, n=width, axis=1)[:, :high+1]
    sums = np.pad(np.cumsum(frames**2, axis=1), ((0, 0), (1, 0)))
    lags = np.arange(high+1)
    denominator = np.sqrt(np.maximum(sums[:, size-lags]*(sums[:, -1:]-sums[:, lags]), 1e-7))
    correlation /= denominator
    middle = correlation[:, low:high]
    peaks = (middle >= correlation[:, low-1:high-1]) & (middle >= correlation[:, low+1:high+1])
    values = np.where(peaks, middle, -1)
    best = values.max(axis=1)
    pitch = rate / (low + (values >= np.maximum(.70, .91*best[:, None])).argmax(axis=1))
    ids = np.searchsorted(np.cumsum(duration)*2, np.arange(len(frames)), side="right")
    vowels = np.isin(ids, [i for i, char in enumerate(phones, 1) if char in VOWELS])
    voiced = vowels & (best >= .70) & (energy >= .012)
    if np.count_nonzero(voiced) < 8:
        return None
    pitch = 12*np.log2(pitch/np.median(pitch[voiced]))
    voiced &= np.abs(pitch) < 8
    volume = 20*np.log10(np.maximum(energy, 1e-6)/np.median(energy[voiced])) if voiced.any() else energy
    targets = np.zeros((len(duration), 2), dtype=np.float32)
    masks = np.zeros(len(duration), dtype=bool)
    for i in np.unique(ids[voiced]):
        chosen = voiced & (ids == i)
        targets[i] = np.median(pitch[chosen]), np.clip(np.median(volume[chosen]), -9, 9)
        masks[i] = True
    return (targets, masks) if masks.sum() >= 4 else None


def source_pitch(f0, alignment, masks):
    flat = f0.flatten()
    ids = frame_tokens(alignment, flat.numel())
    chosen = (flat >= 55) & (flat <= 440) & masks[ids]
    base = torch.zeros(masks.numel(), device=f0.device)
    if not chosen.any():
        return base, ids, chosen
    pitch = 12*torch.log2(flat[chosen]/flat[chosen].median())
    count = torch.bincount(ids[chosen], minlength=masks.numel()).clamp_min(1)
    base.scatter_add_(0, ids[chosen], pitch)
    return base/count, ids, chosen


def apply_accent(predictor, hidden, f0, alignment, phones, strength):
    device = f0.device
    vowels = torch.tensor([False, *(char in VOWELS for char in phones), False], device=device)
    if not vowels.any():
        return f0, torch.zeros_like(f0)
    predicted = predict_accent(predictor, hidden, phones)[0]
    baseline, ids, chosen = source_pitch(f0, alignment, vowels)
    if not chosen.any():
        return f0, torch.zeros_like(f0)
    active = torch.bincount(ids[chosen], minlength=vowels.numel()) > 0
    pitch = predicted[:, 0] - predicted[active, 0].median()
    level = predicted[:, 1] - predicted[active, 1].median()
    correction = ((pitch-baseline)*active).clamp(-4, 4)[ids] * strength
    envelope = (level*active).clamp(-3, 3)[ids] * strength
    correction = F.avg_pool1d(correction[None, None], 7, stride=1, padding=3).view_as(f0)
    envelope = F.avg_pool1d(envelope[None, None], 7, stride=1, padding=3).view_as(f0)
    return torch.where(f0 >= 55, f0*torch.exp2(correction/12), f0), envelope


def load_accent(path, device):
    state = torch.load(path, map_location="cpu", weights_only=True)
    predictor = PhraseAccentPredictor if state.get("phrase_positions", False) else AccentPredictor
    model = predictor(state["input_size"])
    model.load_state_dict(state["state"], strict=True)
    return model.requires_grad_(False).to(device).eval()


def examples(rows, model, voice):
    result = []
    for row in rows:
        duration = row["durations"]
        natural = natural_targets(read_audio(ROOT/row["wav"], SR), duration, row["ipa"])
        if natural is None:
            continue
        duration = torch.tensor(duration, device=model.device)
        hidden, _, f0, _, _, alignment = features(model, row["ipa"], voice, duration, return_alignment=True)
        target, mask = (torch.as_tensor(v, device=model.device) for v in natural)
        baseline, ids, chosen = source_pitch(f0, alignment, mask)
        common = mask & (torch.bincount(ids[chosen], minlength=mask.numel()) > 0)
        if common.sum() >= 4:
            result.append((hidden.cpu(), target.cpu(), common.cpu(), baseline.cpu(), row["ipa"]))
    return result


def score(model, cases, device):
    totals = np.zeros(7)

    def correlation(a, b):
        a = a-a.mean(); b = b-b.mean()
        return float(torch.dot(a, b)/(a.norm()*b.norm()).clamp_min(1e-7))

    with torch.inference_mode():
        for hidden, target, mask, baseline, phones in cases:
            pred = predict_accent(model, hidden.to(device), phones)[0].cpu()[mask, 0]
            pred = pred - pred.median()
            truth = target[mask, 0]; truth = truth-truth.median()
            base = baseline[mask]; base = base-base.median()
            blended = .5*(pred+base)
            totals += [len(truth), (base-truth).abs().sum().item(), (blended-truth).abs().sum().item(),
                       (pred-truth).abs().sum().item(), truth.abs().sum().item(),
                       correlation(base, truth), correlation(blended, truth)]
    return dict(clips=len(cases), voiced_tokens=int(totals[0]), base_mae_st=float(totals[1]/totals[0]),
                blended_mae_st=float(totals[2]/totals[0]), learned_mae_st=float(totals[3]/totals[0]),
                flat_mae_st=float(totals[4]/totals[0]), base_contour_correlation=float(totals[5]/len(cases)),
                blended_contour_correlation=float(totals[6]/len(cases)))


def run(args):
    torch.set_num_threads(4)
    torch.manual_seed(913)
    rng = np.random.default_rng(913)
    started = time.perf_counter()
    settings = json.loads(args.profile.read_text(encoding="utf-8"))
    model, voice, identity = load_start(args.assets, args.device, settings["source"])
    apply_weights(model, Path(settings["checkpoint"]), identity)
    voice = mix_voice(voice, args.assets, *settings["voice_mix"], settings.get("voice_file"))
    rows = json.loads((OUT/"scale-expanded.json").read_text(encoding="utf-8"))
    eligible, _ = prepare_selection(rows, SimpleNamespace(min_margin=.35, max_low=.60))
    eligible = [r for r in eligible if 2 <= r["seconds"] <= 7 and r["low_probability_fraction"] <= .26]
    articles = sorted({r["article"] for r in eligible})
    validation_articles = set(rng.permutation(articles)[:70])
    training_rows = [r for r in eligible if r["article"] not in validation_articles]
    validation_rows = [r for r in eligible if r["article"] in validation_articles]
    test_rows = [r for r in rows if r["split"]=="test" and r.get("durations")]
    training_rows = [training_rows[i] for i in rng.permutation(len(training_rows))[:args.clips]]
    validation_rows = [validation_rows[i] for i in rng.permutation(len(validation_rows))[:160]]
    selected = pin_recordings([*training_rows, *validation_rows, *test_rows], verify=True)
    training_end = len(training_rows)
    validation_end = training_end + len(validation_rows)
    training = examples(selected[:training_end], model, voice)
    validation = examples(selected[training_end:validation_end], model, voice)
    test = examples(selected[validation_end:], model, voice)
    del model, voice, rows
    if min(len(training), len(validation), len(test)) < 15:
        raise ValueError("insufficient reliable voiced examples")
    print("target extraction", len(training), len(validation), len(test), round(time.perf_counter()-started, 2), flush=True)
    input_size = training[0][0].shape[-1]
    predictor_class = PhraseAccentPredictor if args.phrase_positions else AccentPredictor
    predictor = predictor_class(input_size).to(args.device)
    optimizer = torch.optim.AdamW(predictor.parameters(), lr=7e-4, weight_decay=.01)
    folder = OUT/f"training-{args.name}"
    folder.mkdir()
    metrics = dict(training_clips=len(training), validation_articles=len(validation_articles),
                   checkpoint_start=digest(Path(settings["checkpoint"])), epochs=[])
    best = float("inf")
    for epoch in range(1, args.epochs+1):
        losses = []
        for i in rng.permutation(len(training)):
            hidden, target, mask, _, phones = training[i]
            pred = predict_accent(predictor, hidden.to(args.device), phones)[0, mask]
            target = target[mask].to(args.device)
            pred = pred-pred.mean(dim=0)
            target = target-target.mean(dim=0)
            loss = F.smooth_l1_loss(pred[:, 0], target[:, 0]) + .18*F.smooth_l1_loss(pred[:, 1], target[:, 1])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(predictor.parameters(), 2, error_if_nonfinite=True)
            optimizer.step()
            losses.append(loss.item())
        validation_metrics = score(predictor, validation, args.device)
        metrics["epochs"].append(dict(epoch=epoch, loss=float(np.mean(losses)), validation=validation_metrics))
        print(metrics["epochs"][-1], flush=True)
        if validation_metrics["blended_mae_st"] < best:
            best = validation_metrics["blended_mae_st"]
            metrics["selected_epoch"] = epoch
            save_weights(folder/"accent.pth", dict(input_size=input_size, phrase_positions=args.phrase_positions,
                                                  state=predictor.state_dict()))
    predictor = load_accent(folder/"accent.pth", args.device)
    metrics["test"] = score(predictor, test, args.device)
    metrics["elapsed_s"] = time.perf_counter()-started
    save_json(folder/"metrics.json", metrics)
    print(metrics["test"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--name", default="natural-accent", help="suffix for the training output folder")
    parser.add_argument("--phrase-positions", action="store_true")
    parser.add_argument("--clips", type=int, default=1100)
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()
    if args.clips < 40 or args.epochs < 1:
        parser.error("at least 40 clips and one epoch are required")
    run(args)
