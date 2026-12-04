import argparse
import json
import re
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from learned_delivery import VOWELS
from persian_runtime import apply_weights, load_start, mix_voice
from prepare import FRAME, OUT, SR, save_json
from train import digest, features, prepare_selection, save_weights


class TimingPredictor(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.stem = nn.Sequential(nn.LayerNorm(size), nn.Linear(size, 64), nn.GELU())
        self.context = nn.Sequential(nn.Conv1d(65, 64, 5, padding=2), nn.GELU(),
                                     nn.Conv1d(64, 64, 3, padding=2, dilation=2), nn.GELU(), nn.Conv1d(64, 1, 1))

    def forward(self, hidden, duration):
        lexical = self.stem(hidden)
        lengths = duration.float().log1p().view(1, -1, 1) - 1.5
        return self.context(torch.cat([lexical, lengths], dim=-1).transpose(1, 2)).flatten()


def vowel_mask(phones, device):
    return torch.tensor([False, *(p in VOWELS for p in phones), False], device=device)


def redistribute(duration, mask, correction, strength):
    if strength == 0 or mask.sum() < 2:
        return duration
    original = duration[mask]
    flexible = (original - 1).float()
    budget = flexible.sum()
    if not budget:
        return duration
    weights = flexible * torch.exp(correction[mask].clamp(-.36, .36) * strength)
    requested = weights * (budget / weights.sum())
    allocated = requested.floor().long()
    missing = int(budget) - int(allocated.sum())
    if missing > 0:
        indexes = torch.argsort(requested - allocated, descending=True, stable=True)[:missing]
        allocated[indexes] += 1
    adjusted = duration.clone()
    adjusted[mask] = allocated + 1
    return adjusted


def word_inputs(hidden, duration, phones):
    spans = [slice(m.start()+1, m.end()+1) for m in re.finditer(r'[^\s,;:.!?…—“”"()]+', phones)]
    if len(spans) < 2:
        return None
    pooled = torch.stack([hidden[:, span].mean(dim=1) for span in spans], dim=1)
    # Reserve one frame for each phoneme before redistributing the flexible time.
    budget = torch.stack([(duration[span] - 1).sum() + 1 for span in spans])
    return spans, pooled, budget


class WordTimingPredictor(TimingPredictor):
    """Predict relative speaking time for each uninterrupted group of phonemes."""

    def adjust(self, hidden, duration, phones, strength):
        words = word_inputs(hidden, duration, phones)
        if words is None or strength == 0:
            return duration
        spans, pooled, budget = words
        adjusted = redistribute(budget, torch.ones_like(budget, dtype=torch.bool),
                                self(pooled, budget), strength)
        result = duration.clone()
        for span, target in zip(spans, adjusted - 1):
            flex = duration[span] - 1
            shares = flex * (target / flex.sum().clamp_min(1))
            counts = shares.floor().long()
            residual = int(target - counts.sum())
            counts[torch.argsort(shares - counts, descending=True, stable=True)[:residual]] += 1
            result[span] = counts + 1
        return result


def apply_timing(model, hidden, duration, phones, strength):
    if isinstance(model, WordTimingPredictor):
        return model.adjust(hidden, duration, phones, strength)
    return redistribute(duration, vowel_mask(phones, duration.device), model(hidden, duration), strength)


def load_timing(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    predictor = {"vowel": TimingPredictor, "word": WordTimingPredictor}[checkpoint.get("unit", "vowel")]
    model = predictor(checkpoint["input_size"])
    model.load_state_dict(checkpoint["state"], strict=True)
    return model.requires_grad_(False).eval().to(device)


def make_cases(rows, model, voice, speed, unit="vowel"):
    cases = []
    for row in rows:
        phones = row["ipa"]
        mask = vowel_mask(phones, model.device)
        if mask.sum() < 4:
            continue
        hidden, _, _, _, _, alignment = features(model, phones, voice, None, speed=speed, return_alignment=True)
        base = torch.bincount(alignment, minlength=len(phones)+2)
        oracle = torch.tensor(row["durations"], device=model.device).float()
        if unit == "word":
            words = word_inputs(hidden, base, phones)
            if words is None:
                continue
            spans, hidden, base = words
            reserve = base.new_tensor([span.stop - span.start - 1 for span in spans])
            totals = torch.stack([oracle[span].sum() for span in spans])
            truth = totals * ((base + reserve).sum() / totals.sum()) - reserve
            mask = torch.ones_like(base, dtype=torch.bool)
        else:
            truth = oracle[mask] * (base[mask].sum()/oracle[mask].sum())
        cases.append((hidden.cpu(), base.cpu(), mask.cpu(), truth.cpu()))
    return cases


def score(model, cases, device, unit="vowel"):
    sums = np.zeros(4)
    words = 0
    with torch.inference_mode():
        for hidden, base, mask, true in cases:
            hidden, base, mask, true = (x.to(device) for x in (hidden, base, mask, true))
            pred = model(hidden, base)
            sums[0] += (base[mask]-true).abs().sum().item()
            for column, weight in enumerate((.4, .7, 1.), 1):
                adjusted = redistribute(base, mask, pred, weight)
                if adjusted.sum() != base.sum() or not torch.equal(adjusted[~mask], base[~mask]):
                    raise RuntimeError("timing changed the fixed parts of an utterance")
                sums[column] += (adjusted[mask]-true).abs().sum().item()
            words += true.numel()
    if not words:
        raise ValueError("evaluation has no aligned vowel targets")
    return dict(clips=len(cases), **{unit + "s": words}, mae_ms={key:float(value*FRAME/SR*1000/words)
                for key,value in zip(("base", "0.4", "0.7", "1"), sums)})


def run(args):
    torch.set_num_threads(4)
    torch.manual_seed(271)
    rng = np.random.default_rng(271)
    started = time.perf_counter()
    settings = json.loads(args.profile.read_text(encoding="utf-8"))
    base, voice, identity = load_start(args.assets, args.device, settings["source"])
    apply_weights(base, Path(settings["checkpoint"]), identity)
    voice = mix_voice(voice, args.assets, *settings["voice_mix"], settings.get("voice_file"))
    rows = json.loads((OUT/"scale-expanded.json").read_text(encoding="utf-8"))
    eligible, _ = prepare_selection(rows, SimpleNamespace(min_margin=.35, max_low=.60))
    eligible = [r for r in eligible if 2<=r["seconds"]<=7 and r["low_probability_fraction"]<=.24]
    held = set(rng.permutation(sorted({r['article'] for r in eligible}))[:75])
    train = [r for r in eligible if r["article"] not in held]
    dev = [r for r in eligible if r["article"] in held]
    test = [r for r in rows if r["split"] == "test" and r.get("durations")]
    training = make_cases([train[i] for i in rng.permutation(len(train))[:args.clips]], base, voice, settings["speed"], args.unit)
    validation = make_cases([dev[i] for i in rng.permutation(len(dev))[:180]], base, voice, settings["speed"], args.unit)
    test_cases = make_cases(test, base, voice, settings["speed"], args.unit)
    del base, voice
    if min(len(training), len(validation), len(test_cases)) < 15:
        raise ValueError("insufficient timing targets")
    size = training[0][0].shape[-1]
    model = (WordTimingPredictor if args.unit == "word" else TimingPredictor)(size).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=.015)
    folder = OUT/f"training-{args.name}"
    folder.mkdir(exist_ok=False)
    metrics = dict(training_clips=len(training), validation_articles=len(held), model_sha256=digest(Path(settings["checkpoint"])), epochs=[])
    best = float("inf")
    for epoch in range(1, args.epochs+1):
        loss_log = []
        for i in rng.permutation(len(training)):
            hidden, base, mask, true = (x.to(args.device) for x in training[i])
            predicted = model(hidden, base)[mask]
            target = true.clamp_min(1) if args.unit == "word" else true
            relative = ((target + .5)/(base[mask]+.5)).log().clamp(-.8, .8)
            loss = F.smooth_l1_loss(predicted, relative, beta=.18)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2, error_if_nonfinite=True)
            optimizer.step()
            loss_log.append(loss.item())
        dev_score = score(model, validation, args.device, args.unit)
        metrics["epochs"].append(dict(epoch=epoch, loss=float(np.mean(loss_log)), validation=dev_score))
        print(metrics["epochs"][-1], flush=True)
        strength = min(("0.4", "0.7", "1"), key=dev_score["mae_ms"].__getitem__)
        if dev_score["mae_ms"][strength] < best:
            best = dev_score["mae_ms"][strength]
            metrics.update(selected_epoch=epoch, validation_preferred_strength=float(strength))
            save_weights(folder/"timing.pth", dict(input_size=size, unit=args.unit, state=model.state_dict()))
    metrics["test"] = score(load_timing(folder/"timing.pth", args.device), test_cases, args.device, args.unit)
    metrics["elapsed_s"] = time.perf_counter()-started
    save_json(folder/"metrics.json", metrics)
    print(metrics["test"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--unit", choices=("vowel", "word"), default="vowel")
    parser.add_argument("--clips", type=int, default=2000)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--name", default="natural-vowel-timing")
    args = parser.parse_args()
    if args.clips < 40 or args.epochs < 1:
        parser.error("at least 40 clips and one epoch are required")
    run(args)
