import argparse
import json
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


def apply_timing(model, hidden, duration, phones, strength):
    return redistribute(duration, vowel_mask(phones, duration.device), model(hidden, duration), strength)


def load_timing(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = TimingPredictor(checkpoint["input_size"])
    model.load_state_dict(checkpoint["state"], strict=True)
    return model.requires_grad_(False).eval().to(device)


def make_cases(rows, model, voice, speed):
    cases = []
    for row in rows:
        phones = row["ipa"]
        mask = vowel_mask(phones, model.device)
        if mask.sum() < 4:
            continue
        hidden, _, _, _, _, alignment = features(model, phones, voice, None, speed=speed, return_alignment=True)
        base = torch.bincount(alignment, minlength=len(phones)+2)
        oracle = torch.tensor(row["durations"], device=model.device).float()
        # Relative timing: compare against the same total vowel budget as the existing speaker.
        truth = oracle[mask] * (base[mask].sum()/oracle[mask].sum())
        cases.append((hidden.cpu(), base.cpu(), mask.cpu(), truth.cpu()))
    return cases


def score(model, cases, device):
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
    return dict(clips=len(cases), vowels=words, mae_ms={key:float(value*FRAME/SR*1000/words)
                for key,value in zip(("base", "0.4", "0.7", "1"), sums)})


def run(args):
    torch.set_num_threads(4)
    torch.manual_seed(271)
    rng = np.random.default_rng(271)
    started = time.perf_counter()
    settings = json.loads(args.profile.read_text(encoding="utf-8"))
    base, voice, identity = load_start(args.assets, args.device, settings["source"])
    apply_weights(base, Path(settings["checkpoint"]), identity)
    voice = mix_voice(voice, args.assets, *settings["voice_mix"])
    rows = json.loads((OUT/"scale-expanded.json").read_text(encoding="utf-8"))
    eligible, _ = prepare_selection(rows, SimpleNamespace(min_margin=.35, max_low=.60))
    eligible = [r for r in eligible if 2<=r["seconds"]<=7 and r["low_probability_fraction"]<=.24]
    held = set(rng.permutation(sorted({r['article'] for r in eligible}))[:75])
    train = [r for r in eligible if r["article"] not in held]
    dev = [r for r in eligible if r["article"] in held]
    test = [r for r in rows if r["split"] == "test" and r.get("durations")]
    training = make_cases([train[i] for i in rng.permutation(len(train))[:args.clips]], base, voice, settings["speed"])
    validation = make_cases([dev[i] for i in rng.permutation(len(dev))[:180]], base, voice, settings["speed"])
    test_cases = make_cases(test, base, voice, settings["speed"])
    del base, voice
    if min(len(training), len(validation), len(test_cases)) < 15:
        raise ValueError("insufficient timing targets")
    size = training[0][0].shape[-1]
    model = TimingPredictor(size).to(args.device)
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
            relative = ((true + .5)/(base[mask]+.5)).log().clamp(-.8, .8)
            loss = F.smooth_l1_loss(predicted, relative, beta=.18)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2, error_if_nonfinite=True)
            optimizer.step()
            loss_log.append(loss.item())
        dev_score = score(model, validation, args.device)
        metrics["epochs"].append(dict(epoch=epoch, loss=float(np.mean(loss_log)), validation=dev_score))
        print(metrics["epochs"][-1], flush=True)
        strength = min(("0.4", "0.7", "1"), key=dev_score["mae_ms"].__getitem__)
        if dev_score["mae_ms"][strength] < best:
            best = dev_score["mae_ms"][strength]
            metrics.update(selected_epoch=epoch, validation_preferred_strength=float(strength))
            save_weights(folder/"timing.pth", dict(input_size=size, state=model.state_dict()))
    metrics["test"] = score(load_timing(folder/"timing.pth", args.device), test_cases, args.device)
    metrics["elapsed_s"] = time.perf_counter()-started
    save_json(folder/"metrics.json", metrics)
    print(metrics["test"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--clips", type=int, default=2000)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--name", default="natural-vowel-timing")
    args = parser.parse_args()
    if args.clips < 40 or args.epochs < 1:
        parser.error("at least 40 clips and one epoch are required")
    run(args)
