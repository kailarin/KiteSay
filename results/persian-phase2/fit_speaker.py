import argparse
from itertools import zip_longest
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from audio_io import read_audio
from persian_runtime import apply_weights, load_start, mix_voice
from prepare import OUT, ROOT, SR, pin_recordings, save_json
from speaker_embedding import SpeakerEmbedding
from train import digest, features, prepare_selection, save_weights


def select_rows(rows, vocab, seed):
    eligible, _ = prepare_selection(rows, SimpleNamespace(min_margin=.35, max_low=.35))
    eligible.extend(row for row in rows if row["split"] == "test"
                    and row.get("durations") and row["reverse_margin"] >= .35
                    and row["low_probability_fraction"] <= .35)
    eligible = [row for row in eligible if 2.2 <= row["seconds"] <= 5.5
                and 0 < len(row["ipa"]) <= 510 and set(row["ipa"]) <= vocab.keys()]
    shuffled = np.random.default_rng(seed).permutation(len(eligible))
    articles = {"train": {}, "test": {}}
    for index in shuffled:
        row = eligible[index]
        articles[row["split"]].setdefault(row["article"], []).append(row)
    train = [article[0] for article in articles["train"].values()]
    test = [row for group in zip_longest(*articles["test"].values()) for row in group if row is not None]
    if len(train) < 76 or len(articles["test"]) < 2 or len(test) < 6:
        raise ValueError("not enough separate articles and aligned recordings for the pilot")
    return train[:64], train[64:76], test[:12]


def mean_similarity(model, speaker, rows, shift):
    scores = []
    devices = [model.device.index] if model.device.type == "cuda" else []
    with torch.no_grad(), torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(27)
        if devices:
            torch.cuda.default_generators[devices[0]].manual_seed(27)
        for (encoded, f0, noise, style), target in rows:
            speech = model.decoder(encoded, f0, noise, style + shift).flatten()
            scores.append(float(speaker(speech).dot(target)))
    return float(np.mean(scores))


def fit(args):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(args.seed)
    model, reference, identity = load_start(args.assets, args.device, "reference")
    apply_weights(model, args.checkpoint, identity)
    speaker = SpeakerEmbedding(args.speaker_model).eval().to(model.device)
    rows = json.loads(args.manifest.read_text(encoding="utf-8"))
    train, development, test = select_rows(rows, model.vocab, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    save_json(args.out / "selection.json",
              {key: [row["id"] for row in subset] for key, subset in
               (("train", train), ("development", development), ("test", test))})
    recordings = {}
    with torch.no_grad():
        for row in pin_recordings([*train, *development, *test], verify=True):
            wave = torch.from_numpy(read_audio(ROOT / row["wav"], SR)).to(model.device)
            recordings[row["id"]] = speaker(wave)
    center = F.normalize(torch.stack([recordings[row["id"]] for row in train]).mean(dim=0), dim=0)

    def condition(subset, voice):
        return [(features(model, row["ipa"], voice, None, speed=args.speed)[1:],
                 recordings[row["id"]]) for row in subset]

    voice_one = mix_voice(reference, args.assets, 1, 1)
    voices = {"reference": reference, "voice-one": voice_one}
    null = reference.new_zeros(1, 128)
    controls = {name: mean_similarity(model, speaker, condition(development, voice), null)
                for name, voice in voices.items()}
    name = max(controls, key=controls.get)
    print({"development_controls": controls, "starting_voice": name}, flush=True)
    prior = voices[name]
    train_conditions = condition(train, prior)
    development_conditions = condition(development, prior)
    shift = torch.nn.Parameter(null.clone())
    optimizer = torch.optim.Adam([shift], lr=.015)
    metrics = dict(seed=args.seed, speed=args.speed, starting_voice=name,
                   checkpoint_sha256=digest(args.checkpoint), manifest_sha256=digest(args.manifest),
                   speaker_model_sha256=digest(args.speaker_model), development_controls=controls,
                   checkpoints=[])
    best = controls[name]
    best_step = 0
    order = np.random.default_rng(args.seed + 1)
    for step in range(1, args.steps + 1):
        if (step - 1) % len(train) == 0:
            indices = iter(order.permutation(len(train)))
        (encoded, f0, noise, style), target = train_conditions[next(indices)]
        optimizer.zero_grad(set_to_none=True)
        speech = model.decoder(encoded, f0, noise, style + shift).flatten()
        embedded = speaker(speech)
        loss = (1 - embedded.dot(F.normalize(.6 * center + .4 * target, dim=0))
                + .4 * shift.square().mean() + 4 * (speech.abs() - .94).relu().square().mean())
        loss.backward()
        torch.nn.utils.clip_grad_norm_([shift], 1, error_if_nonfinite=True)
        optimizer.step()
        if step % 32 == 0 or step == args.steps:
            score = mean_similarity(model, speaker, development_conditions, shift)
            metrics["checkpoints"].append(dict(step=step, development_similarity=score,
                                                shift_rms=float(shift.detach().square().mean().sqrt())))
            print(metrics["checkpoints"][-1], flush=True)
            if score > best:
                best, best_step, best_shift = score, step, shift.detach().clone()
                voice = torch.cat((prior[..., :128] + best_shift, prior[..., 128:]), dim=-1)
                save_weights(args.out / "voice.pt", voice.cpu())
    metrics["selected_step"] = best_step
    if best_step:
        saved = torch.load(args.out / "voice.pt", weights_only=True, map_location=model.device)
        torch.testing.assert_close(saved[..., :128] - prior[..., :128], best_shift.expand(510, 1, 128),
                                   atol=1e-6, rtol=1e-6)
        metrics["held_out_similarity"] = {
            "voice_one": mean_similarity(model, speaker, condition(test, voice_one), null),
            "starting_voice": mean_similarity(model, speaker, condition(test, prior), null),
            "fitted_voice": mean_similarity(model, speaker, condition(test, saved), null),
        }
    save_json(args.out / "metrics.json", metrics)
    print(metrics.get("held_out_similarity", "No development improvement"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fit a dedicated acoustic speaker profile from aligned recordings.")
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--speaker-model", required=True, type=Path)
    parser.add_argument("--manifest", type=Path, default=OUT / "scale-expanded.json")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--steps", type=int, default=192)
    parser.add_argument("--seed", type=int, default=2113)
    parser.add_argument("--speed", type=float, default=.73)
    options = parser.parse_args()
    if not .5 <= options.speed <= 2 or options.steps < 1:
        parser.error("speed must be between 0.5 and 2, and steps must be positive")
    if (options.out / "voice.pt").exists():
        parser.error("choose a new output directory for each run")
    fit(options)
