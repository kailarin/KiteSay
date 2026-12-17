import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from scipy.signal import firwin
from transformers import AutoModelForCTC

from audio_io import read_audio
from persian_runtime import apply_weights, load_start, mix_voice
from prepare import OUT, ROOT, SR, pin_recordings, save_json, tokenize_phones
from train import digest, features, log_spectrum, prepare_selection, render, save_weights, trainable

LAYERS = ("decoder.decode", "decoder.generator.resblocks", "decoder.generator.conv_post")


def peak_penalty(audio, ceiling=None):
    magnitude = audio.abs()
    penalty = F.relu(magnitude - 0.9).square().mean()
    if ceiling is not None:
        penalty = penalty + F.relu(magnitude.amax() - ceiling).square()
    return penalty


class PhoneLoss:
    def __init__(self, path, device):
        self.model = AutoModelForCTC.from_pretrained(path, local_files_only=True).eval().requires_grad_(False).to(device)
        self.vocab = json.loads((path / "vocab.json").read_text(encoding="utf-8"))
        self.blank = self.model.config.pad_token_id
        kernel = firwin(65, 0.62).astype(np.float32)
        self.kernel = torch.as_tensor(kernel, device=device).view(1, 1, -1)

    def __call__(self, audio, symbols):
        tokens, _, _ = tokenize_phones(symbols, self.vocab)
        signal = F.conv1d(audio.view(1, 1, -1), self.kernel, padding=32)
        signal = F.interpolate(signal, size=round(audio.numel() * 2 / 3), mode="linear", align_corners=False).view(1, -1)
        signal = (signal - signal.mean()) * torch.rsqrt(signal.var(unbiased=False) + 1e-7)
        log_probs = self.model(signal).logits.float().log_softmax(-1).transpose(0, 1)
        targets = torch.tensor(tokens, device=audio.device)
        return F.ctc_loss(log_probs, targets, [len(log_probs)], [len(tokens)], blank=self.blank)


def run(args):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(2026)
    torch.set_float32_matmul_precision("high")
    rows = json.loads(args.manifest.read_text(encoding="utf-8"))
    eligible, _ = prepare_selection(rows, SimpleNamespace(min_margin=0.35, max_low=0.60))
    eligible = [row for row in eligible if 1.5 <= row["seconds"] <= 6 and row["low_probability_fraction"] <= 0.35]
    if len(eligible) < args.skip + args.steps[-1]:
        raise ValueError(f"only {len(eligible)} eligible training clips")
    order = np.random.default_rng(623).permutation(len(eligible))
    selected = pin_recordings([eligible[i] for i in order[args.skip:args.skip + args.steps[-1]]], verify=True)
    probe = next(row for row in rows if row["split"] == "novel" and "frontend_error" not in row)
    folder = OUT / f"training-{args.name}"
    folder.mkdir()
    model, voice, identity = load_start(args.assets, args.device, args.source)
    if args.init_delta:
        apply_weights(model, args.init_delta, identity)
    voice = mix_voice(voice, args.assets, *args.voice_mix, voice_file=args.voice_file)
    anchor_decoder = None
    if args.anchor_weight:
        anchor, _, anchor_identity = load_start(args.assets, args.device, args.source)
        if args.init_delta:
            apply_weights(anchor, args.init_delta, anchor_identity)
        anchor_decoder = anchor.decoder
        del anchor
    rng_devices = [model.device.index] if model.device.type == "cuda" else []
    params = trainable(model, LAYERS)
    initial = {name: {key: value.detach().cpu().clone() for key, value in model.get_submodule(name).state_dict().items()}
               for name in LAYERS}
    phones = PhoneLoss(args.assets / "align", args.device) if args.phone_weight else None
    speaker = None
    if args.speaker_weight:
        from speaker_embedding import SpeakerEmbedding
        speaker = SpeakerEmbedding(args.speaker_model).eval().to(model.device)
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0)
    windows = {n: torch.hann_window(n, device=args.device) for n in (512, 1024)}
    metrics = dict(source=args.source, layers=LAYERS, trainable=sum(p.numel() for p in params),
                   learning_rate=args.lr, phone_weight=args.phone_weight, manifest_sha256=digest(args.manifest),
                   initial_delta_sha256=digest(args.init_delta) if args.init_delta else None,
                   skipped_clips=args.skip, device=str(model.device), voice_mix=args.voice_mix,
                   conditioning_voice_sha256=digest(args.voice_file) if args.voice_file else None,
                   aligned_durations=args.aligned_durations,
                   speaker_weight=args.speaker_weight,
                   speaker_model_sha256=digest(args.speaker_model) if speaker is not None else None,
                   peak_ceiling=args.peak_ceiling,
                   speed=args.speed, anchor_weight=args.anchor_weight, spectral_weight=args.spectral_weight,
                   level_weight=args.level_weight, checkpoints=[])
    save_json(folder / "selection.json", {"ids": [row["id"] for row in selected]})
    losses = []
    started = time.perf_counter()
    for step, row in enumerate(selected, 1):
        optimizer.zero_grad(set_to_none=True)
        reference = torch.from_numpy(read_audio(ROOT / row["wav"], SR)).to(model.device)
        duration = torch.tensor(row["durations"], device=model.device) if args.aligned_durations else None
        _, encoded, f0, noise, style = features(model, row["ipa"], voice, duration, speed=args.speed)
        anchor_wave = None
        if anchor_decoder is not None:
            with torch.random.fork_rng(devices=rng_devices), torch.no_grad():
                anchor_wave = anchor_decoder(encoded, f0, noise, style).flatten()
        audio = model.decoder(encoded, f0, noise, style).flatten()
        spectral = torch.stack([F.l1_loss(log_spectrum(audio, n, window), log_spectrum(reference, n, window))
                                for n, window in windows.items()]).mean()
        level = (audio.square().mean().add(1e-8).log() - reference.square().mean().add(1e-8).log()).abs() / 2
        peak = peak_penalty(audio, args.peak_ceiling)
        phone = phones(audio, row["ipa"]) if phones else audio.new_zeros(())
        speaker_loss = audio.new_zeros(())
        if speaker is not None:
            with torch.no_grad():
                target_embedding = speaker(reference)
            speaker_loss = 1 - speaker(audio).dot(target_embedding)
        anchor_loss = audio.new_zeros(())
        if anchor_wave is not None:
            anchor_loss = torch.stack([F.l1_loss(log_spectrum(audio, n, window), log_spectrum(anchor_wave, n, window))
                                       for n, window in windows.items()]).mean()
        loss = (args.spectral_weight * spectral + args.level_weight * level + 10 * peak
                + args.phone_weight * phone + args.anchor_weight * anchor_loss + args.speaker_weight * speaker_loss)
        if not torch.isfinite(loss):
            raise FloatingPointError(row["id"])
        loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        losses.append([float(v.detach()) for v in (spectral, level, phone, anchor_loss, speaker_loss, gradient)])
        if step % 100 == 0:
            print(step, np.mean(losses[-100:], axis=0).tolist(), flush=True)
        if step in args.steps:
            state = {name: {key: value.detach().cpu() for key, value in model.get_submodule(name).state_dict().items()}
                     for name in LAYERS}
            changes = {name: max(float((value - initial[name][key]).abs().max()) for key, value in group.items())
                       for name, group in state.items()}
            if any(change <= 0 for change in changes.values()):
                raise RuntimeError(f"expected every acoustic group to change: {changes}")
            checkpoint = folder / f"step-{step}.pth"
            save_weights(checkpoint, dict(base_sha256=identity[0], voice_sha256=identity[1], layers=state))
            original, _ = render(model, voice, probe, speed=args.speed)
            fresh, pack, fresh_identity = load_start(args.assets, args.device, args.source)
            apply_weights(fresh, checkpoint, fresh_identity)
            pack = mix_voice(pack, args.assets, *args.voice_mix, voice_file=args.voice_file)
            restored, _ = render(fresh, pack, probe, speed=args.speed)
            np.testing.assert_allclose(original, restored, atol=2e-6, rtol=1e-5)
            del fresh, pack
            result = dict(step=step, elapsed_s=time.perf_counter()-started, max_parameter_changes=changes,
                          mean_losses=dict(zip(("spectral", "level", "phone", "anchor", "speaker", "gradient"), np.mean(losses, axis=0).tolist())),
                          reload_max_abs_difference=float(np.max(np.abs(original-restored))), sha256=digest(checkpoint))
            metrics["checkpoints"].append(result)
            save_json(folder / "metrics.json", metrics)
            print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--manifest", type=Path, default=OUT / "scale-expanded.json")
    parser.add_argument("--source", choices=("base", "reference"), required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, nargs="+", default=[200, 600])
    parser.add_argument("--skip", type=int, default=0)
    parser.add_argument("--init-delta", type=Path)
    parser.add_argument("--lr", type=float, default=2e-6)
    parser.add_argument("--phone-weight", type=float, default=0.25)
    parser.add_argument("--speaker-model", type=Path, help="Speaker embedding model used during training")
    parser.add_argument("--speaker-weight", type=float, default=0.0)
    parser.add_argument("--anchor-weight", type=float, default=0.0)
    parser.add_argument("--spectral-weight", type=float, default=1.0)
    parser.add_argument("--level-weight", type=float, default=0.2)
    parser.add_argument("--peak-ceiling", type=float, help="Penalize a clip's loudest peak above this amplitude")
    parser.add_argument("--voice-mix", type=float, nargs=2, default=(0.0, 0.0))
    parser.add_argument("--voice-file", type=Path, help="Speaker table used by the synthesis configuration")
    parser.add_argument("--aligned-durations", action="store_true", help="Condition the decoder on the recording's aligned phone lengths")
    parser.add_argument("--speed", type=float, default=1.0)
    options = parser.parse_args()
    if options.peak_ceiling is not None and not 0 < options.peak_ceiling <= 1:
        parser.error("--peak-ceiling must be in (0, 1]")
    if not 0 <= options.speaker_weight <= 10 or bool(options.speaker_model) != bool(options.speaker_weight):
        parser.error("--speaker-model and a positive --speaker-weight up to 10 must be supplied together")
    if options.voice_file and not any(options.voice_mix):
        parser.error("--voice-file requires a nonzero --voice-mix")
    if options.steps != sorted(set(options.steps)) or min(options.steps) <= 0:
        parser.error("--steps must be positive, distinct and increasing")
    if not (0 < options.lr < 1 and 0 <= options.phone_weight < 10):
        parser.error("learning rate or phone weight out of range")
    if options.skip < 0:
        parser.error("--skip must be nonnegative")
    if (not all(0 <= value <= 10 for value in (options.anchor_weight, options.spectral_weight, options.level_weight))
            or not 0.5 <= options.speed <= 2
            or not all(0 <= value <= 1 for value in options.voice_mix)):
        parser.error("anchor weight, voice mix, or speed out of range")
    run(options)
