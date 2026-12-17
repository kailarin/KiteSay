import argparse
import hashlib
import json
import time
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
import torch.nn.functional as F
from kokoro import KModel
from loguru import logger

from audio_io import read_audio, validate_audio, write_wav
from prepare import OUT, ROOT, SR, file_revision, pin_recordings, save_json

BASE_HASH = "496dba118d1a58f5f3db2efc88dbdc216e0483fc89fe6e47ee1f2c53f18ad1e4"
DURATION = ("predictor.lstm", "predictor.duration_proj")
ACOUSTIC = ("decoder.generator.conv_post",)
LAYERS = (*DURATION, *ACOUSTIC)
logger.disable("kokoro")


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            value.update(block)
    return value.hexdigest()


def load_base(base, device):
    path = base / "kokoro-v1_0.pth"
    if digest(path) != BASE_HASH:
        raise ValueError("unexpected base checkpoint")
    model = KModel(repo_id="hexgrad/Kokoro-82M", config=str(base/"config.json"), model=str(path))
    voice = torch.load(base/"af_heart.pt", map_location=device, weights_only=True)
    assert voice.shape == (510, 1, 256) and torch.isfinite(voice).all()
    return model.requires_grad_(False).to(device).eval(), voice


def state(model):
    return {name: {key: value.detach().cpu().clone() for key,value in model.get_submodule(name).state_dict().items()}
            for name in LAYERS}


def load_delta(model, path, voice_path, layers=None):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["base_sha256"] != BASE_HASH or checkpoint["voice_sha256"] != digest(voice_path):
        raise ValueError("checkpoint requires its original base model and voice")
    for name in checkpoint["layers"] if layers is None else layers:
        model.get_submodule(name).load_state_dict(checkpoint["layers"][name], strict=True)


def trainable(model, names):
    return [param.requires_grad_(True) for name in names for param in model.get_submodule(name).parameters()]


def save_weights(path, payload):
    with NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as stream:
        pending = Path(stream.name)
    try:
        torch.save(payload, pending)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


@torch.no_grad()
def features(model, phones, pack, duration, *, speed=1.0, token_scale=None, return_alignment=False, timing=None):
    tokens = torch.tensor([[0, *(model.vocab[phone] for phone in phones), 0]], device=model.device)
    length = torch.tensor([tokens.shape[-1]], device=model.device)
    mask = torch.zeros_like(tokens, dtype=torch.bool)
    style = pack[len(phones)-1]
    embedding = model.bert_encoder(model.bert(tokens, attention_mask=(~mask).int())).transpose(-1,-2)
    prosody = model.predictor.text_encoder(embedding, style[:,128:], length, mask)
    if duration is None:
        hidden, _ = model.predictor.lstm(prosody)
        prediction = model.predictor.duration_proj(hidden).sigmoid().sum(dim=-1) / speed
        if token_scale is not None:
            prediction = prediction * token_scale
        duration = prediction.round().clamp_min(1).long().flatten()
        if timing is not None:
            duration = timing(prosody, duration, phones)
    if duration.is_floating_point():
        from speech_boundaries import fractional_expansion
        weights, expanded = fractional_expansion(duration)
        hidden = prosody.transpose(-1, -2) @ weights.to(prosody)
        f0, noise = model.predictor.F0Ntrain(hidden, style[:, 128:])
        text = model.text_encoder(tokens, length, mask)
        encoded = text @ weights.to(text)
    else:
        expanded = torch.repeat_interleave(torch.arange(tokens.shape[-1], device=model.device), duration)
        f0, noise = model.predictor.F0Ntrain(prosody.transpose(-1,-2).index_select(-1, expanded), style[:,128:])
        encoded = model.text_encoder(tokens, length, mask).index_select(-1, expanded)
    result = prosody, encoded, f0, noise, style[:,:128]
    return (*result, expanded) if return_alignment else result


def log_spectrum(wave, n_fft, window):
    magnitude = torch.stft(wave, n_fft=n_fft, hop_length=n_fft//4,
                           window=window, return_complex=True).abs()
    return F.adaptive_avg_pool2d(torch.log1p(10*magnitude).unsqueeze(0), (40, 24)).squeeze(0)


def render(model, pack, row, *, speed=1.0):
    phones = row["ipa"]
    if not phones or len(phones)>510 or not set(phones) <= model.vocab.keys():
        raise ValueError(f"invalid phonemes for {row['id']}")
    devices = [model.device.index] if model.device.type == "cuda" else []
    if devices:
        torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.random.fork_rng(devices=devices), torch.inference_mode():
        torch.random.default_generator.manual_seed(27)
        if devices:
            torch.cuda.default_generators[devices[0]].manual_seed(27)
        audio = model(phones, pack[len(phones)-1], speed=speed).numpy()
    elapsed = time.perf_counter()-start
    validate_audio(audio, row['id'])
    return audio, dict(seconds=len(audio)/SR, load_free_s=elapsed, rtf=elapsed/(len(audio)/SR),
                       peak=float(np.max(np.abs(audio))), clipped_samples=int(np.count_nonzero(np.abs(audio)>=1)))


def prepare_selection(rows, args):
    conditions = {
        "frontend": lambda row: "frontend_error" in row,
        "alignment": lambda row: not row.get("durations"),
        "order_control": lambda row: row["reverse_margin"] < args.min_margin,
        "low_phone_confidence": lambda row: row["low_probability_fraction"] > args.max_low,
        "unmatched_edges": lambda row: max(row["first_phone_s"], row["seconds"] - row["last_phone_s"]) > 0.9,
    }
    accepted, excluded = [], {}
    novel_texts = {row["normalized"] for row in rows if row["split"] in {"test","novel","probe"}}
    for row in rows:
        if row["split"] != "train":
            continue
        reason = next((tag for tag, reject in conditions.items() if reject(row)), None)
        if reason is None and row["normalized"] in novel_texts:
            reason = "normalized_text_overlap"
        if reason is None:
            accepted.append(row)
        else:
            excluded[row["id"]] = reason
    assert {row["article"] for row in accepted}.isdisjoint({r["article"] for r in rows if r["split"]=="test"})
    return accepted, excluded


def update(model, voice, row, optimizer, params, windows, mode):
    pcm = read_audio(ROOT/row["wav"], SR)
    target = torch.from_numpy(pcm).to(model.device)
    duration = torch.tensor(row["durations"], device=model.device)
    prosody, encoded, f0, noise, style = features(model,row["ipa"],voice,duration)
    optimizer.zero_grad(set_to_none=True)
    hidden, _ = model.predictor.lstm(prosody)
    prediction = model.predictor.duration_proj(hidden).sigmoid().sum(dim=-1).flatten()
    duration_loss = F.smooth_l1_loss(prediction.log1p(), duration.clamp_max(50).float().log1p())
    total_loss = F.smooth_l1_loss(prediction.sum().log(), duration.float().sum().log())
    losses = dict(duration_loss=duration_loss.item(), total_duration_loss=total_loss.item())
    loss = duration_loss + 0.5*total_loss if mode in {"duration", "joint"} else duration_loss * 0
    if mode in {"acoustic", "joint"}:
        audio = model.decoder(encoded,f0,noise,style).flatten()
        waveform = F.pad(audio, (0,max(0,len(target)-len(audio))))[:len(target)]
        spectral_loss = torch.stack([
            F.l1_loss(log_spectrum(waveform, n_fft, window), log_spectrum(target,n_fft,window))
            for n_fft,window in windows.items()
        ]).mean()
        predicted_rms = waveform.square().mean().add(1e-8).sqrt()
        target_rms = target.square().mean().add(1e-8).sqrt()
        level_loss = (predicted_rms.log() - target_rms.log()).abs()
        peak_loss = F.relu(waveform.abs() - 0.90).square().mean()
        acoustic_loss = 0.1 * spectral_loss + 0.5 * level_loss + 10.0 * peak_loss
        loss = loss + acoustic_loss
        losses.update(spectral_loss=spectral_loss.item(), level_loss=level_loss.item(),
                      peak_loss=peak_loss.item(), predicted_rms=predicted_rms.item(),
                      target_rms=target_rms.item())
    if not torch.isfinite(loss):
        raise FloatingPointError(row["id"])
    loss.backward()
    gradient = torch.nn.utils.clip_grad_norm_(params, 1, error_if_nonfinite=True)
    optimizer.step()
    return dict(id=row["id"], **losses, gradient_norm=gradient.item())


def main(args):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(2026)
    if args.device == "cuda":
        torch.backends.cudnn.benchmark = False
    manifest = args.manifest or OUT / f"{args.stage}.json"
    rows = json.loads(manifest.read_text(encoding="utf-8"))
    selected, excluded = prepare_selection(rows,args)
    if not selected:
        raise ValueError("selection contains no training clips")
    eligible_hours = sum(row["seconds"] for row in selected) / 3600
    if args.hours is not None:
        if eligible_hours < args.hours:
            raise ValueError(f"requested {args.hours:.2f} training hours; {eligible_hours:.2f} pass filtering")
        subset = []
        remaining = args.hours * 3600
        for index in np.random.default_rng(2026).permutation(len(selected)):
            row = selected[index]
            if row["seconds"] > remaining:
                continue
            subset.append(row)
            remaining -= row["seconds"]
        selected = subset
        if not selected:
            raise ValueError("requested duration is shorter than all eligible clips")
    selected = pin_recordings(selected, verify=True)
    folder = OUT / f"training-{args.name}"
    folder.mkdir(exist_ok=args.resume)
    base = args.assets/"base"
    model, voice = load_base(base,args.device)
    before = state(model)
    dur_params = trainable(model,DURATION) if args.mode in {"duration", "joint"} else []
    acoustic_params = trainable(model,ACOUSTIC) if args.mode in {"acoustic", "joint"} else []
    params = dur_params + acoustic_params
    model.predictor.lstm.train()
    groups = []
    if dur_params:
        groups.append(dict(params=dur_params, lr=args.duration_lr))
    if acoustic_params:
        groups.append(dict(params=acoustic_params, lr=args.acoustic_lr))
    optimizer = torch.optim.AdamW(groups, weight_decay=0)
    windows = {n:torch.hann_window(n,device=args.device) for n in (512,1024)}
    metrics = dict(torch=torch.__version__, cuda=torch.version.cuda, device=str(model.device),
                   gpu=torch.cuda.get_device_name() if model.device.type=="cuda" else None,
                   selected=len(selected), mode=args.mode, duration_lr=args.duration_lr,
                   acoustic_lr=args.acoustic_lr, parameters_updated=sum(p.numel() for p in params), epochs=[])
    probe = next(row for row in rows if row["split"]=="novel" and not row.get("frontend_error"))
    rng = np.random.default_rng(2026)
    progress_path = folder / "progress.pth"
    signature = None
    if args.save_every:
        signature = dict(manifest_sha256=digest(manifest), dataset_ids=[row["id"] for row in selected],
                         audio_revision=[row.get("wav_revision") or file_revision(ROOT / row["wav"]) for row in selected],
                         device=str(model.device), mode=args.mode, duration_lr=args.duration_lr,
                         acoustic_lr=args.acoustic_lr, base_sha256=BASE_HASH,
                         voice_sha256=digest(base / "af_heart.pt"))
    progress = None
    if args.resume:
        progress = torch.load(progress_path, map_location="cpu", weights_only=True)
        if progress["signature"] != signature:
            raise ValueError("training data or settings differ from the saved progress")
        for name, weights in progress["layers"].items():
            model.get_submodule(name).load_state_dict(weights, strict=True)
        optimizer.load_state_dict(progress["optimizer"])
        torch.set_rng_state(progress["cpu_rng"])
        if model.device.type == "cuda":
            torch.cuda.set_rng_state(progress["cuda_rng"], model.device)
    save_json(folder/"selection.json",dict(accepted=[row["id"] for row in selected],excluded=excluded,
              manifest=str(manifest), eligible_hours=eligible_hours, requested_hours=args.hours,
              hours=sum(row["seconds"] for row in selected)/3600,min_margin=args.min_margin,max_low=args.max_low))
    for epoch in range(1,args.epochs+1):
        start = time.perf_counter()
        history = progress["history"] if progress else []
        prior_elapsed = progress["elapsed"] if progress else 0.0
        if progress:
            print("resumed after", len(history), "updates", flush=True)
        for step,index in enumerate(rng.permutation(len(selected)),1):
            if step <= len(history):
                continue
            row = selected[index]
            history.append(update(model,voice,row,optimizer,params,windows,args.mode))
            if step % 100 == 0:
                print("epoch",epoch,step,"of",len(selected),"loss",history[-1],flush=True)
            if args.save_every and (step % args.save_every == 0 or step == len(selected)):
                save_weights(progress_path, dict(signature=signature, history=history, layers=state(model),
                              optimizer=optimizer.state_dict(), elapsed=prior_elapsed+time.perf_counter()-start,
                              cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(model.device)
                              if model.device.type == "cuda" else None))
        elapsed = prior_elapsed+time.perf_counter()-start
        current = state(model)
        changes = {name:max(float((tensor-before[name][key]).abs().max()) for key,tensor in tensors.items())
                   for name,tensors in current.items()}
        expected_layers = set(DURATION if args.mode == "duration" else
                              ACOUSTIC if args.mode == "acoustic" else LAYERS)
        if {name for name, change in changes.items() if change > 0} != expected_layers:
            raise RuntimeError(f"unexpected checkpoint changes: {changes}")
        path = folder/f"epoch-{epoch}.pth"
        save_weights(path, dict(base_sha256=BASE_HASH,voice_sha256=digest(base/"af_heart.pt"),layers=current))
        model.eval()
        original,_ = render(model,voice,probe)
        fresh,pack = load_base(base,args.device)
        load_delta(fresh,path,base/"af_heart.pt")
        restored,_ = render(fresh,pack,probe)
        np.testing.assert_allclose(original,restored,atol=2e-6,rtol=1e-5)
        del fresh,pack
        difference = float(np.max(np.abs(original-restored)))
        write_wav(folder/f"epoch-{epoch}-probe.wav", restored, SR)
        model.predictor.lstm.train()
        metrics["epochs"].append(dict(epoch=epoch, updates=len(history), update_s=elapsed, change=changes,
                                      sha256=digest(path), reload_max_abs_difference=difference,
                                      mean_losses={key:float(np.mean([item[key] for item in history]))
                                                   for key in ("duration_loss","total_duration_loss") +
                                                   (("spectral_loss","level_loss","peak_loss")
                                                    if args.mode in {"acoustic","joint"} else ())}))
        if model.device.type=="cuda":
            metrics["peak_allocated_mib"] = torch.cuda.max_memory_allocated()/2**20
        save_json(folder/"metrics.json",metrics)
        save_json(folder/f"epoch-{epoch}-updates.json",history)
        if args.save_every:
            progress_path.unlink(missing_ok=True)
        print(metrics["epochs"][-1],flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--assets", required=True, type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--stage", choices=("pilot","full"))
    source.add_argument("--manifest", type=Path)
    parser.add_argument("--hours", type=float, help="limit the eligible dataset to this many hours")
    parser.add_argument("--name", required=True)
    parser.add_argument("--mode", choices=("duration", "acoustic", "joint"), required=True)
    parser.add_argument("--duration-lr", type=float, default=1e-5)
    parser.add_argument("--acoustic-lr", type=float, default=1e-6)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--save-every", type=int, default=0, help="save resumable progress every N updates in a one-epoch run")
    parser.add_argument("--resume", action="store_true", help="resume a one-epoch run from saved progress")
    parser.add_argument("--min-margin", type=float, default=0.35)
    parser.add_argument("--max-low", type=float, default=0.60)
    args = parser.parse_args()
    if args.hours is not None and (not np.isfinite(args.hours) or args.hours <= 0):
        parser.error("--hours must be positive and finite")
    if args.epochs < 1 or args.save_every < 0 or (args.save_every and args.epochs != 1):
        parser.error("progress checkpoints require a one-epoch run and a positive save interval")
    if args.resume and not args.save_every:
        parser.error("--resume requires --save-every")
    main(args)
