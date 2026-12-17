"""Train matched compact waveform decoders on fixed, aligned narrator features."""
import argparse
import json
import math
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from trial_vocoders import Generator
from decoder_pairs import PROFILE
from train import digest, save_weights


def load_pairs(folder, device, allowed=None):
    meta = json.loads((folder / "split.json").read_text())
    if meta["profile"] != digest(PROFILE):
        raise ValueError("profile mismatch")
    ends, offset = {}, 0
    data = []
    for i, row in enumerate(meta["rows"]):
        if allowed is not None and row["id"] not in allowed:
            continue
        h, f, y = torch.load(folder / f"{i}.pt", map_location="cpu", weights_only=True)
        size = h.shape[-1]
        if size != row["frames"] or size*2 != len(f) or size*600 != len(y):
            raise ValueError(row["id"])
        ends.setdefault(row["split"], []).append((offset, size))
        data.append((h.T, f.reshape(-1, 2), y.reshape(-1, 600)))
        offset += size
    bank = [torch.cat(t).to(device) for t in zip(*data)]
    return bank, {s: torch.tensor(r, device=device) for s, r in ends.items()}


def batch(bank, bounds, width, count, rng, *, fixed=False):
    device = bounds.device
    if not fixed:
        bounds = bounds[torch.randint(len(bounds), (count,), generator=rng, device=device)]
    start, size = bounds.T
    offsets = ((size-width+1).clamp_min(1)*torch.rand(count, device=device, generator=rng)).long()
    idx = start[:, None] + (offsets[:, None] + torch.arange(width, device=device)) % size[:, None]
    h, pitch, target = [v[idx] for v in bank]
    target = target.flatten(1)
    return h.transpose(1, 2), pitch.flatten(1), torch.randn(target.shape, device=device, generator=rng), target


def objective(y, target, windows):
    total = y.new_zeros(())
    for window in windows:
        n = len(window)
        s = torch.stft(torch.cat((y, target)), n, n//4, window=window, return_complex=True)
        a, b = s.abs().chunk(2)
        total = total + F.l1_loss((a+.01).log(), (b+.01).log()) + .5 * (a-b).abs().mean()/(b.mean()+.02)
    # Suppress phase-locked noise specifically in weak, aperiodic passages.
    frames = y.unfold(-1, 1440, 600)
    ref = target.unfold(-1, 1440, 600)
    quiet = ref.square().mean(-1) < .0007
    difference = frames.diff(dim=-1)
    u, v = difference[..., :-600], difference[..., 600:]
    rho = (u*v).mean(-1) * torch.rsqrt((u.square().mean(-1)+1e-7)*(v.square().mean(-1)+1e-7))
    return total/len(windows) + .25*(quiet*F.relu(rho-.2)).mean() + F.relu(y.abs().amax()-.91).square()


def run(args):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    device = args.device
    if args.initial and (not args.refine or len(args.kinds) != 1):
        raise ValueError("one refinement architecture required")
    rate = args.learning_rate if args.learning_rate is not None else (.00012 if args.refine else .0004)
    if not 0 < rate < 1:
        raise ValueError("invalid learning rate")
    source = json.loads((args.data/"split.json").read_text()).get("waveform", "synthetic")
    bank, bounds = load_pairs(args.data, device)
    if args.anchor:
        if source != "recording" or not args.refine:
            raise ValueError("regularization requires recording refinement")
        source_rows = json.loads((args.data/"split.json").read_text())["rows"]
        reference = json.loads((args.anchor/"split.json").read_text())
        mapping = {r["id"]: (r["split"], r["sha256"], r["article"]) for r in reference["rows"]}
        if reference.get("waveform") or any(mapping.get(r["id"]) != (r["split"], r["sha256"], r["article"])
                                             for r in source_rows if r["id"] in mapping):
            raise ValueError("incompatible reference data")
        anchor, limits = load_pairs(args.anchor, device, {r["id"] for r in source_rows})
        if not all(k in limits for k in ("train", "valid")):
            raise ValueError("no matched training or validation examples")
    windows = [torch.hann_window(n, device=device) for n in (128, 512, 1024)]
    for kind in args.kinds:
        torch.manual_seed(162)
        seed = 726 if args.refine else 524
        rng = torch.Generator(device=device).manual_seed(seed)
        net = Generator(kind).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=.0005, weight_decay=.005, fused=device=="cuda")
        out = args.data.parent / (kind + "-refined" if args.refine else kind)
        if args.anchor:
            out = out.with_name(out.name + "-anchored")
        out.mkdir()
        metrics = dict(kind=kind, waveform=source, learning_rate=rate, parameters=sum(p.numel() for p in net.parameters()), batch=args.batch,
                       steps=args.steps, seed=162, sampling_seed=seed, data=digest(args.data/"split.json"),
                       device=torch.cuda.get_device_name() if device=="cuda" else device, validation=[])
        if args.anchor:
            metrics.update(anchor=digest(args.anchor/"split.json"), anchor_weight=.6)
        best = float("inf")
        start = time.monotonic()
        print(kind, metrics, flush=True)
        def loss(ex):
            h, f, noise, target = ex
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device=="cuda"):
                y = net(h, f, noise)
            return objective(y, target, windows)
        def validation_loss(bank, bounds):
            vrng = torch.Generator(device=device).manual_seed(279)
            with torch.no_grad():
                return torch.stack([loss(batch(bank, block, 48, len(block), vrng, fixed=args.refine))
                                    for block in bounds["valid"].split(8)]).mean().item()

        def validation():
            human = validation_loss(bank, bounds)
            if not args.anchor:
                return human
            synthetic = validation_loss(anchor, limits)
            metrics.setdefault("components", []).append(dict(recording=human, synthetic=synthetic))
            return .4*human+.6*synthetic

        if args.refine:
            previous = args.initial or args.data.parent / kind / "best.pt"
            state = torch.load(previous, weights_only=True, map_location=device)
            if state["parent"] != digest(PROFILE) or state["kind"] != kind:
                raise ValueError("mismatched initial decoder")
            net.load_state_dict(state["weights"])
            best = validation()
            metrics.update(initial=digest(previous), initial_loss=best, selected=0)
            save_weights(out / "best.pt", state)
        for step in range(1, args.steps+1):
            for group in opt.param_groups:
                group["lr"] = rate * min(1, step/100) * (.58 + .42*math.cos(step/args.steps*math.pi))
            opt.zero_grad(set_to_none=True)
            value = loss(batch(bank, bounds["train"], 64 if args.refine and step % 4 == 0 else 40, args.batch, rng))
            if args.anchor:
                reference_loss = loss(batch(anchor, limits["train"], 40, args.batch, rng))
                value = .4*value+.6*reference_loss
            value.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            if step in (1, 10, 50, 100) or step % 250 == 0 or step == args.steps:
                val = validation()
                if not math.isfinite(val):
                    raise ValueError("invalid validation loss")
                row = dict(step=step, elapsed=time.monotonic()-start, train=float(value.detach()), valid=val)
                print(kind, row, flush=True)
                metrics["validation"].append(row)
                if val < best:
                    best = val
                    metrics["selected"] = step
                    save_weights(out / "best.pt", dict(kind=kind, weights=net.state_dict(), step=step,
                                                       data=metrics["data"], waveform=source, parent=digest(PROFILE)))
                (out/"quality.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--refine", action="store_true", help="continue the selected weights with longer crops")
    parser.add_argument("--anchor", type=Path, help="regularize against matched synthesis features")
    parser.add_argument("--initial", type=Path)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--kinds", nargs="+", default=["fir","complex"], choices=["fir","complex"])
    run(parser.parse_args())
