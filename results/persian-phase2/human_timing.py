"""Experimental phone duration, level and nonlexical occupancy estimates."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from decoder_pairs import PROFILE
from prepare import MARKS, save_json
from speech_boundaries import SUB
from train import digest, save_weights


def flags(phones, device):
    gap = [True, *(ch in MARKS for ch in phones), True]
    return torch.tensor(list(zip(gap, [True]+gap[:-1], gap[1:]+[True],
                                 [True, *(ch in MARKS and ch != " " for ch in phones), True],
                                 [True]+[False]*len(phones)+[True])), device=device, dtype=torch.float32)


class BoundaryPredictor(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.size = size
        self.project = nn.Sequential(nn.LayerNorm(size), nn.Linear(size, 64), nn.SiLU())
        self.predict = nn.Sequential(nn.Conv1d(69, 96, 3, padding=1), nn.SiLU(), nn.Dropout(.15),
                                     nn.Conv1d(96, 64, 3, padding=1), nn.SiLU(), nn.Conv1d(64, 5, 1))

    def forward(self, hidden, marks, mask):
        x = torch.cat((self.project(hidden), marks), -1) * mask.unsqueeze(-1)
        return self.predict(x.transpose(1, 2)).transpose(1, 2)

    def estimate(self, hidden, phones):
        f = flags(phones, hidden.device)
        return self(hidden.float(), f[None], torch.ones_like(f[None, :, 0]))[0], f[:, 0].bool()

    def adjust(self, hidden, duration, phones, strength):
        prediction, gap = self.estimate(hidden, phones)
        target = prediction[:, 0].clamp(0, 3.5).expm1()
        original = duration.float()
        # Preserve the requested reading rate while redistributing lexical time.
        spoken = ~gap
        if spoken.any():
            scale = original[spoken].sum()/target[spoken].sum().clamp_min(1)
            target[spoken] = (target[spoken]*scale).clamp(min=1)
        target[gap] = torch.minimum(target[gap], original[gap]+2)
        # Keep the context used by the frozen pitch encoder at both ends.
        target[[0, -1]] = original[[0, -1]]
        return original.lerp(target, strength)

    def levels(self, hidden, phones, alignment, audio, strength):
        prediction, gap = self.estimate(hidden, phones)
        indexes = alignment.cpu().numpy()
        counts = np.bincount(indexes, minlength=len(phones)+2)
        energy = np.square(audio.reshape(len(indexes), -1).astype(float)).mean(1)
        db = 10*np.log10(np.maximum(1e-10, np.bincount(indexes, energy, minlength=len(counts))
                                    /np.maximum(counts, 1)))
        gaps = gap.cpu().numpy()
        spoken = ~gaps & (counts > 0)
        if not spoken.any():
            return audio
        db -= np.percentile(db[spoken], 75)
        pred = prediction.detach().cpu()
        change = np.clip(pred[:, 1].numpy()*12-db, -2, 0)
        # Only attenuate the interior of a predicted quiet gap. Keep the transitions.
        quiet = pred[:, 2:].softmax(-1)[:, 0].numpy()
        change[gaps] = np.where((counts[gaps] >= 3) & (db[gaps] < -14),
                                -6*quiet[gaps], 0.)
        curve = change[indexes]
        transitions = np.r_[True, np.diff(indexes) != 0]
        curve[gaps[indexes] & (transitions | np.r_[transitions[1:], True])] = 0
        axis = (np.arange(len(indexes))+.5)*len(audio)/len(indexes)
        envelope = np.interp(np.arange(len(audio)), axis, curve)
        return audio*np.power(10., envelope*strength/20).astype(audio.dtype)


def load_boundary(path, split, device):
    state = torch.load(path, weights_only=True, map_location="cpu")
    if state["data"] != digest(split) or state["profile"] != digest(PROFILE):
        raise ValueError("timing source mismatch")
    model = BoundaryPredictor(state["size"])
    model.load_state_dict(state["weights"])
    return model.eval().requires_grad_(False).to(device)


def fit(folder, device, epochs):
    torch.manual_seed(377)
    torch.set_num_threads(4)
    pairs = folder/"pairs"
    split = pairs/"split.json"
    meta = json.loads(split.read_text())
    if meta["profile"] != digest(PROFILE) or meta["waveform"] != "recording":
        raise ValueError("recordings required")
    data = torch.load(pairs/"prosody.pt", map_location="cpu", weights_only=True)
    rows = meta["rows"]
    sets = {name: torch.tensor([i for i,r in enumerate(rows) if r["split"] == name], device=device)
            for name in ("train", "valid")}
    if set.intersection(*({r["article"] for r in rows if r["split"] == s} for s in sets)):
        raise ValueError("validation overlap")
    hidden, base, labels, marks = (pad_sequence(group, batch_first=True).float().to(device)
        for group in zip(*[(h, b, y, flags(r["ipa"], "cpu")) for (h,b,y),r in zip(data,rows,strict=True)]))
    model = BoundaryPredictor(hidden.shape[-1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=.00015)
    def loss(ids):
        f, y = marks[ids], labels[ids]
        mask = base[ids] > 0
        pred = model(hidden[ids], f, mask)
        units, level, airy, quiet = y.unbind(-1)
        filled = units.clamp_min(1)
        proportions = torch.stack((quiet, airy, (filled-quiet-airy)), -1)/filled.unsqueeze(-1)
        occupancy = -(proportions*pred[..., 2:].log_softmax(-1)).sum(-1)
        gap = f[...,0].bool()
        valid = mask & ~f[...,4].bool()
        target = units/SUB
        time_error = F.smooth_l1_loss(pred[...,0], target.log1p(), reduction="none", beta=.2)
        gain_error = F.smooth_l1_loss(pred[...,1], level/12, reduction="none", beta=.4)
        weight = valid*(1+gap.float())
        value = ((time_error+.15*gain_error)*weight+.1*occupancy*(gap & (units>0))).sum()/weight.sum()
        return value, (valid, gap, target, pred, level)
    history = []
    best = float("inf")
    for epoch in range(1,epochs+1):
        model.train()
        for ids in sets["train"][torch.randperm(len(sets["train"]), device=device)].split(48):
            opt.zero_grad(set_to_none=True)
            loss(ids)[0].backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2, error_if_nonfinite=True)
            opt.step()
        schedule.step()
        model.eval()
        with torch.no_grad():
            ids = sets["valid"]
            score, (valid,gap,target,pred,level) = loss(ids)
            info = dict(epoch=epoch, loss=score.item())
            for name,mask in (("phone", valid & ~gap), ("gap", valid & gap)):
                for key, estimate in (("raw", base[ids]), ("predicted", pred[...,0].clamp(0,3.5).expm1())):
                    info[name+"_"+key+"_mae_ms"] = 25*(estimate-target)[mask].abs().mean().item()
            info["level_mae_db"] = (pred[...,1]*12-level)[valid & ~gap].abs().mean().item()
            history.append(info)
            if score.item() < best:
                best, selected = score.item(), epoch
                save_weights(folder/"timing.pt", dict(size=model.size, weights=model.state_dict(),
                             data=digest(split), profile=digest(PROFILE)))
            print(info, flush=True)
    save_json(folder/"timing.json", dict(selected=selected, validation=history))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", default=28, type=int)
    args = parser.parse_args()
    if (args.folder/"timing.pt").exists():
        parser.error("timing checkpoint already exists")
    fit(args.folder, args.device, args.epochs)
