"""Refine CTC predictions using their own soft alignments and manual annotations."""
import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch

from phone_recognizer import PHONES, load_recognizer, checksum
from train_phone_recognizer import build_batch, loss_of, validation
from prepare import save_json
from train import save_weights


def weighted_loss(logp, targets, lengths):
    # CTC returns the normalized gradient (prediction minus posterior).
    with torch.enable_grad():
        values = logp.detach().requires_grad_(True)
        losses = loss_of(values, targets, lengths)
        gradient = torch.autograd.grad(losses.sum(), values)[0]
        sizes = values.new_tensor([len(t) for t in targets])[:, None, None]
        valid = torch.arange(values.size(1), device=values.device)[None, :] < lengths[:, None]
        occupancy = (values.detach().exp()/sizes - gradient) * valid[:, :, None]
    weights = logp.new_ones(len(PHONES))
    weights[0] = .4
    weights[PHONES.index("e")] = 1.5
    weights[PHONES.index("o")] = 2.
    return -(logp * occupancy.clamp_min(0) * weights).sum((1, 2))


def refine(folder, cache, out, device):
    torch.set_num_threads(4)
    torch.manual_seed(1627)
    rng = random.Random(1627)
    parent = folder/"recognizer.pt"
    state = torch.load(parent, weights_only=True, map_location="cpu")
    if checksum(folder/"split.json") != state["split"]:
        raise ValueError("mismatched training manifest")
    net = load_recognizer(parent, device).requires_grad_(True)
    train, valid = [], []
    for row in json.loads((folder/"split.json").read_text())["rows"]:
        x = torch.from_numpy(np.load(cache/(row["sha256"]+".npy")))
        target = [PHONES.index(c) for c in row["phones"]]
        (valid if row["split"] == "valid" else train).append((x, target, row["human"]))
    train.sort(key=lambda row:len(row[0]))
    valid.sort(key=lambda row:len(row[0]))
    out.mkdir(exist_ok=False)
    opt = torch.optim.AdamW(net.parameters(), lr=.00025)
    batches = [train[i:i+40] for i in range(0, len(train), 40)]
    history = []
    best = float("inf")
    for epoch in range(9):
        if epoch:
            net.train()
            rng.shuffle(batches)
            for batch in batches:
                x, lengths = build_batch(batch, device)
                logp, _ = net(x, lengths)
                labels = [ids for _, ids, _ in batch]
                scale = logp.new_tensor([1. if human else .18 for _, _, human in batch])
                losses = loss_of(logp, labels, lengths) + .5 * weighted_loss(logp, labels, lengths)
                loss = (losses*scale).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 5., error_if_nonfinite=True)
                opt.step()
        per, eo = validation(net, valid, device)
        score = per + .25*eo
        history.append(dict(epoch=epoch, per=per, eo=eo, score=score))
        print(history[-1], flush=True)
        if score < best:
            best = score
            save_weights(out/"recognizer.pt", dict(state, state=net.state_dict(), parent=checksum(parent),
                                                   refinement=epoch))
        save_json(out/"scores.json", history)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("folder", "cache", "out"):
        parser.add_argument("--"+arg, type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    refine(**vars(parser.parse_args()))
