"""Train and select a Persian CTC recognizer on source-disjoint validation data."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from asr_scoring import edit_count
from phone_recognizer import ENCODER, LAYERS, PHONES, Recognizer, cache_features, checksum, normalized
from prepare import save_json
from train import save_weights

VALID = {"oh_f_nosejob", "oh_f_class", "oh_f_mask", "oh_f_istanbul1", "oh_f_istanbul2"}


def training_rows(corpus, extra, audit):
    manifest = json.loads((corpus/"reference.json").read_text())["rows"]
    inputs = extra/"speakers.json"
    auxiliary = json.loads(inputs.read_text())["rows"]
    labels = json.loads((extra/"inferred.json").read_text())
    if labels["source"] != checksum(inputs):
        raise ValueError("mismatched additional recordings")
    seen = {normalized(r["ipa"]) for r in manifest if r["split"] == "test"}
    excluded = {r["sha256"] for r in manifest if r["split"] == "test"}
    for r in json.loads(audit.read_text()):
        excluded.add(r["sha256"])
        if r.get("reference_ipa"):
            seen.add(normalized(r["reference_ipa"]))
    rows, skipped = [], []
    for r in manifest + auxiliary:
        if r.get("split") == "test":
            continue
        human = "spoken" in r
        key = r["id"]
        ipa = normalized(r["ipa"] if human else labels["labels"][r["text"]])
        split = "valid" if human and r["recording"] in VALID else "train"
        path = (corpus if human else extra)/r["wav"]
        if checksum(path) != r["sha256"]:
            raise ValueError(path)
        if ipa in seen or r["sha256"] in excluded or not set(ipa).intersection(PHONES[1:7]):
            skipped.append(key)
            continue
        seen.add(ipa)
        excluded.add(r["sha256"])
        rows.append(dict(id=key, sha256=r["sha256"], phones=ipa, human=human, split=split,
                         source=r["recording"] if human else r["speaker"],
                         seconds=r["samples"]/24000 if human else r["seconds"]))
    return rows, skipped


def build_batch(batch, device):
    lengths = torch.tensor([len(x) for x, *_ in batch], device=device)
    padded = torch.nn.utils.rnn.pad_sequence([x for x, *_ in batch], batch_first=True)
    return padded.to(device).float(), lengths


def loss_of(logp, labels, lengths):
    return F.ctc_loss(logp.transpose(0, 1), torch.tensor(sum(labels, []), device=logp.device),
                      lengths, torch.tensor([len(t) for t in labels], device=logp.device), reduction="none") / torch.tensor(
                          [len(t) for t in labels], device=logp.device)


@torch.no_grad()
def validation(net, valid, device):
    net.eval()
    errors = phones = vowel_errors = vowels = 0
    for i in range(0, len(valid), 32):
        batch = valid[i:i+32]
        x, lengths = build_batch(batch, device)
        out = net(x, lengths)[0].argmax(-1).cpu()
        for prediction, (features, target, _) in zip(out, batch):
            hyp = [i for i in torch.unique_consecutive(prediction[:len(features)]).tolist() if i]
            errors += edit_count(target, hyp)
            phones += len(target)
            expected = [t for t in target if t in (2, 3)]
            vowel_errors += edit_count(expected, [t for t in hyp if t in (2, 3)])
            vowels += len(expected)
    return errors/phones, vowel_errors/vowels


def train(dataset, out, feature_hash, device, weight, seed, epochs):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    net = Recognizer().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=.0015)
    train, valid = dataset
    width = 40
    batches = [train[i:i+width] for i in range(0, len(train), width)]
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=.0018, epochs=epochs,
                                                    steps_per_epoch=len(batches), pct_start=.15)
    best, history = float("inf"), []
    for epoch in range(epochs):
        start = time.monotonic()
        net.train()
        rng.shuffle(batches)
        for batch in batches:
            x, lengths = build_batch(batch, device)
            target = [r[1] for r in batch]
            scale = torch.tensor([1. if h else .45 for _, _, h in batch], device=device)
            scores, vowel = net(x, lengths)
            losses = loss_of(scores, target, lengths)
            if weight:
                losses += weight * loss_of(vowel, [[i for i in t if i <= 6] for t in target], lengths)
            loss = (losses * scale).sum()/scale.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5., error_if_nonfinite=True)
            opt.step()
            schedule.step()
        per, eo = validation(net, valid, device)
        score = per + .25 * eo
        record = dict(epoch=epoch+1, per=per, eo=eo, score=score, seconds=time.monotonic()-start)
        print(weight, record, flush=True)
        history.append(record)
        if score < best:
            best = score
            save_weights(out/"selected.pt", dict(state=net.state_dict(), epoch=epoch+1, weight=weight,
                         phones=PHONES, layers=LAYERS, encoder=feature_hash, split=checksum(out/"split.json")))
        save_json(out/f"scores-{weight}.json", history)
    return best


def run(corpus, extra, audit, cache, out, device, epochs):
    torch.set_num_threads(4)
    if not cache.exists():
        cache_features(corpus, extra, cache, device)
    details = json.loads((cache/"encoder.json").read_text())
    if details["encoder"] != checksum(ENCODER) or tuple(details["layers"]) != LAYERS:
        raise ValueError("stale acoustic cache")
    rows, skipped = training_rows(corpus, extra, audit)
    out.mkdir(parents=True, exist_ok=False)
    save_json(out/"split.json", dict(rows=rows, skipped=skipped, seed=4237, epochs=epochs, device=device,
              corpus=checksum(corpus/"reference.json"), labels=checksum(extra/"inferred.json")))
    print(Counter((r["split"], r["human"]) for r in rows), flush=True)
    dataset = ([], [])
    for r in rows:
        x = torch.from_numpy(np.load(cache/(r["sha256"]+".npy")))
        ids = [PHONES.index(c) for c in r["phones"]]
        if len(x) < len(ids)+sum(a==b for a,b in zip(ids,ids[1:])):
            raise ValueError(r["id"])
        dataset[r["split"] == "valid"].append((x, ids, r["human"]))
    for subset in dataset:
        subset.sort(key=lambda t: len(t[0]))
    scores = {}
    for weight in (0., .35):
        branch = out / f"variant-{weight}"
        branch.mkdir()
        (branch/"split.json").write_bytes((out/"split.json").read_bytes())
        scores[weight] = train(dataset, branch, details["encoder"], device, weight, 4237, epochs)
    winner = min(scores, key=scores.get)
    (out/"recognizer.pt").write_bytes((out/f"variant-{winner}"/"selected.pt").read_bytes())
    print("selected", winner, scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("corpus", "extra", "audit", "cache", "out"):
        parser.add_argument("--"+arg, type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--epochs", type=int, default=18)
    run(**vars(parser.parse_args()))
