"""Replay the held-out phonetic contrasts and measure free sequence decoding."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from asr_scoring import edit_count
from assess_hambam import trials
from phone_recognizer import (ENCODER, LAYERS, SequenceEvidence, acoustic_encoder, checksum,
                              combine, extract, load_recognizer, normalized, recognize)
from prepare import AcousticAligner, SR, read_audio, save_json
from phone_evidence import posteriors
from phone_probe import SYMBOLS, load_probe


def matches(reference, decoded):
    # Align the unconstrained transcript for substitutions, insertions and deletions.
    costs = [list(range(len(decoded)+1))]
    for i, a in enumerate(reference, 1):
        row = [i]
        for j, b in enumerate(decoded, 1):
            row.append(min(row[-1]+1, costs[-1][j]+1, costs[-1][j-1]+(a != b)))
        costs.append(row)
    hits = Counter()
    i, j = len(reference), len(decoded)
    while i or j:
        if i and j and costs[i][j] == costs[i-1][j-1]+(reference[i-1] != decoded[j-1]):
            if reference[i-1] == decoded[j-1]:
                hits[reference[i-1]] += 1
            i, j = i-1, j-1
        elif i and costs[i][j] == costs[i-1][j]+1:
            i -= 1
        else:
            j -= 1
    return hits


def check(corpus, baseline, checkpoint, out, device, cache=None, assets=None, probe=None):
    torch.set_num_threads(2)
    net = load_recognizer(checkpoint, device)
    meta = torch.load(checkpoint, map_location="cpu", weights_only=True)
    split = checkpoint.parent/"split.json"
    if checksum(split) != meta["split"]:
        raise ValueError("training split mismatch")
    used = json.loads(split.read_text())["rows"]
    manifest = corpus/"reference.json"
    refs = [r for r in json.loads(manifest.read_text())["rows"] if r["split"] == "test"]
    previous = json.loads(baseline.read_text())
    if previous["manifest"] != checksum(manifest) or previous["split"] != "test":
        raise ValueError("not the original human test set")
    if ({r["sha256"] for r in refs} & {r["sha256"] for r in used}
            or {normalized(r["ipa"]) for r in refs} & {r["phones"] for r in used}
            or {r["recording"] for r in refs} & {r["source"] for r in used}):
        raise ValueError("train/test overlap")
    if cache:
        info = json.loads((cache/"encoder.json").read_text())
        if info["encoder"] != checksum(ENCODER) or tuple(info["layers"]) != LAYERS:
            raise ValueError("cache encoder mismatch")
    else:
        encoder = acoustic_encoder(device)
    centers = defaultdict(Counter)
    if assets or probe:
        if not (assets and probe) or checksum(probe) != previous["checkpoint"]:
            raise ValueError("provide original probe and alignment assets for center comparison")
        aligner = AcousticAligner(assets/"align", device)
        classifier = load_probe(probe, assets/"align", device)
    rows = []
    counts = defaultdict(lambda: defaultdict(Counter))
    correct, total, predicted = Counter(), Counter(), Counter()
    errors = 0
    for row, old in zip(refs, previous["records"], strict=True):
        path = corpus/row["wav"]
        if row["id"] != old["id"] or checksum(path) != row["sha256"]:
            raise ValueError(row["id"])
        x = torch.from_numpy(np.load(cache/(row["sha256"]+".npy"))) if cache else extract(encoder, path)
        scores = SequenceEvidence(recognize(net, x))
        if probe:
            _, probs = posteriors(aligner, read_audio(path, SR), classifier)
            for _, symbol, frame, prior in old["vowels"]:
                votes = scores.center(frame, probs[frame], SYMBOLS)
                if votes["previous"] != prior:
                    raise ValueError("previous frame predictions changed")
                centers[symbol]["total"] += 1
                for method, phone in votes.items():
                    centers[symbol][method] += int(phone == symbol)
        decoded = scores.transcript
        ref = normalized(row["ipa"])
        errors += edit_count(ref, decoded)
        correct.update(matches(ref, decoded))
        total.update(ref)
        predicted.update(decoded)
        tests = []
        for t, (group, i, source, target) in zip(old["tests"], trials(row), strict=True):
            if (t["group"], t["index"]) != (group, i):
                raise ValueError("changed contrast")
            other = ref[:i] + target + ref[i+len(source):]
            contrast = scores.compare(ref, other)
            merged = t.copy()
            if old["usable"]:
                combine(merged, contrast)
            tests.append(dict(group=group, index=i, prior=t["verdict"], result=merged["verdict"],
                              evidence=contrast))
            for mode, verdict in [("before", t["verdict"]), ("after", merged["verdict"])]:
                counts[group][mode][verdict] += 1
                counts["all"][mode][verdict] += 1
        rows.append(dict(id=row["id"], ipa=ref, decoded=decoded, tests=tests))
    phones = {c: dict(hits=correct[c], reference=total[c], predicted=predicted[c],
                      f1=2*correct[c]/(total[c]+predicted[c])) for c in "æeo"}
    summary = dict(errors=errors, phones=sum(total.values()), per=errors/sum(total.values()), vowels=phones)
    out.mkdir(exist_ok=False, parents=True)
    save_json(out/"report.json", dict(summary=summary, centers=centers, counts=counts, records=rows, baseline=checksum(baseline),
                                      checkpoint=checksum(checkpoint), manifest=checksum(manifest)))
    print(summary, counts["all"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("corpus", "baseline", "checkpoint", "out"):
        parser.add_argument("--"+arg, type=Path, required=True)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--probe", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    check(**vars(parser.parse_args()))
