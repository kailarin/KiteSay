"""Contrast spoken vowels with omissions, substitutions and spurious linking vowels."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from audio_io import read_audio
from link_evidence import fit, load_calibration
from phone_evidence import PhoneEvidence, phone_string, posteriors
from phone_probe import SHORT, VOWELS, SYMBOLS, load_probe
from prepare import AcousticAligner, SR, save_json
from train import digest


def trials(row):
    """Sample one occurrence per vowel, plus every unambiguous EZ tag."""
    ipa = phone_string(row["ipa"])
    tags = dict(row["ezafe"])
    options = defaultdict(list)
    for i, ch in enumerate(ipa):
        if ch in SHORT:
            options[ch].append(i)
    offset = 0
    for token in row["ipa"].split()[:-1]:
        offset += len(token)
        if ipa[offset-1] not in VOWELS and ipa[offset] not in VOWELS:
            options[""].append(offset)
        if ipa[offset-1] in VOWELS and ipa[offset] not in VOWELS and ipa[offset] != "j":
            options["je"].append(offset)
    for ch, indices in options.items():
        seed = int(sha256((row["id"]+ch).encode()).hexdigest(), 16)
        i = indices[seed % len(indices)]
        if ch == "je":
            yield "extra_ye", i, "", "je"
        elif ch:
            yield "replace_" + ch, i, ch, SHORT[(SHORT.index(ch)+1+seed%2) % 3]
            if i not in tags:
                yield "omit_" + ch, i, ch, ""
        else:
            yield "extra_e", i, "", "e"
    for i, kind in tags.items():
        assert ipa[i] == "e"
        yield "ezafe_" + kind, i, "e", ""
        if kind == "ye":
            assert ipa[i-1] == "j"
            yield "omit_ye", i-1, "je", ""


def measure(row, frames, support, vocab, blank, calibration):
    ipa = phone_string(row["ipa"])
    try:
        evidence = PhoneEvidence(frames, vocab, blank, [ipa], probe=support, calibration=calibration)
    except ValueError:
        return dict(id=row["id"], error="alignment")
    centers = [round(float(np.mean(hit))) for hit in evidence.hits]
    if len(centers) != len(ipa):
        return dict(id=row["id"], error="token_count")
    vowels = [[i, ch, centers[i], SYMBOLS[support[centers[i]].argmax()]]
              for i, ch in enumerate(ipa) if ch in SHORT]
    tests = []
    for group, i, source, target in trials(row):
        rival = ipa[:i]+target+ipa[i+len(source):]
        result = evidence.compare(rival, controlled=True)
        result.pop("alternative")
        tests.append(dict(group=group, index=i, **result))
    return dict(id=row["id"], usable=evidence.usable, vowels=vowels, tests=tests)


def assess(folder, assets, checkpoint, out, device, split, calibration=None):
    torch.set_num_threads(1)
    manifest = folder / "reference.json"
    data = json.loads(manifest.read_text())
    if (split == "test") != bool(calibration):
        raise ValueError("only the held-out test requires a development calibration")
    weights = load_calibration(calibration, checkpoint, manifest) if calibration else None
    encoder = AcousticAligner(assets / "align", device)
    probe = load_probe(checkpoint, assets / "align", device)
    records = []
    groups, previous = defaultdict(Counter), defaultdict(Counter)
    for row in data["rows"]:
        if row["split"] != split:
            continue
        path = folder / row["wav"]
        if digest(path) != row["sha256"]:
            raise ValueError(row["id"])
        frames, support = posteriors(encoder, read_audio(path, SR), probe)
        record = measure(row, frames, support, encoder.vocab, encoder.blank, weights)
        records.append(record)
        for t in record.get("tests", []):
            groups[t["group"]][t["verdict"]] += 1
            previous[t["group"]][t.get("prior_verdict", t["verdict"])] += 1
        if len(records) % 200 == 0:
            print(len(records), flush=True)
    out.mkdir(parents=True, exist_ok=False)
    save_json(out/"scores.json", dict(manifest=digest(manifest), split=split, checkpoint=digest(checkpoint),
                                      source=data["source"], counts=groups, previous=previous, records=records,
                                      calibration=digest(calibration) if calibration else None))
    if split == "development":
        calibrate(out)
    print(groups)


def calibrate(out):
    scores = json.loads((out / "scores.json").read_text())
    if scores["split"] != "development" or scores.get("calibration"):
        raise ValueError("expected uncalibrated development comparisons")
    trials = [t["link"] for row in scores["records"] for t in row.get("tests", [])
              if "link" in t and t["group"] in {"ezafe_e", "ezafe_ye", "omit_e", "omit_ye", "extra_e", "extra_ye"}]
    weights = {str(k): fit([r for r in trials if r["width"] == k]) for k in (1, 2)}
    save_json(out / "calibration.json", dict(weights=weights, version=1, source=scores["source"],
              manifest=scores["manifest"], checkpoint=scores["checkpoint"],
              counts=Counter(f'{r["width"]}/{r["sign"]}' for r in trials)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("folder", "assets", "checkpoint", "out"):
        parser.add_argument("--" + arg, required=True, type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--split", choices=["development", "test"], required=True)
    parser.add_argument("--calibration", type=Path)
    assess(**vars(parser.parse_args()))
