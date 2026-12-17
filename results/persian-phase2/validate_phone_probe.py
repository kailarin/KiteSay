"""Challenge both scorers with one vowel edit at a time on held-out recordings."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import torch

from audio_io import read_audio
from phone_evidence import PhoneEvidence, phone_string, posteriors
from phone_probe import SHORT, VOWELS, load_probe, recordings
from prepare import AcousticAligner, ROOT, SR, save_json
from train import digest


def alternatives(ipa):
    for i, symbol in enumerate(ipa):
        if symbol in SHORT:
            for other in SHORT:
                if other != symbol:
                    yield "substitution", i, symbol, other
            yield "deletion", i, symbol, ""
        elif i and symbol not in VOWELS and ipa[i-1] not in VOWELS:
            for other in SHORT:
                yield "insertion", i, "", other


def validate(folder, assets, checkpoint, out, device):
    torch.set_num_threads(1)
    rows = [r for r in recordings(folder) if r["split"] == "valid"]
    split = digest(folder / "pairs/split.json")
    probe = load_probe(checkpoint, assets / "align", device, split=split)
    aligner = AcousticAligner(assets / "align", device)
    counts = defaultdict(Counter)
    results = []
    for row in rows:
        path = ROOT / row["wav"]
        if digest(path) != row["sha256"]:
            raise ValueError(row["id"])
        frames, support = posteriors(aligner, read_audio(path, SR), probe)
        common = (frames, aligner.vocab, aligner.blank, [row["ipa"]])
        scorers = {"baseline": PhoneEvidence(*common), "enhanced": PhoneEvidence(*common, probe=support)}
        ipa = phone_string(row["ipa"])
        for kind, i, symbol, rival in alternatives(ipa):
            other = ipa[:i] + rival + ipa[i+len(symbol):]
            record = dict(id=row["id"], kind=kind, position=i, expected=symbol, rival=rival)
            for name, scorer in scorers.items():
                result = scorer.compare(other, controlled=True)
                record[name] = result["verdict"]
                counts[kind + " " + name][result["verdict"]] += 1
            results.append(record)
    out.mkdir(parents=True, exist_ok=False)
    save_json(out / "scores.json", dict(counts=counts, records=results, split=split,
                                       files=len(rows), checkpoint=digest(checkpoint)))
    print(dict(counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("folder", "assets", "checkpoint", "out"):
        parser.add_argument("--" + arg, required=True, type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    validate(**vars(parser.parse_args()))
