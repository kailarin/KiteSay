"""Recompute phone evidence on pinned recordings for the human waveform experiment."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path

import torch

from decoder_pairs import MANIFEST, PROFILE, normalized, select, shingles
from prepare import AcousticAligner, ROOT, pin_recordings, save_json
from train import digest


def align(folder, texts, count, device):
    source = json.loads(MANIFEST.read_text())
    index = {r["id"]: r for r in source}
    if len(index) != len(source):
        raise ValueError("duplicate recording identifier")
    selected, rejected = select(count, 392)
    reserved = set().union(*(shingles(normalized(t)) for t in json.loads(texts.read_text())))
    selected = pin_recordings([dict(r, wav=index[r["id"]]["wav"]) for r in selected])
    if len({r["sha256"] for r in selected}) != len(selected):
        raise ValueError("duplicate audio")
    path = Path(os.environ["PERSIAN_TTS_ASSETS"]) / "align"
    engine = AcousticAligner(path, device)
    rows = []
    selected.sort(key=lambda r: r["seconds"])
    for start in range(0, len(selected), 8):
        part = selected[start:start+8]
        for row in part:
            if digest(ROOT / row["wav"]) != row["sha256"]:
                raise ValueError(row["id"])
        for row, evidence in zip(part, engine.batch(part, retain_hits=True), strict=True):
            if shingles(normalized(row["text"])) & reserved:
                rejected["listening_overlap"] += 1
            elif ("hits" not in evidence or evidence["reverse_margin"] < .35
                  or evidence["low_probability_fraction"] > .40):
                rejected["alignment_recheck"] += 1
            else:
                rows.append(dict(row, **evidence))
        if start % 200 == 0:
            print(start, len(rows), flush=True)
    if not rows or len({r["split"] for r in rows}) != 2:
        raise ValueError("empty recording split")
    save_json(folder / "evidence.json", dict(rows=rows, manifest=digest(MANIFEST),
              seed=392, profile=digest(PROFILE), aligner=digest(path/"pytorch_model.bin"),
              exclusions=dict(rejected), counts=dict(Counter(r["split"] for r in rows))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--count", type=int, default=3072)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if (args.folder/"evidence.json").exists():
        parser.error("choose a new directory")
    torch.set_num_threads(4)
    align(args.folder, args.folder/"texts.json", args.count, args.device)
