"""Replay a fixed insertion of silence with both frozen and recomputed CTC evidence."""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf
import torch

from audio_io import read_audio
from decoder_pairs import MANIFEST, PROFILE
from prepare import AcousticAligner, ROOT, SR, save_json
from speech_boundaries import speech_targets
from train import digest


def measure(engine, tmp, ipa, clips, offsets, indexes):
    rows = []
    for i, wave in enumerate(clips):
        path = tmp/f"{i}.wav"
        sf.write(path, wave, SR, subtype="FLOAT")
        rows.append(dict(ipa=ipa, wav=str(path)))
    evidence = engine.batch(rows, retain_hits=True)

    def duration(i, fixed):
        source = evidence[0 if fixed else i]
        if "hits" not in source:
            raise ValueError(source["alignment_error"])
        hits = source["hits"]
        if fixed:
            hits = [[t+offsets[i](p) for t in group] for group,p in zip(hits,source["positions"],strict=True)]
        return 5*speech_targets(clips[i], ipa, hits, source["positions"])[0]

    original = duration(0, False)
    return {name:[int(duration(i, fixed)[j]-original[j]) for i,j in indexes]
            for name,fixed in (("fixed", True), ("realigned", False))}


def run(args):
    torch.set_num_threads(4)
    previous = json.loads(args.original.read_text())
    if previous["profile_sha256"] != digest(PROFILE) or previous["padding_ms"] != 400:
        raise ValueError("different baseline")
    source = {r["id"]:r for r in json.loads(MANIFEST.read_text())}
    engine = AcousticAligner(Path(os.environ["PERSIAN_TTS_ASSETS"])/"align", args.device)
    def wave(key):
        return read_audio(ROOT/source[key]["wav"], SR)
    result = dict(original=digest(args.original), padding_ms=400, edges=[], inside=[], excluded=[])
    with TemporaryDirectory() as tmp:
        for row in previous["edge_cases"]:
            key, ipa = row["id"], row["ipa"]
            x = wave(key)
            try:
                out = measure(engine, Path(tmp), ipa, [x,np.pad(x,(9600,0)),np.pad(x,(0,9600))],
                              [None, lambda _:20, lambda _:0], [(1,1),(2,-2)])
                result["edges"].append(dict(id=key, baseline=[row["start_added_ms"], row["end_added_ms"]], **out))
            except ValueError as error:
                result["excluded"].append([key,str(error)])
        for row in previous["inside_ms"]:
            a,b = row["first"],row["second"]
            left,right = source[a]["ipa"],source[b]["ipa"]
            x,y = wave(a), wave(b)
            pos = len(left)+1
            try:
                out = measure(engine, Path(tmp), left+" "+right, [np.r_[x,y], np.r_[x,np.zeros(9600),y]],
                              [None, lambda i:20 if i>pos else 0], [(1,j) for j in range(pos-1,pos+2)])
                result["inside"].append(dict(ids=[a,b], baseline=row["measured"], **out))
            except ValueError as error:
                result["excluded"].append([a,b,str(error)])
    for key in ("edges","inside"):
        for kind in ("baseline","fixed","realigned"):
            values = np.array([r[kind] for r in result[key]])
            print(key,kind,len(values),np.median(values,0),np.mean(np.abs(values),0))
    save_json(args.out, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", default="cpu")
    run(parser.parse_args())
