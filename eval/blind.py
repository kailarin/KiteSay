"""Create level-matched copies only. Keep the answer key outside the listening directory."""
import argparse
import hashlib
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf
from metrics import METER, SR
from score_votes import pack_id


def write_listener(directory, key):
    page = Path(__file__).with_name("listen.html").read_text(encoding="utf-8")
    sources = "\n".join(
        f'<audio src="{number:02}-{side}.wav"></audio>'
        for number in range(1, len(key) + 1) for side in "AB"
    )
    rendered = page.replace("@AUDIO_SOURCES@", sources).replace("@PACK_ID@", pack_id(key))
    (directory/"index.html").write_text(rendered, encoding="utf-8")


def build(source, target, candidate="combined"):
    roles = ("baseline", candidate)
    folder = source / "test"
    entries = {}
    for role in roles:
        rows = json.loads((folder/role/"scores.json").read_text())
        entries[role] = {(r["id"], r["seed"]): r for r in rows}
        if len(entries[role]) != len(rows):
            raise ValueError(f"duplicate scored samples for {role}")
    cases = json.loads(Path(__file__).with_name("cases.json").read_text())
    expected = {(r["id"], seed) for r in cases if r["split"] == "test" for seed in (27,71,113)}
    if any(set(index) != expected for index in entries.values()):
        raise ValueError("incomplete held-out set")
    pairs = sorted(expected)
    rng = random.SystemRandom()
    rng.shuffle(pairs)
    sides = list("AB") * (len(pairs)//2)
    rng.shuffle(sides)
    target.parent.mkdir(exist_ok=True, parents=True)
    if target.exists():
        raise FileExistsError(target)
    key = []
    with TemporaryDirectory(dir=target.parent) as tmp:
        root = Path(tmp)/"pack"
        public = root/"listener"
        public.mkdir(parents=True)
        for number, ((uid, seed), side) in enumerate(zip(pairs, sides, strict=True), 1):
            tracks = {}
            for role in roles:
                path = folder/role/f"{uid}-{seed}.wav"
                if hashlib.sha256(path.read_bytes()).hexdigest() != entries[role][uid, seed]["sha256"]:
                    raise ValueError(f"mismatched waveform {path}")
                audio, rate = sf.read(path)
                if rate != SR or audio.ndim != 1:
                    raise ValueError(path)
                tracks[role] = audio / 10**(METER.integrated_loudness(audio)/20)
            gain = min(10**(-23/20), .94/max(abs(a).max() for a in tracks.values()))
            levels = {}
            waveforms = {}
            for slot in "AB":
                path = public/f"{number:02}-{slot}.wav"
                sf.write(path, tracks[candidate if slot==side else 'baseline']*gain, SR, subtype='PCM_16')
                levels[slot] = METER.integrated_loudness(sf.read(path)[0])
                waveforms[slot] = hashlib.sha256(path.read_bytes()).hexdigest()
            if not np.isfinite(list(levels.values())).all() or abs(levels['A']-levels['B']) > .1:
                raise ValueError(f"level mismatch at pair {number}")
            key.append(dict(number=number, id=uid, seed=seed, candidate=side, lufs=levels, waveforms=waveforms))
        (root/"key.json").write_text(json.dumps(key, indent=2)+"\n")
        write_listener(public, key)
        root.rename(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--candidate", choices=["quote","combined"], default="combined")
    args = parser.parse_args()
    build(args.source, args.target, args.candidate)
