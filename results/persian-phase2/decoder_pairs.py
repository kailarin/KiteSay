"""Build aligned narrator features and teacher targets for offline vocoder trials."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
import re
from types import SimpleNamespace

import numpy as np
import soundfile as sf
import torch

from persian_runtime import load_start, apply_weights, mix_voice
from train import features, digest, prepare_selection
from prepare import ROOT, pin_recordings

PHASE = Path(__file__).resolve().parent
PROFILE = PHASE / "evaluation-selected-voice-confirmation/voice-one.json"
MANIFEST = PHASE / "scale-expanded.json"


def normalized(text):
    return re.sub(r"[^\w]", "", text.replace("ي", "ی").replace("ك", "ک"))


def shingles(text):
    return {text[j:j+12] for j in range(max(1, len(text)-11))}


def select(count, seed):
    rows = json.loads(MANIFEST.read_text())
    accepted, excluded = prepare_selection(rows, SimpleNamespace(min_margin=.35, max_low=.60))
    refused = Counter(excluded.values())
    blocked = [r for r in rows if r["split"] != "train"]
    for path in (ROOT / "bench").glob("*.json"):
        def texts(obj):
            if isinstance(obj, dict):
                for key, value in obj.items():
                    if key in ("text", "spoken_reference") and isinstance(value, str):
                        yield value
                    else:
                        yield from texts(value)
            elif isinstance(obj, list):
                for value in obj:
                    yield from texts(value)
        blocked.extend(dict(text=t) for t in texts(json.loads(path.read_text())))
    banned = {normalized(r["text"]) for r in blocked}
    pieces = set().union(*(shingles(t) for t in banned))
    seen = set()
    result = []
    random.Random(seed).shuffle(accepted)
    for r in pin_recordings(accepted):
        if not 1.6 <= r["seconds"] <= 6 or r["low_probability_fraction"] > .4:
            refused["length_or_confidence"] += 1
            continue
        key = normalized(r["text"])
        tags = shingles(key)
        if len(key) < 12 or key in banned or tags & pieces or not r["ipa"] or r["unknown"]:
            refused["short_overlap_or_phones"] += 1
            continue
        split = "valid" if int(hashlib.sha256(r["article"].encode()).hexdigest(), 16) % 12 == 0 else "train"
        if sum(x["split"] == split for x in result) >= (48 if split == "valid" else count):
            refused["budget"] += 1
            continue
        path = ROOT / r["wav"]
        checksum = digest(path)
        pcm, sr = sf.read(path)
        if (checksum in seen or pcm.ndim != 1 or sr != 24000 or abs(len(pcm)/sr-r["seconds"]) > .003
                or not np.isfinite(pcm).all() or abs(pcm).max() >= .9999 or np.std(pcm) < .001):
            refused["audio"] += 1
            continue
        result.append(dict(id=r["id"], article=r["article"], text=r["text"], ipa=r["ipa"],
                           split=split, seconds=r["seconds"], sha256=checksum))
        seen.add(checksum)
        pieces.update(tags)
        if len(result) == count + 48:
            break
    if len(result) != count + 48:
        raise ValueError("Insufficient distinct training and validation texts")
    return result, refused


def context(decoder, encoded, pitch, noise, style):
    f0 = decoder.F0_conv(pitch.unsqueeze(1))
    n = decoder.N_conv(noise.unsqueeze(1))
    x = decoder.encode(torch.cat([encoded, f0, n], 1), style)
    skip = decoder.asr_res(encoded)
    for layer in list(decoder.decode)[:-1]:
        x = layer(torch.cat([x, skip, f0, n], 1), style)
    return torch.cat([x, skip, f0, n], 1)


@torch.no_grad()
def build(out, count, device):
    out.mkdir(parents=True, exist_ok=False)
    seed = 392
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    rows, refused = select(count, seed)
    profile = json.loads(PROFILE.read_text())
    model, voice, identity = load_start(Path(os.environ["PERSIAN_TTS_ASSETS"]), device, profile["source"])
    weights = ROOT / profile["checkpoint"]
    if digest(weights) != profile["checkpoint_sha256"]:
        raise ValueError("Unexpected parent")
    apply_weights(model, weights, identity)
    voice = mix_voice(voice, None, *profile["voice_mix"], ROOT / profile["voice_file"])
    for i, row in enumerate(rows):
        speed = (.68, .78, .78, .94)[i % 4]
        _, encoded, pitch, noise, style = features(model, row["ipa"], voice, None, speed=speed)
        h = context(model.decoder, encoded, pitch, noise, style)
        y = model.decoder(encoded, pitch, noise, style).flatten()
        if y.numel() != h.shape[-1]*600 or not torch.isfinite(y).all() or not torch.isfinite(h.half()).all():
            raise ValueError(row["id"])
        row.update(speed=speed, frames=h.shape[-1])
        torch.save((h[0].half().cpu(), pitch.flatten().cpu(), y.cpu()), out / f"{i}.pt")
        if i % 100 == 0:
            print(i, h.shape, y.shape, flush=True)
    meta = dict(seed=seed, profile=digest(PROFILE), manifest=digest(MANIFEST), voice=digest(ROOT/profile["voice_file"]),
                checkpoint=digest(weights), exclusions=refused, rows=rows)
    (out / "split.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--count", type=int, default=1536)
    parser.add_argument("--device", default="cuda")
    opts = parser.parse_args()
    build(opts.output, opts.count, opts.device)
