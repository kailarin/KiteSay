"""Compare timing strengths and decoder retention on the recording validation split only."""
import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import assess_spoken_regression as audit
from decoder_pairs import PROFILE
from human_timing import load_boundary
from prepare import ROOT, save_json
from prosody import render_expressive
from train import digest, save_weights
from trial_vocoders import Replacement


def run(args):
    from metrics import Quality
    torch.set_num_threads(4)
    folder = args.folder
    split = folder/"pairs/split.json"
    meta = json.loads(split.read_text())
    valid = [r for r in meta["rows"] if r["split"] == "valid"]
    trained = folder/"fir-refined-anchored/best.pt"
    training = json.loads((trained.parent/"quality.json").read_text())
    if digest(args.parent) != training["initial"] or training["data"] != digest(split):
        raise ValueError("unmatched refinement")
    device = args.device
    quality = Quality(ROOT/"models/quality", device)
    recog = audit.RecognitionAudit(SimpleNamespace(assets=args.assets, asr_cli=None, asr_model=None,
                                                   device=device, asr_beams=3))
    engine = audit.AcousticAudit(args.assets, device, audit.load_json(PROFILE), recog)
    decoder = engine.model.decoder
    boundary = load_boundary(folder/"timing.pt", split, device)
    start = torch.load(args.parent, map_location="cpu", weights_only=True)
    final = torch.load(trained, map_location="cpu", weights_only=True)
    if final.get("data") != digest(split):
        raise ValueError("no matching trained weights")
    report = dict(data=digest(split), timing=digest(folder/"timing.pt"), parent=digest(args.parent),
                  refinement=digest(trained), asr=recog.signature, runs=[])
    for fraction in (0., 1., .5):
        weights = {k:torch.lerp(v, final["weights"][k], fraction) for k,v in start["weights"].items()}
        path = args.parent if not fraction else trained
        if fraction == .5:
            path = folder/"retained.pt"
            save_weights(path, dict(final, weights=weights, fraction=fraction, initial=digest(args.parent)))
        engine.model.decoder = Replacement(decoder, path)
        for strength in ((0., .65) if not fraction else (.35, .65)):
            options = dict(engine.options)
            if strength:
                options.update(timing=boundary, timing_strength=strength, soften_h_onsets=False)
            scores = []
            for row in valid:
                audio,_ = render_expressive(engine.model, engine.voice, row, style="neutral", **options)
                info = recog.score_pcm(dict(normalized=row["text"]), audio, None)
                scores.append(dict(id=row["id"], naturalness=quality.naturalness(audio), **info))
            stats = dict(fraction=fraction, strength=strength, decoder=digest(path),
                         naturalness=float(np.mean([r["naturalness"] for r in scores])),
                         **{k:sum(r[k] for r in scores) for k in ("char_edits","word_edits","spacing_word_edits")})
            print(stats, flush=True)
            report["runs"].append(dict(stats, scores=scores))
            save_json(folder/"validation.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("parent", type=Path)
    parser.add_argument("--assets", type=Path, default=os.environ.get("PERSIAN_TTS_ASSETS"))
    parser.add_argument("--device", default="cpu")
    run(parser.parse_args())
