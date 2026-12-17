"""Reproduce paired Persian narration and local quality measurements."""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
PHASE = ROOT / "results/persian-phase2"
CACHE = ROOT / "models/quality"
sys.path.insert(0, str(PHASE))

from assess_spoken_regression import AcousticAudit, prepare_case, recognition_cuts
from asr_scoring import recognition_scores
from audio_io import read_audio, write_sequence, playback_gain
from decoder_noise import decorrelate_frames
from evaluate import Recognizer
from metrics import Quality, measure, summarize
from prepare import PersianFrontend, SR
from prosody import render_expressive, shorten_edges, utterance_blocks
from synthesize import VoiceRouter
from train import digest

CASES = ROOT / "eval/cases.json"
SEEDS = (27, 71, 113)
PROFILE = PHASE / "evaluation-selected-voice-confirmation/voice-one.json"
PARENT = {
    "checkpoint": "results/persian-phase2/training-acoustic-phones-reference/step-480.pth",
    "checkpoint_sha256": "bfbda1abc28d7f3a39519e3ad1f98fa8bc2a2937f5079a7bf731fd4a9314be0c",
}
VARIANTS = {
    "baseline": {}, "edges": {}, "quote": {}, "diffuse": {},
    "timing": {"timing_strength": 0}, "accent": {"accent_strength": 0},
    "narration": {"delivery": "narration"}, "omni": {},
    "parent": PARENT, "parent_filtered": PARENT, "combined": PARENT,
}
FILTERED = {"diffuse", "parent_filtered", "combined"}
QUOTE_GAPS = {"combined", "quote"}


def save(path, value):
    part = path.with_suffix(".tmp")
    part.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False, default=float)+"\n")
    part.replace(path)


def load(path):
    return json.loads(path.read_text())


def seed_decoder(model, seed):
    # The production renderer resets the generator immediately before inference.
    def reset(module, inputs):
        torch.random.default_generator.manual_seed(seed)
        if model.device.type == "cuda":
            torch.cuda.default_generators[model.device.index].manual_seed(seed)
    return model.decoder.register_forward_pre_hook(reset)


def render(engine, delivered, seed, path, variant):
    handle = seed_decoder(engine.model, seed) if seed != 27 else None
    stats = []

    def phrases():
        for i, ((text, style, intensity), row) in enumerate(delivered):
            audio, info = render_expressive(engine.model, engine.voice, dict(row, id=f"input-{i}"),
                                            **dict(engine.options, style=style, intensity=intensity))
            if variant not in QUOTE_GAPS:
                text = row["normalized"]
            if variant in FILTERED:
                audio = decorrelate_frames(audio)
            stats.append(info)
            yield audio, style, text

    try:
        if len(delivered) == 1 and variant == "edges":
            audio, style, text = next(phrases())
            source = [(shorten_edges(audio), style, text)]
        else:
            source = phrases()
        blocks = list(utterance_blocks(source, delivery=engine.options["delivery"],
                                       quiet_tones=engine.reduce_quiet_tones, quiet_edges=engine.quiet_edges))
        _, _, gain = write_sequence(path, blocks, SR)
        return dict(joins=np.cumsum([len(x) for x in blocks])[:-1].tolist(), gain=gain, segments=stats)
    finally:
        if handle:
            handle.remove()


def synthesize(args, cases, frontend, folder, variant):
    profile = {**load(PROFILE), **VARIANTS[variant]}
    if variant in FILTERED:
        # Compare the delay-based treatment independently of frame suppression.
        profile["suppress_frame_tones"] = False
    router = VoiceRouter(ROOT/profile['foreign_voices'], "en-US")
    start = time.perf_counter()
    if variant == "omni":
        from omnivoice import OmniVoice
        engine = OmniVoice.from_pretrained(str(ROOT/"models/omnivoice"), device_map=args.device,
                                          local_files_only=True, use_safetensors=True,
                                          dtype=torch.float16 if args.device == 'cuda' else torch.float32)
        assert engine.sampling_rate == SR
        source = PHASE/"evaluation-pe-acoustic/listening/talk-base.wav"
        voice = engine.create_voice_clone_prompt(ref_audio=str(source),
            ref_text="هنوز بیداری؟ فکر کردم خوابیدی. بیا اینجا، گوش کن. صدای بارون رو می‌شنوی؟")
        profile = dict(reference=digest(source), model=digest(ROOT/"models/omnivoice/model.safetensors"))
    else:
        engine = AcousticAudit(args.assets, args.device, profile)
    render_id = uuid4().hex
    save(folder/"profile.json", dict(settings=profile, device=args.device, load_s=time.perf_counter()-start,
                                    variant=variant, seeds=SEEDS, cases_sha256=digest(CASES),
                                    render_id=render_id, case_ids=[case["id"] for case in cases],
                                    torch_version=torch.__version__, reduce_periodicity=variant in FILTERED,
                                    quote_gaps=variant in QUOTE_GAPS))
    for case in [dict(id='warmup', text='صبح به خیر.'), *cases]:
        uid = case["id"]
        start = time.perf_counter()
        record, delivered, routed, _ = prepare_case(dict(case, document="\n" in case['text']), frontend,
                                                     load(PROFILE) if variant == 'omni' else profile,
                                                     router, folder/"input.txt")
        if any(not shared for _, _, shared in routed):
            raise ValueError(f"unexpected foreign voice in {uid}")
        front = time.perf_counter()-start
        for seed in SEEDS[:1] if uid == 'warmup' else SEEDS:
            path = folder/f"{uid}-{seed}.wav"
            start = time.perf_counter()
            if variant == 'omni':
                random.seed(seed)
                np.random.seed(seed)
                torch.manual_seed(seed)
                audio, = engine.generate(text=record['normalized'], language='fa', voice_clone_prompt=voice)
                gain = playback_gain(audio)
                write_sequence(path, [audio*gain], SR)
                info = dict(joins=[], gain=gain)
            else:
                info = render(engine, delivered, seed, path, variant)
            elapsed = time.perf_counter()-start
            save(path.with_suffix('.json'), dict(id=uid, seed=seed, render_id=render_id, normalized=record["normalized"],
                 ipa=record["ipa"] if variant != 'omni' else None, styles=record["styles_observed"],
                 frontend=front, synthesis=elapsed, elapsed=front+elapsed, sha256=digest(path), **info))
        print(variant, uid, flush=True)


def render_identity(folder, variant, cases):
    profile = load(folder / "profile.json")
    if (profile.get("variant") != variant or profile.get("cases_sha256") != digest(CASES)
            or profile.get("case_ids") != [case["id"] for case in cases]
            or profile.get("seeds") != list(SEEDS) or not profile.get("render_id")):
        raise ValueError(f"saved render does not match this evaluation: {folder}; render it again")
    return profile["render_id"]


def score(args, cases, frontend, folder, variant, asr, quality, tiny, render_id):
    rows = []
    for case in cases:
        uid = case['id']
        reference = case.get('reference', case['text'])
        for seed in (0,) if variant == 'human' else SEEDS:
            if not seed:
                if 'human_sha256' not in case:
                    continue
                path = ROOT/f"data/prepared/manatts-24k/wavs/{uid}.wav"
                meta = dict(sha256=case['human_sha256'], joins=[], elapsed=0)
            else:
                path = folder/f"{uid}-{seed}.wav"
                meta = load(path.with_suffix('.json'))
                if (meta.get("render_id"), meta.get("id"), meta.get("seed")) != (render_id, uid, seed):
                    raise ValueError(f"waveform belongs to another render: {path}")
            if digest(path) != meta["sha256"]:
                raise ValueError(f"audio digest mismatch: {path}")
            audio = read_audio(path, SR)
            bounds = [0, *recognition_cuts(audio), len(audio)]

            def transcribe(engine):
                text = " ".join(engine(audio[a:b], max_new_tokens=180) for a,b in zip(bounds, bounds[1:]))
                return recognition_scores(reference, text, cardinal=frontend.cardinal)

            result = transcribe(asr)
            row = dict(id=uid, seed=seed, kind=case['kind'], elapsed=meta['elapsed'], sha256=meta["sha256"],
                       **result, **measure(path, result['words'], meta['joins']), **quality(audio))
            if tiny and 'human_sha256' in case:
                row['tiny'] = transcribe(tiny)
            rows.append(row)
        print("scored", variant, uid, flush=True)
    summary = {"all": summarize(rows)}
    summary["all"]["spacing_wer"] = sum(r["spacing_word_edits"] for r in rows) / sum(
        r["normalized_words"] for r in rows)
    for seed in SEEDS:
        group = [r for r in rows if r['seed']==seed]
        if group:
            summary[str(seed)] = summarize(group)
    save(folder/"scores.json", rows)
    save(folder/"summary.json", summary)
    print(variant, summary['all'], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets', type=Path, default=os.getenv('PERSIAN_TTS_ASSETS'))
    parser.add_argument('--device', choices=['cpu','cuda'], default='cuda')
    parser.add_argument('--out', type=Path, default=ROOT/"results/quality/run")
    parser.add_argument('--variants', nargs='+', choices=[*VARIANTS,'human'], default=["baseline", "human", "quote", "combined"])
    parser.add_argument('--split', choices=['dev','test','all'], default='all')
    parser.add_argument('--stage', choices=['both','render','score'], default='both')
    parser.add_argument('--pack', type=Path, help="new directory for level-matched held-out pairs")
    args = parser.parse_args()
    if args.pack and (args.split == "dev" or args.stage == "render" or
                      not {"baseline", "combined"} <= set(args.variants)):
        parser.error("--pack requires held-out scores for baseline and combined")
    if args.stage != "render":
        for name, expected in load(CASES.with_name("assets.json")).items():
            if digest(CACHE/name) != expected:
                raise ValueError(f"incorrect evaluation asset: {name}")
    if not args.assets:
        parser.error("set PERSIAN_TTS_ASSETS or pass --assets")
    if digest(CASES) != "368c2efefb3914a0bca6961547c8d76fb271432780e260bc72fc8a759465dde1":
        raise ValueError("evaluation cases changed")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    frontend = PersianFrontend(args.assets, args.device)
    jobs = []
    for split in ('dev','test') if args.split=='all' else (args.split,):
        cases = [c for c in load(CASES) if c['split']==split]
        for name in args.variants:
            if split=='test' and name=='human':
                continue
            folder = args.out/split/name
            if args.stage != "score":
                folder.mkdir(exist_ok=False, parents=True)
                if name != 'human':
                    synthesize(args, cases, frontend, folder, name)
            render_id = None
            if args.stage != "render":
                if name == "human":
                    folder.mkdir(exist_ok=True, parents=True)
                else:
                    render_id = render_identity(folder, name, cases)
            jobs.append((cases, folder, name, render_id))
    if args.stage != "render":
        quality = Quality(CACHE, args.device)
        asr = Recognizer(CACHE/"turbo", args.device)
        asr.model.float()
        tiny = Recognizer(args.assets/"asr", args.device) if 'human' in args.variants else None
        for cases, folder, name, render_id in jobs:
            score(args, cases, frontend, folder, name, asr, quality, tiny, render_id)
    if args.pack:
        from blind import build
        build(args.out, args.pack)


if __name__ == "__main__":
    main()
