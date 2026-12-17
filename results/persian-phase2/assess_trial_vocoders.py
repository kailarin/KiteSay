"""Evaluate an explicit candidate against the locked narrator, never changing its profile."""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch

import assess_spoken_regression as audit
from decoder_pairs import PROFILE, normalized
from prepare import ROOT, PersianFrontend, save_json
from train import digest
from trial_vocoders import Replacement


def run(args):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    profile = audit.load_json(PROFILE)
    cases = list(audit.fixtures(False))
    refs = audit.approved_references(audit.DEFAULT_SPOKEN_REFERENCES, cases)
    if args.spell_initialisms and not args.texts:
        raise ValueError("use a separate text list for literal reading, preserving the approved benchmark")
    if args.texts:
        texts = audit.load_json(args.texts)
        if not isinstance(texts, list) or not all(isinstance(t, str) and t.strip() for t in texts):
            raise ValueError("Provide a JSON list of sentences")
        cases = [dict(text=t, key=f"sample-{i:02d}", source="listening", split="test")
                 for i, t in enumerate(texts, 1)]
        refs = {}
    if args.split:
        seen = {normalized(r["text"]) for r in audit.load_json(args.split)["rows"]}
        if any(normalized(r["text"]) in seen for r in cases):
            raise ValueError("training text overlap")
    recog = audit.RecognitionAudit(SimpleNamespace(assets=args.assets, asr_cli=None, asr_model=None,
                                                  device="cpu", asr_beams=3))
    report = dict(profile_sha256=digest(PROFILE), cases_sha256=audit.fixture_digest(cases),
                  references_sha256=audit.fixture_digest(refs), scoring_version=audit.SCORING_VERSION,
                  asr=recog.signature, decoder_sha256=digest(args.decoder) if args.decoder else None)
    if args.baseline:
        baseline = audit.load_json(args.baseline)
        for key in ("cases_sha256", "profile_sha256", "references_sha256", "scoring_version", "asr"):
            if report[key] != baseline[key]:
                raise ValueError(f"mismatched {key}")
    engine = audit.AcousticAudit(args.assets, "cpu", profile, recog)
    if args.restore_envelope and not args.voiced_bands:
        raise ValueError("spectral envelope restoration requires two-band synthesis")
    if args.voiced_bands:
        from voiced_decoder import VoicedDecoder
        if not args.human_timing or not args.decoder:
            raise ValueError("two-band synthesis requires the human timing and resampling checkpoints")
        engine.model.decoder = VoicedDecoder(engine.model.decoder, args.decoder, restore_envelope=args.restore_envelope)
        report["restore_envelope"] = args.restore_envelope
        report.update(voiced_bands=True, synthesis_sha256=digest(Path(__file__).with_name("voiced_decoder.py")))
    elif args.decoder:
        engine.model.decoder = Replacement(engine.model.decoder, args.decoder)
    if args.human_timing:
        from human_timing import load_boundary
        if not args.split or not args.decoder or not 0 < args.timing_strength <= 1:
            raise ValueError("human timing requires split, decoder and positive strength up to one")
        state = torch.load(args.decoder, weights_only=True, map_location="cpu")
        if state.get("data") != digest(args.split) or state.get("waveform") != "recording":
            raise ValueError("wrong training source")
        timing = load_boundary(args.human_timing, args.split, "cpu")
        engine.options.update(timing=timing, timing_strength=args.timing_strength, soften_h_onsets=False)
        report.update(training_sha256=digest(args.split), timing_sha256=digest(args.human_timing),
                      timing_strength=args.timing_strength, soften_h_onsets=False)
    frontend = PersianFrontend(args.assets, "cpu", counted_phrases=args.counted_phrases)
    report["counted_phrases"] = args.counted_phrases
    router = audit.VoiceRouter(ROOT / profile["foreign_voices"], "en-US", spell_initialisms=args.spell_initialisms)
    if args.spell_initialisms:
        report["spell_initialisms"] = True
    args.out.mkdir(parents=True, exist_ok=False)
    records = []
    with TemporaryDirectory() as tmp:
        for i, case in enumerate(cases, 1):
            if refs:
                case = dict(case, spoken_reference=refs[case["key"]])
            row, delivered, routed, options = audit.prepare_case(case, frontend, profile, router,
                                                                 Path(tmp) / "passage.txt")
            row["audio"] = engine.measure(row, delivered, args.out, routed=routed, args=options,
                                          router=router, frontend=frontend, foreign_python=ROOT/".venv/bin/python")
            records.append(row)
            if i % 10 == 0:
                print(i, flush=True)
    report.update(records=records, summary=audit.summarize(records))
    overall = report["summary"]["all"]
    failures = [k for k in ("errors", "target_failures", "screening_misses", "raw_clipped") if overall[k]]
    if args.baseline:
        report["comparison"] = audit.compare(records, baseline)
        drops = audit.audio_regressions(records, baseline["records"])
        report["comparison"]["audio_regressions"] = drops
        if drops:
            failures.append("case_audio_regression")
        for key in ("wer", "cer", "spacing_wer"):
            if overall[key] > baseline["summary"]["all"][key]:
                failures.append(key)
    report["quality_failures"] = failures
    save_json(args.out / "report.json", report)
    print(overall, failures)
    return int(bool(failures))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=os.environ.get("PERSIAN_TTS_ASSETS"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--spell-initialisms", action="store_true")
    parser.add_argument("--counted-phrases", action="store_true")
    parser.add_argument("--restore-envelope", action="store_true")
    parser.add_argument("--voiced-bands", action="store_true")
    parser.add_argument("--human-timing", type=Path)
    parser.add_argument("--timing-strength", type=float, default=.65)
    for name in ("decoder", "baseline", "split", "texts"):
        parser.add_argument("--" + name, type=Path)
    raise SystemExit(run(parser.parse_args()))
