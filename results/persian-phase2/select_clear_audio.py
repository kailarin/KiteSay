"""Compare aligned renders offline. Keep the parent when acoustic checks disagree."""
import argparse
import os
from pathlib import Path
from shutil import copyfile

import numpy as np
import torch
from scipy.signal import resample_poly

import assess_spoken_regression as audit
from assess_frame_periodicity import periodicity
from audio_io import read_audio
from prepare import AcousticAligner, ROOT, SR, force_align, save_json, tokenize_phones
from train import digest


@torch.inference_mode()
def confidence(aligner, pcm, tokens):
    signal = resample_poly(pcm, 2, 3)
    inputs = aligner.feature([signal], sampling_rate=16000, padding=True,
                             return_attention_mask=True, return_tensors="pt").to(aligner.device)
    scores = aligner.model(**inputs).logits[0].float().log_softmax(-1).cpu().numpy()
    hits, _ = force_align(scores, tokens, aligner.blank)
    # Give short phones the same weight as long ones. Ignore blank frames.
    return float(np.mean([scores[h, t].mean() for h, t in zip(hits, tokens, strict=True)]))


def prefer_candidate(before, after):
    return (after["hits"] == 0 and after["peak"] < 1 and
            after["naturalness"] >= before["naturalness"] and
            after["confidence"] > before["confidence"])


class SpeechComparison:
    def __init__(self, assets, device):
        from metrics import Quality
        self.quality = Quality(ROOT/"models/quality", device)
        self.aligner = AcousticAligner(assets/"align", device)

    def compare(self, phones, before, after):
        try:
            tokens = tokenize_phones(phones, self.aligner.vocab)[0]
        except ValueError as error:
            return dict(use_candidate=False, reason=str(error))

        def measure(x):
            return dict(peak=float(np.abs(x).max()), hits=periodicity(x)["hits"],
                        naturalness=self.quality.naturalness(x),
                        confidence=confidence(self.aligner, x, tokens))

        parent, candidate = measure(before), measure(after)
        return dict(before=parent, after=candidate, use_candidate=prefer_candidate(parent, candidate))


def audio_path(folder, row):
    path = folder/row["audio"]["wav"]
    if path.parent != folder or digest(path) != row["audio"]["wav_sha256"]:
        raise ValueError(f"invalid audio for {row['key']}")
    return path


def select(comparison, parent, candidate, out):
    baseline, trial = [audit.load_json(folder/"report.json") for folder in (parent, candidate)]
    for field in ("cases_sha256", "profile_sha256", "references_sha256", "scoring_version", "asr"):
        if baseline[field] != trial[field]:
            raise ValueError(f"mismatched {field}")
    out.mkdir(parents=True, exist_ok=False)
    decisions, records = {}, []
    for old, new in zip(baseline["records"], trial["records"], strict=True):
        if any(old[k] != new[k] for k in ("key", "text", "ipa")) or old["key"] in decisions:
            raise ValueError("requires distinct IDs and identical phonetic inputs")
        a, b = audio_path(parent, old), audio_path(candidate, new)
        result = comparison.compare(old["ipa"], read_audio(a, SR), read_audio(b, SR))
        if new["audio"]["raw_clipped"]:
            result.update(use_candidate=False, reason="clipped")
        decisions[old["key"]] = result
        source, row = (b, new) if result["use_candidate"] else (a, old)
        copyfile(source, out/source.name)
        records.append(row)
    summary = audit.summarize(records)
    drops = audit.audio_regressions(records, baseline["records"])
    failures = [k for k in ("errors", "target_failures", "screening_misses", "raw_clipped")
                if summary["all"][k]]
    if drops:
        failures.append("case_audio_regression")
    failures.extend(k for k in ("wer", "cer", "spacing_wer")
                    if summary["all"][k] > baseline["summary"]["all"][k])
    report = {key: baseline[key] for key in
              ("cases_sha256", "profile_sha256", "references_sha256", "scoring_version", "asr")}
    report.update(parent_sha256=digest(parent/"report.json"), candidate_sha256=digest(candidate/"report.json"),
                  decisions=decisions, records=records, summary=summary,
                  comparison=dict(audio_regressions=drops), quality_failures=failures)
    save_json(out/"report.json", report)
    return failures


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "candidate", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--assets", type=Path, default=os.environ.get("PERSIAN_TTS_ASSETS"), required="PERSIAN_TTS_ASSETS" not in os.environ)
    args = parser.parse_args()
    torch.set_num_threads(4)
    failures = select(SpeechComparison(args.assets, args.device), args.parent, args.candidate, args.out)
    print(failures)
    raise SystemExit(int(bool(failures)))
