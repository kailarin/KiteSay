"""Audit saved WAVs against two transcripts and independent acoustic alignments."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch

from asr_scoring import SCORING_VERSION, clean, recognition_scores
from assess_spoken_regression import (
    DEFAULT_SPOKEN_REFERENCES, RecognitionAudit, approved_references, asr_model_artifacts,
    fixture_digest, fixtures, load_json,
)
from audio_io import read_audio
from phone_evidence import (
    MAX_WEAK_FRACTION, MIN_GAP, MIN_REVERSE, MIN_PHONE_SUPPORT,
    PhoneEvidence, attribution, choices, posteriors, resolve_local,
)
from phone_recognizer import SequenceEvidence, acoustic_encoder, extract, load_recognizer, recognize as phone_scores
from phone_probe import load_probe
from link_evidence import load_calibration
from prepare import AcousticAligner, PersianFrontend, ROOT, SR, save_json
from train import digest


def benchmark_rows(path):
    source = load_json(path)
    cases = list(fixtures(False))
    references = approved_references(DEFAULT_SPOKEN_REFERENCES, cases)
    if source["references_sha256"] != fixture_digest(references) or source["cases_sha256"] != fixture_digest(cases):
        raise ValueError("benchmark inputs or approved references changed")
    records = source["records"]
    if len(records) != len(cases) or {r["key"] for r in records} != references.keys():
        raise ValueError("expected complete benchmark coverage")
    by_key = {case["key"]: case for case in cases}
    rows = []
    for row in records:
        key = row["key"]
        case = by_key[key]
        audio = row["audio"]
        if (Path(audio["wav"]).name != audio["wav"] or row["text"] != case["text"]
                or row["spoken_reference"] != references[key]):
            raise ValueError(f"invalid source record: {key}")
        rows.append(dict(key=key, group="benchmark", reference=references[key], source="approved",
                         wav=str(path.parent / audio["wav"]), sha256=audio["wav_sha256"],
                         reference_ipa=case.get("reference_ipa"), acceptable_ipa=case.get("acceptable_ipa", []),
                         planned_ipa=row["ipa"], document=case.get("document", False)))
    return rows


def validate_rows(rows):
    keys = set()
    if not rows:
        raise ValueError("no audio records")
    for row in rows:
        if not all(isinstance(row.get(k), str) and row[k].strip()
                   for k in ("key", "group", "reference", "wav", "sha256")):
            raise ValueError("incomplete audio record")
        if row["key"] in keys:
            raise ValueError("duplicate audio key")
        keys.add(row["key"])
        path = Path(row["wav"])
        if path.suffix != ".wav" or digest(path) != row["sha256"]:
            raise ValueError(f"audio hash mismatch: {path}")


def recognize(rows, inputs, assets, model, device, output):
    rec = RecognitionAudit(SimpleNamespace(assets=assets, asr_model=model, asr_cli=None,
                                           device=device, asr_beams=3))
    records = {}
    for row in rows:
        pcm = read_audio(Path(row["wav"]), SR)
        case = dict(normalized=row["reference"], document=row.get("document", False))
        score = rec.score_pcm(case, pcm, None)
        records[row["key"]] = dict(sha256=row["sha256"], recognized=score["recognized"])
    report = dict(input_sha256=digest(inputs), signature=rec.signature, records=records)
    save_json(output, report)
    return report


def validate_transcripts(rows, reports, fingerprint):
    if len(reports) != 2:
        raise ValueError("two recognizers required")
    for report in reports:
        if (report["input_sha256"] != fingerprint or report["records"].keys() != {r["key"] for r in rows}
                or not report["signature"].get("model_sha256")):
            raise ValueError("incomplete or mismatched transcript report")
        for row in rows:
            transcript = report["records"][row["key"]]
            if row["sha256"] != transcript["sha256"] or not isinstance(transcript["recognized"], str):
                raise ValueError(f"transcript mismatch: {row['key']}")
    if reports[0]["signature"]["model_sha256"] == reports[1]["signature"]["model_sha256"]:
        raise ValueError("the two recognizers must have different weights")


def infer_phones(frontend, texts):
    # Batch similar lengths to limit padding. Never substitute the synthesis plan
    # for an unavailable reference or transcript.
    ordered = sorted(set(texts), key=lambda x: (len(x), x))
    output = {}

    def convert(batch):
        try:
            records = frontend.batch(batch, preserve_pauses=True)
        except ValueError:
            if len(batch) > 1:
                for text in batch:
                    convert([text])
            else:
                output[batch[0]] = None
            return
        for text, record in zip(batch, records, strict=True):
            output[text] = None if record.get("frontend_error") else record["ipa"]

    for i in range(0, len(ordered), 12):
        convert(ordered[i:i+12])
    return output


def evaluate(row, transcripts, phones, cardinal, aligner, frames, contrasts, probe=None, calibration=None, sequence=None):
    text = row["reference"]
    result = dict(key=row["key"], group=row["group"], sha256=row["sha256"], reference=text,
                  source=row.get("source", "manifest"), planned_ipa=row.get("planned_ipa"),
                  phone_source=(row.get("phone_source", "provided") if row.get("reference_ipa") else "inferred"),
                  readings=[], probes=[], attribution="review")
    for transcript in transcripts:
        scores = recognition_scores(text, transcript, cardinal=cardinal)
        status = ("match" if not scores["word_edits"] else "spacing" if not scores["char_edits"]
                  else "normalized" if not scores["normalized_char_edits"] else "different")
        result["readings"].append(dict(status=status, scores=scores, verdict="uncertain"))
    ipa = row.get("reference_ipa") or phones.get(text)
    if not ipa:
        return dict(result, error="unavailable reference phones")
    try:
        evidence = PhoneEvidence(frames, aligner.vocab, aligner.blank,
                                 [ipa, *row.get("acceptable_ipa", [])], probe=probe, calibration=calibration, sequence=sequence)
    except ValueError as exc:
        return dict(result, error=str(exc))
    result["alignment"] = evidence.summary
    if sequence is not None:
        result["decoded_phones"] = sequence.transcript
    if row.get("planned_ipa"):
        result["plan_check"] = evidence.compare(row["planned_ipa"])
    for reading in result["readings"]:
        if reading["status"] == "different":
            alternative = phones.get(reading["scores"]["recognized"])
            if alternative:
                reading.update(evidence.compare(alternative))
                reading["local"] = evidence.local_changes(alternative)
                resolve_local(reading)
            else:
                reading["reason"] = "unavailable transcript phones"
    for source, other in choices(text, contrasts):
        test = evidence.contrast(source["ipa"], other["ipa"])
        rivals = [i for i, transcript in enumerate(transcripts, 1)
                  if clean(other["text"]) != clean(source["text"])
                  and f" {clean(other['text'])} " in f" {clean(transcript)} "]
        cause = {"reference": "recognizer_risk" if rivals else "supported",
                 "alternative": "speech_risk"}.get(test["verdict"], "review")
        result["probes"].append(dict(expected=source["text"], rival=other["text"],
                                     rival_recognizers=rivals, attribution=cause, **test))
    result["attribution"] = attribution(result["readings"], result["probes"], evidence.usable)
    if (result.get("plan_check", {}).get("verdict") == "alternative"
            and result["attribution"] != "speech_risk"):
        result["attribution"] = "review"
    return result


def summarize(records):
    counts = Counter(row["attribution"] for row in records)
    errors = []
    for i in range(2):
        totals = Counter()
        for row in records:
            scores = row["readings"][i]["scores"]
            totals.update({k: v for k, v in scores.items() if isinstance(v, int)})
        errors.append(dict(totals))
    return dict(files=len(records), aligned=sum("alignment" in row for row in records),
                attribution=dict(counts), recognition=errors)


def run(args):
    torch.set_num_threads(4)
    rows = benchmark_rows(args.report) if args.report else load_json(args.inputs)
    validate_rows(rows)
    args.out.mkdir(parents=True, exist_ok=False)
    inputs = args.inputs
    if args.report:
        inputs = args.out / "inputs.json"
        save_json(inputs, rows)
    if args.transcripts:
        reports = [load_json(p) for p in args.transcripts]
    else:
        reports = [recognize(rows, inputs, args.assets, model, args.device, args.out / filename)
                   for model, filename in [(None, "primary.json"), (args.secondary_model, "secondary.json")]]
    validate_transcripts(rows, reports, digest(inputs))
    contrasts = load_json(args.contrasts) if args.contrasts else []
    frontend = PersianFrontend(args.assets, args.device, counted_phrases=True)
    texts = [r["reference"] for r in rows if not r.get("reference_ipa")]
    texts.extend(rec["recognized"] for report in reports for rec in report["records"].values()
                 if rec["recognized"].strip())
    phones = infer_phones(frontend, texts)
    print(f"Phonemized {len(phones)} unique texts", flush=True)
    aligner = AcousticAligner(args.assets / "align", args.device)
    checkpoint = args.phone_probe
    if checkpoint is None and not args.no_phone_probe:
        installed = ROOT / "models/quality/persian-phone-probe.pt"
        if installed.is_file():
            checkpoint = installed
            default_calibration = installed.with_name("persian-link-calibration.json")
            if args.calibration is None and not args.no_calibration and default_calibration.is_file():
                args.calibration = default_calibration
    probe = load_probe(checkpoint, args.assets / "align", args.device) if checkpoint else None
    calibration = load_calibration(args.calibration, checkpoint) if args.calibration else None
    if args.recognizer:
        independent = load_recognizer(args.recognizer, args.device)
        encoder = acoustic_encoder(args.device)
    records = []
    for i, row in enumerate(rows, 1):
        pcm = read_audio(Path(row["wav"]), SR)
        if probe is None:
            frames, probabilities = posteriors(aligner, pcm), None
        else:
            frames, probabilities = posteriors(aligner, pcm, probe)
        transcripts = [r["records"][row["key"]]["recognized"] for r in reports]
        sequence = None
        if args.recognizer:
            sequence = SequenceEvidence(phone_scores(independent, extract(encoder, Path(row["wav"]))))
        records.append(evaluate(row, transcripts, phones, frontend.cardinal, aligner, frames,
                                contrasts, probabilities, calibration, sequence))
        if i % 50 == 0:
            print(f"{i} waveforms", flush=True)
    groups = {g: summarize([r for r in records if r["group"] == g]) for g in sorted({r["group"] for r in rows})}
    result = dict(input_sha256=digest(inputs), scoring_version=SCORING_VERSION, device=args.device,
                  aligner=asr_model_artifacts(args.assets / "align"), recognizers=[r["signature"] for r in reports],
                  phone_recognizer=digest(args.recognizer) if args.recognizer else None,
                  phone_probe=digest(checkpoint) if checkpoint else None,
                  calibration=digest(args.calibration) if args.calibration else None,
                  thresholds=dict(min_gap=MIN_GAP, min_reverse=MIN_REVERSE, max_weak_fraction=MAX_WEAK_FRACTION,
                                  min_phone_support=MIN_PHONE_SUPPORT),
                  contrasts=contrasts, groups=groups, records=records)
    save_json(args.out / "report.json", result)
    print(json.dumps(groups, ensure_ascii=False))
    return int(any("error" in row for row in records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--report", type=Path, help="complete audio report with approved spoken references")
    source.add_argument("--inputs", type=Path, help="JSON manifest of WAV files with reference text and SHA-256")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--assets", type=Path, default=os.getenv("PERSIAN_TTS_ASSETS"))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    probe_options = parser.add_mutually_exclusive_group()
    probe_options.add_argument("--phone-probe", type=Path)
    probe_options.add_argument("--no-phone-probe", action="store_true")
    calibration_options = parser.add_mutually_exclusive_group()
    calibration_options.add_argument("--calibration", type=Path)
    calibration_options.add_argument("--no-calibration", action="store_true")
    parser.add_argument("--recognizer", type=Path, help="additional independent phone CTC checkpoint")
    parser.add_argument("--secondary-model", type=Path, default=ROOT / "models/quality/turbo")
    parser.add_argument("--transcripts", type=Path, nargs=2, help="reuse two matching transcription reports")
    parser.add_argument("--contrasts", type=Path, default=ROOT / "bench/persian_phone_contrasts.json",
                        help="JSON pairs of competing readings with text and IPA")
    arguments = parser.parse_args()
    if not arguments.assets:
        parser.error("provide --assets or PERSIAN_TTS_ASSETS")
    raise SystemExit(run(arguments))
