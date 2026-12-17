"""Capture or check fixed synthesis outputs using the selected narrator profile."""

import argparse
from array import array
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import wave

ROOT = Path(__file__).resolve().parents[1]
PHASE = ROOT / "results/persian-phase2"
sys.path.insert(0, str(PHASE))

CASES = {
    "persian": "اول نتایج آزمایش صبح را مرور کنید.",
    "persian-english": "لطفاً فایل JSON را بررسی کن و بگو [[en-US:Hello]].",
    "persian-french": "نتیجه را اعلام کن. [[fr-FR:Bonjour]]",
}
REGISTERS = ("colloquial", "colloquial-clear")


def digest(path):
    checksum = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def snapshot_existing(path):
    report = load(path)
    records = []
    for record in report["records"]:
        audio = record["audio"]
        wav = Path(record["audio_directory"]) / audio["wav"]
        if digest(wav) != audio["wav_sha256"]:
            raise ValueError(f"archived audio changed: {record['key']}")
        with wave.open(str(wav), "rb") as clip:
            sample_rate, samples = clip.getframerate(), clip.getnframes()
        records.append(dict(id=record["key"], text=record["text"], normalized=record["normalized"],
                            sample_rate=sample_rate, samples=samples, **audio))
    if len(records) != 197 or len({row["id"] for row in records}) != 197:
        raise ValueError("the archived suite must contain 197 distinct cases")
    return dict(asr=report["asr"], scoring_version=report["scoring_version"],
                summary=report["after"]["all"], records=records)


def inspect_wave(wav, key, *, smoke):
    with wave.open(str(wav), "rb") as clip:
        sample_rate, samples = clip.getframerate(), clip.getnframes()
        if smoke:
            if clip.getnchannels() != 1 or clip.getsampwidth() != 2:
                raise ValueError(f"{key}: expected mono PCM 16-bit audio")
            signal = array("h", clip.readframes(samples))
            if sys.byteorder != "little":
                signal.byteswap()
            if not signal or len(signal) != samples:
                raise ValueError(f"{key}: expected a complete audio signal")
            low, high = min(signal), max(signal)
            if low == high or low <= -32768 or high >= 32767:
                raise ValueError(f"{key}: output is flat or reaches the clipping limit")
    return sample_rate, samples


def render_cases(args):
    report = {"records": []}
    if not (args.audio_only or args.smoke):
        import torch
        from assess_spoken_regression import RecognitionAudit, SCORING_VERSION
        from audio_io import read_audio

        torch.set_num_threads(4)
        sys.path.insert(0, str(args.assets / "ava/package"))
        from ava_tts.text import number_to_words

        args.asr_beams = 3
        args.device = "cpu"
        recognition = RecognitionAudit(args)
        report.update(asr=recognition.signature, scoring_version=SCORING_VERSION)
    registers = REGISTERS[:1] if args.smoke else REGISTERS
    for lang, written in CASES.items():
        for register in registers:
            key = f"{lang}-{register}"
            wav = args.out / f"{key}.wav"
            run = subprocess.run(
                [sys.executable, "-B", str(PHASE / "synthesize.py"), "--assets", str(args.assets),
                 "--device", "cpu", "--text", written, "--register", register, "--out", str(wav),
                 *(["--no-voice-cleanup"] if args.previous_voice else [])],
                cwd=ROOT, check=True, stdout=subprocess.PIPE, text=True, encoding="utf-8",
            )
            generated = json.loads(run.stdout)
            sample_rate, samples = inspect_wave(wav, key, smoke=args.smoke)
            row = dict(id=key, text=written, normalized=generated["normalized"], sample_rate=sample_rate,
                       samples=samples, wav_sha256=digest(wav))
            if "asr" in report:
                row.update(recognition.score_pcm(row, read_audio(wav, sample_rate), number_to_words))
            report["records"].append(row)
            print(key, row["wav_sha256"], flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--asr-cli", type=Path)
    parser.add_argument("--asr-model", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--previous-voice", action="store_true",
                        help="check the previous narrator without the default noise treatments")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--capture-suite", type=Path, help="complete archived report used to create the baseline")
    mode.add_argument("--audio-only", action="store_true", help="require exact audio without running ASR")
    mode.add_argument("--smoke", action="store_true", help="render one short clip per language mix without ASR")
    args = parser.parse_args()
    if args.baseline is None:
        filename = "synthesis-baseline.json" if args.previous_voice else "synthesis-default.json"
        args.baseline = ROOT / "bench" / filename
    if not (args.audio_only or args.smoke) and not (args.asr_cli and args.asr_model):
        parser.error("comparison with recognition requires --asr-cli and --asr-model")
    if args.capture_suite and args.baseline.exists():
        parser.error("the baseline already exists")
    args.out.mkdir(parents=True, exist_ok=True)
    report = render_cases(args)
    if args.smoke:
        baseline = {row["id"]: row for row in load(args.baseline)["records"]}
        for row in report["records"]:
            before = baseline[row["id"]]
            for field in ("text", "normalized", "sample_rate"):
                if before[field] != row[field]:
                    raise ValueError(f"{row['id']}: changed {field}")
            row["audio_matches_baseline"] = all(before[field] == row[field] for field in ("samples", "wav_sha256"))
    (args.out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.smoke:
        mismatches = [row["id"] for row in report["records"] if not row["audio_matches_baseline"]]
        if mismatches:
            raise SystemExit(f"audio differs from baseline: {', '.join(mismatches)}")
        return
    if args.capture_suite:
        report["archived_suite"] = snapshot_existing(args.capture_suite)
        args.baseline.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return
    baseline = load(args.baseline)
    fields = ("id", "text", "normalized", "sample_rate", "samples", "wav_sha256")
    for before, after in zip(baseline["records"], report["records"], strict=True):
        for field in fields:
            if before[field] != after[field]:
                raise ValueError(f"{before['id']}: changed {field}")
    if not args.audio_only:
        for key in ("asr", "scoring_version", "records"):
            if report[key] != baseline[key]:
                raise ValueError(f"changed {key}")


if __name__ == "__main__":
    main()
