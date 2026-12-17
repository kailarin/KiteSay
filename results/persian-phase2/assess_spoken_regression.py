import argparse
from collections import OrderedDict, defaultdict
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch

from assess_domain_scale import missing_sequence, normalized_phones, normalized_words
from asr_scoring import SCORING_VERSION, edit_count, recognition_scores
from audio_io import playback_gain, read_audio, write_wav
from decoder_noise import decorrelate_frames
from evaluate import (
    ASR_DEFAULT_TOKENS, ASR_RATE, ASR_RESAMPLE, WHISPER_CPP_FLAGS, WHISPER_CPP_LANGUAGES, WHISPER_CPP_THREADS,
    WHISPER_CPP_TIMEOUT, Recognizer, WhisperCppRecognizer,
)
from learned_delivery import load_accent
from learned_timing import load_timing
from multilingual import WORD, language_of_word
from persian_runtime import apply_weights, load_start, mix_voice
from prepare import MARKS, ROOT, SR, PersianFrontend, save_json
from prosody import join_utterances, render_expressive, utterance_gaps
from synthesize import (
    VoiceRouter, phonemize_plan, render_multilingual, routed_turns, separate_voice_rows, shared_speaker_plan,
    utterances,
)
from train import digest


FIXTURES = ("persian_spoken_regression", "persian_pronunciation", "persian_context", "persian_release")
DEFAULT_SPOKEN_REFERENCES = ROOT / "bench" / "spoken-references.json"
PAUSES = re.compile(r"[,;:]")
WORD_LEFT = r"(?<![^\W\d_])"
WORD_RIGHT = r"(?![^\W\d_])"
DOCUMENT_RECOGNITION_TOKENS = 256
TRANSCRIPT_CACHE_LIMIT = 1024
RECOGNITION_WINDOW = 27 * SR
SILENCE_LOOKBACK = 2 * SR
SILENCE_FRAME = SR // 50
SILENCE_MIN_FRAMES = 6
SILENCE_DBFS = -45
ASR_ARTIFACT_TYPES = {".json", ".safetensors", ".bin", ".txt", ".model", ".tiktoken", ".vocab"}
SCORE_FIELDS = ("char_edits", "chars", "word_edits", "words", "normalized_char_edits", "normalized_chars",
                "normalized_word_edits", "normalized_words", "spacing_word_edits", "raw_clipped")
STRICT_CASE_METRICS = ("word_edits", "char_edits", "spacing_word_edits")


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fixtures(development_only):
    for source in FIXTURES:
        for case in load_json(ROOT / "bench" / f"{source}.json"):
            if source == "persian_spoken_regression":
                split = case.get("split", "development")
            elif source == "persian_pronunciation":
                split = case["split"]
            else:
                split = "development" if case.get("family") == "reviewed-development" else "test"
            if not development_only or split == "development":
                yield dict(case, source=source, split=split, key=f"{source}-{case['id']}")


def check_targets(case, normalized, ipa, styles):
    failures = [f"word:{target}" for target in case.get("target_ipa", ())
                if not re.search(WORD_LEFT + "(?:" + target + ")" + WORD_RIGHT, ipa)]
    if "pauses" in case and PAUSES.findall(ipa) != case["pauses"]:
        failures.append("pauses")
    if "expect" in case and not re.search(case["expect"], ipa):
        failures.append("existing-target")
    if "styles" in case and styles != case["styles"]:
        failures.append("styles")
    failures.extend(f"reading:{item}" for item in missing_sequence(case.get("expected", ()), normalized, normalized_words))
    broad_ipa_missing = missing_sequence(case.get("expected_ipa", ()), ipa, normalized_phones)
    reference = case.get("reference_ipa")
    if reference is None:
        return failures, broad_ipa_missing, None
    observed = [c for c in ipa if c not in MARKS]
    alternatives = [[c for c in form if c not in MARKS] for form in [reference, *case.get("acceptable_ipa", [])]]
    errors, length = min((edit_count(form, observed), len(form)) for form in alternatives)
    return failures, broad_ipa_missing, {"errors": errors, "phones": length}


def prepare_case(case, frontend, profile, router, document):
    is_document = case.get("document", False)
    if is_document:
        document.write_text(case["text"], encoding="utf-8")
    args = SimpleNamespace(text=case["text"], dialogue=None, text_file=document if is_document else None,
                           style=profile["style"], intensity=profile["intensity"], preserve_pauses=profile["preserve_pauses"],
                           register=profile["register"], foreign_voices=router is not None)
    planned = utterances(args)
    routed = []
    if router is not None:
        routed = list(routed_turns(router, planned, profile.get("shared_speaker", False)))
        delivered = []
        for turn, spans, shared in routed:
            if shared:
                delivered.extend(shared_speaker_plan(args, router, (), frontend, frontend.vocab,
                                                      routed=[(turn, spans, shared)]))
            else:
                parts = list(separate_voice_rows(args, turn, spans, frontend))
                if parts:
                    delivered.append((turn, dict(
                        normalized=" ".join(row["normalized"] if row else span.text for span, row in parts),
                        ipa=" ".join(row["ipa"] for _, row in parts if row))))
    else:
        delivered = list(phonemize_plan(frontend, planned, preserve_pauses=args.preserve_pauses,
                                       register=args.register, split_document=is_document))
    if not delivered:
        raise ValueError("no readable utterances")
    ipa = " ".join(row["ipa"] for _, row in delivered)
    styles = [turn[1] for turn, _ in delivered]
    normalized = " ".join(row["normalized"] for _, row in delivered)
    failures, broad_missing, gold = check_targets(case, normalized, ipa, styles)
    record = {**case, "ipa": ipa, "normalized": normalized, "styles_observed": styles,
              "assertion_failures": failures, "screening_ipa_missing": broad_missing, "gold_phones": gold}
    return record, delivered, routed, args


def recognition_language(text):
    scripts = {language_of_word(word[0]) for word in WORD.finditer(text)}
    return {frozenset({"fa"}): "persian", frozenset({"latin"}): "english"}.get(frozenset(scripts))


def asr_model_artifacts(root):
    artifacts = {}
    for path in sorted(root.iterdir()):
        if path.is_file() and not path.name.startswith(".") and path.suffix in ASR_ARTIFACT_TYPES:
            artifacts[path.name] = digest(path)
    return artifacts


def asr_linked_libraries(executable):
    ldd = shutil.which("ldd")
    if ldd is None:
        return None
    result = subprocess.run([ldd, str(executable)], capture_output=True, text=True, timeout=30)
    if result.returncode:
        return None
    libraries = {}
    for line in result.stdout.splitlines():
        name, separator, target = line.strip().partition(" => ")
        resolved = (target if separator else name).split(" (0x", 1)[0]
        if resolved.startswith("/"):
            path = Path(resolved)
            libraries[name if separator else path.name] = digest(path)
    return libraries


def recognition_cuts(pcm):
    cuts = []
    position = 0
    while position + RECOGNITION_WINDOW < len(pcm):
        limit = position + RECOGNITION_WINDOW
        probe_start = limit - SILENCE_LOOKBACK
        frames = pcm[probe_start:limit].reshape(-1, SILENCE_FRAME)
        quiet = np.mean(np.square(frames), axis=1) <= 10 ** (SILENCE_DBFS / 10)
        position = limit
        for stop in range(len(quiet), SILENCE_MIN_FRAMES - 1, -1):
            if quiet[stop - SILENCE_MIN_FRAMES:stop].all():
                position = probe_start + (2 * stop - SILENCE_MIN_FRAMES) * SILENCE_FRAME // 2
                break
        cuts.append(position)
    return cuts


class RecognitionAudit:
    def __init__(self, args):
        model = args.asr_model or args.assets / "asr"
        self.transcripts = OrderedDict()
        self.signature = dict(beams=args.asr_beams, device=args.device, input_rate=SR, decoder_rate=ASR_RATE,
                              resample_ratio=list(ASR_RESAMPLE), sample_window=RECOGNITION_WINDOW,
                              window_policy=dict(name="silence-before-limit-v1", lookback_samples=SILENCE_LOOKBACK,
                                                 frame_samples=SILENCE_FRAME, min_quiet_frames=SILENCE_MIN_FRAMES,
                                                 quiet_dbfs=SILENCE_DBFS),
                              language_policy="persian-english-or-auto-v1",
                              runtime={"scipy": version("scipy")})
        if args.asr_cli is None:
            engine = Recognizer(model, args.device, beams=args.asr_beams)
            self.decode = lambda audio, language, tokens: engine(audio, language=language, max_new_tokens=tokens)
            artifacts = asr_model_artifacts(model)
            self.signature.update(engine="transformers", model_files=artifacts,
                                  model_sha256=artifacts.get("model.safetensors") or fixture_digest(artifacts),
                                  decoder=dict(task="transcribe", do_sample=False, attention_mask=True,
                                               skip_special_tokens=True, sentence_tokens=ASR_DEFAULT_TOKENS,
                                               document_tokens=DOCUMENT_RECOGNITION_TOKENS))
            self.signature["runtime"].update({name: version(name) for name in ("torch", "transformers", "tokenizers")})
        else:
            engine = WhisperCppRecognizer(args.asr_cli, model, args.device, beams=args.asr_beams)
            self.decode = lambda audio, language, tokens: engine(audio, language=language)
            self.signature.update(engine="whisper.cpp", model_sha256=digest(engine.model),
                                  executable_sha256=digest(engine.executable),
                                  linked_libraries=asr_linked_libraries(engine.executable),
                                  decoder=dict(threads=WHISPER_CPP_THREADS, flags=[*engine.options, *WHISPER_CPP_FLAGS],
                                               language_options={key or "automatic": value for key, value in
                                                                 WHISPER_CPP_LANGUAGES.items()},
                                               input_format="PCM_16", timeout=WHISPER_CPP_TIMEOUT))
            self.signature["runtime"]["soundfile"] = version("soundfile")

    def score_pcm(self, record, pcm, cardinal):
        if not len(pcm):
            raise ValueError("cannot transcribe empty audio")
        text = record.get("spoken_reference", record["normalized"])
        language = recognition_language(text)
        tokens = DOCUMENT_RECOGNITION_TOKENS if record.get("document") else ASR_DEFAULT_TOKENS
        cuts = recognition_cuts(pcm)
        key = (fixture_digest(self.signature), hashlib.sha256(np.ascontiguousarray(pcm)).digest(),
               pcm.dtype.str, pcm.shape, language, tokens, tuple(cuts))
        if key in self.transcripts:
            recognized = self.transcripts[key]
            self.transcripts.move_to_end(key)
        else:
            boundaries = [0, *cuts, len(pcm)]
            recognized = " ".join(self.decode(pcm[start:stop], language, tokens)
                                  for start, stop in zip(boundaries, boundaries[1:]))
            self.transcripts[key] = recognized
            if len(self.transcripts) > TRANSCRIPT_CACHE_LIMIT:
                self.transcripts.popitem(last=False)
        result = dict(recognition_scope="by-window" if cuts else "complete", recognition_language=language or "automatic",
                      reference_source="approved" if "spoken_reference" in record else "frontend",
                      **recognition_scores(text, recognized, cardinal=cardinal))
        if cuts:
            result["recognition_cut_samples"] = cuts
        return result


class AcousticAudit:
    reduce_quiet_tones = False
    quiet_edges = False

    def __init__(self, assets, device, profile, recognition=None):
        self.model, base_voice, identity = load_start(assets, device, profile["source"])
        checkpoint = ROOT / profile["checkpoint"]
        if profile.get("checkpoint_sha256") and digest(checkpoint) != profile["checkpoint_sha256"]:
            raise ValueError("reference checkpoint fingerprint differs from profile")
        apply_weights(self.model, checkpoint, identity)
        voice_path = ROOT / profile["voice_file"] if profile.get("voice_file") else None
        self.voice = mix_voice(base_voice, assets, *profile["voice_mix"], voice_path)
        self.options = {key: profile[key] for key in ("speed", "intensity", "delivery", "timing_strength", "accent_strength")}
        self.options["register"] = profile["register"]
        self.options["accent"] = load_accent(ROOT / profile["accent_model"], device) if profile.get("accent_model") else None
        self.options["timing"] = load_timing(ROOT / profile["timing_model"], device) if profile.get("timing_model") else None
        self.reduce_periodicity = profile.get("reduce_periodicity", False)
        self.quiet_edges = profile.get("quiet_edges", False)
        self.reduce_quiet_tones = profile.get("reduce_quiet_tones", False)
        self.options["suppress_frame_tones"] = profile.get("suppress_frame_tones", False)
        self.options["soften_h_onsets"] = profile.get("soften_h_onsets", False)
        if self.reduce_periodicity and self.options["suppress_frame_tones"]:
            raise ValueError("choose only one decoder noise treatment")
        self.recognition = recognition

    def measure(self, record, delivered, folder, *, routed, args, router, frontend, foreign_python):
        if any(not shared for _, _, shared in routed):
            filename = record["key"] + ".wav"
            args.out, args.foreign_python = folder / filename, foreign_python
            args.reduce_periodicity = self.reduce_periodicity
            args.reduce_quiet_tones = self.reduce_quiet_tones
            args.quiet_edges = self.quiet_edges
            vars(args).update({k: v for k, v in self.options.items() if k not in {"accent", "timing"}})
            result = render_multilingual(args, router, routed, frontend, self.model, self.voice,
                                         self.options["accent"], self.options["timing"])
            pcm = read_audio(args.out, SR)
            return dict(wav=filename, seconds=len(pcm) / SR, utterances=len(result["styles"]),
                        raw_peak=result["peak"], raw_clipped=result["clipped_samples"],
                        rms=float(np.sqrt(np.mean(pcm**2))), wav_sha256=digest(args.out),
                        **self.recognition.score_pcm(record, pcm, frontend.cardinal))
        rendered = [render_expressive(self.model, self.voice, dict(row, id=record["key"]), style=turn[1],
                                      **dict(self.options, intensity=turn[2])) for turn, row in delivered]
        phrases = [(decorrelate_frames(item[0]) if self.reduce_periodicity else item[0], turn[1])
                   for item, (turn, _) in zip(rendered, delivered, strict=True)]
        audio = join_utterances(phrases, delivery=self.options["delivery"],
                                quiet_tones=self.reduce_quiet_tones, quiet_edges=self.quiet_edges,
                                gaps=utterance_gaps([turn[0] for turn, _ in delivered]))
        filename = record["key"] + ".wav"
        peak = float(np.abs(audio).max())
        playback = audio * playback_gain(audio)
        pcm = write_wav(folder / filename, playback, SR)
        return dict(wav=filename, seconds=len(pcm) / SR, utterances=len(rendered), raw_peak=peak,
                    raw_clipped=sum(item[1]["clipped_samples"] for item in rendered),
                    rms=float(np.sqrt(np.mean(pcm**2))), wav_sha256=digest(folder / filename),
                    **self.recognition.score_pcm(record, pcm, frontend.cardinal))


def summarize(records):
    groups = defaultdict(list)
    for record in records:
        for name in ("all", record["split"], record["source"]):
            groups[name].append(record)
    summary = {}
    for name, rows in groups.items():
        scored = [row for row in rows if "audio" in row]
        gold = [row["gold_phones"] for row in rows if row.get("gold_phones")]
        summary[name] = dict(cases=len(rows), errors=sum("error" in row for row in rows),
                             target_failures=sum(bool(row.get("assertion_failures")) for row in rows),
                             screening_misses=sum(bool(row.get("screening_ipa_missing")) for row in rows),
                             gold_phone_edits=sum(item["errors"] for item in gold),
                             gold_phones=sum(item["phones"] for item in gold), audio_cases=len(scored))
        if scored:
            totals = {k: sum(row["audio"][k] for row in scored) for k in SCORE_FIELDS}
            summary[name].update(totals)
            summary[name]["cer"] = totals["char_edits"] / totals["chars"] if totals["chars"] else None
            summary[name]["wer"] = totals["word_edits"] / totals["words"] if totals["words"] else None
            summary[name]["normalized_cer"] = (totals["normalized_char_edits"] / totals["normalized_chars"]
                                               if totals["normalized_chars"] else None)
            for name_of_score, count in (("normalized_wer", "normalized_word_edits"),
                                         ("spacing_wer", "spacing_word_edits")):
                summary[name][name_of_score] = totals[count] / totals["normalized_words"] if totals["normalized_words"] else None
        if gold and summary[name]["gold_phones"]:
            summary[name]["phone_error_rate"] = summary[name]["gold_phone_edits"] / summary[name]["gold_phones"]
    return summary


def compare(records, previous):
    baseline = {row["key"]: row for row in previous["records"]}
    if baseline.keys() != {row["key"] for row in records}:
        raise ValueError("comparison requires the same case IDs")
    fixed, new_failures, changes = [], [], []
    for row in records:
        before = baseline[row["key"]]
        if row["text"] != before["text"] or row["split"] != before["split"]:
            raise ValueError(f"case {row['key']} differs between runs")
        old = set(before.get("assertion_failures", [])) | ({"error"} if "error" in before else set())
        new = set(row.get("assertion_failures", [])) | ({"error"} if "error" in row else set())
        if old - new:
            fixed.append(dict(key=row["key"], split=row["split"], checks=sorted(old-new)))
        if new - old:
            new_failures.append(dict(key=row["key"], split=row["split"], checks=sorted(new-old)))
        if row.get("ipa") != before.get("ipa"):
            changes.append(dict(key=row["key"], split=row["split"], before=before.get("ipa"), after=row.get("ipa")))
    return dict(fixed=fixed, new_failures=new_failures, changed_ipa=changes)


def audio_regressions(records, baseline):
    previous = {row["key"]: row["audio"] for row in baseline if "audio" in row}
    if len(previous) != len(records):
        raise ValueError("strict audio comparison requires a baseline with audio for every case")
    changes = []
    for row in records:
        if "audio" not in row:
            continue
        before, after = previous[row["key"]], row["audio"]
        increased = {metric: {"before": before[metric], "after": after[metric]}
                     for metric in STRICT_CASE_METRICS if after[metric] > before[metric]}
        if increased:
            changes.append(dict(key=row["key"], split=row["split"], increased=increased))
    return changes


def fixture_digest(cases):
    return hashlib.sha256(json.dumps(cases, sort_keys=True).encode()).hexdigest()


def approved_references(path, cases):
    pack = load_json(path)
    if not isinstance(pack, dict) or pack.get("status") != "approved" or not isinstance(pack.get("references"), list):
        raise ValueError("spoken references require an approved reference file")
    entries = {}
    for entry in pack["references"]:
        if not isinstance(entry, dict) or not all(isinstance(entry.get(field), str) and entry[field].strip()
                                                  for field in ("id", "text", "spoken_reference")):
            raise ValueError("each reference requires id, text, and spoken_reference")
        if entry["id"] in entries:
            raise ValueError(f"duplicate spoken reference: {entry['id']}")
        entries[entry["id"]] = entry
    references = {}
    for case in cases:
        key = case["key"]
        if key not in entries:
            raise ValueError(f"missing approved spoken reference: {key}")
        if entries[key]["text"] != case["text"]:
            raise ValueError(f"spoken reference source text differs: {key}")
        references[key] = entries[key]["spoken_reference"].strip()
    return references


def reuse_record(record, source, out, recognition, cardinal):
    old = record["audio"]
    name = Path(old["wav"])
    if name.name != old["wav"] or name.suffix != ".wav":
        raise ValueError("saved report must refer to WAV files next to the report")
    if not old.get("wav_sha256"):
        raise ValueError(f"saved report has no WAV SHA-256: {name}")
    wav = source / name
    fingerprint = digest(wav)
    if old["wav_sha256"] != fingerprint:
        raise ValueError(f"saved WAV differs from its report: {name}")
    pcm = read_audio(wav, SR)
    metrics = recognition.score_pcm(record, pcm, cardinal)
    shutil.copyfile(wav, out / name)
    return {**record, "audio": {**old, **metrics, "wav_sha256": fingerprint}}


def run(args):
    torch.set_num_threads(4)
    profile = load_json(args.profile)
    cases = list(fixtures(args.development_only))
    cases_sha256 = fixture_digest(cases)
    reference_path = args.spoken_references or DEFAULT_SPOKEN_REFERENCES
    references = {} if args.text_only else approved_references(reference_path, cases)
    references_sha256 = fixture_digest(references) if references else None
    if references:
        cases = [dict(case, spoken_reference=references[case["key"]]) for case in cases]
    args.out.mkdir(parents=True, exist_ok=True)
    recognition = None if args.text_only else RecognitionAudit(args)
    profile_sha256 = digest(args.profile)
    if args.reuse_audio:
        saved = load_json(args.reuse_audio)
        if saved["cases_sha256"] != cases_sha256 or saved["profile_sha256"] != profile_sha256:
            raise ValueError("saved audio belongs to different test cases or a different narrator profile")
        if args.reuse_audio.resolve().parent == args.out.resolve():
            raise ValueError("reused audio and the new report must have different output directories")
        if ([(row["key"], row["text"]) for row in saved["records"]] !=
                [(case["key"], case["text"]) for case in cases]
                or any("audio" not in record for record in saved["records"])):
            raise ValueError("saved report needs audio for every case")
        sys.path.insert(0, str(args.assets / "ava/package"))
        from ava_tts.text import number_to_words

        records = []
        for i, record in enumerate(saved["records"], 1):
            record = {key: value for key, value in record.items() if key != "spoken_reference"}
            if references:
                record["spoken_reference"] = references[record["key"]]
            records.append(reuse_record(record, args.reuse_audio.resolve().parent, args.out, recognition,
                                        number_to_words))
            if i % 25 == 0:
                print(f"{i} saved clips", flush=True)
    else:
        records = render_cases(args, cases, profile, recognition)

    report = dict(profile_sha256=profile_sha256, cases_sha256=cases_sha256, scoring_version=SCORING_VERSION,
                  references_sha256=references_sha256,
                  asr=recognition.signature if recognition is not None else None,
                  summary=summarize(records), records=records)
    overall = report["summary"]["all"]
    limits = {"phone_error_rate": args.max_phone_error_rate, "wer": args.max_wer, "cer": args.max_cer,
              "spacing_wer": args.max_spacing_wer}
    if args.baseline:
        previous = load_json(args.baseline)
        if report["cases_sha256"] != previous["cases_sha256"]:
            raise ValueError("the test cases changed")
        report["comparison"] = compare(records, previous)
        if args.strict and not args.text_only:
            if previous.get("scoring_version") != report["scoring_version"] or previous.get("asr") != report["asr"]:
                raise ValueError("strict audio comparison requires the same scoring version and recognizer")
            if previous.get("references_sha256") != references_sha256:
                raise ValueError("strict audio comparison requires the same spoken references")
            old = previous["summary"]["all"]
            if old["audio_cases"] != overall["cases"]:
                raise ValueError("strict audio comparison requires a baseline with audio for every case")
            report["comparison"]["audio_regressions"] = audio_regressions(records, previous["records"])
            for metric in ("wer", "cer", "spacing_wer"):
                if limits[metric] is None:
                    limits[metric] = old.get(metric)
    quality_failures = [metric for metric, limit in limits.items() if limit is not None and
                        (overall.get(metric) is None or overall[metric] > limit)]
    if not args.text_only and overall["audio_cases"] != overall["cases"]:
        quality_failures.append("incomplete_audio")
    if report.get("comparison", {}).get("audio_regressions"):
        quality_failures.append("case_audio_regression")
    report["quality_limits"] = limits
    report["quality_failures"] = quality_failures
    save_json(args.out / "report.json", report)
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2), flush=True)
    failed = (overall["errors"] or overall["target_failures"] or overall["screening_misses"]
              or overall.get("raw_clipped", 0) or quality_failures)
    return bool(failed) and not args.report_only


def render_cases(args, cases, profile, recognition):
    audio = AcousticAudit(args.assets, args.device, profile, recognition) if recognition is not None else None
    frontend = PersianFrontend(args.assets, args.device)
    router = VoiceRouter(ROOT / profile["foreign_voices"], "en-US") if profile.get("foreign_voices") else None
    records = []
    with TemporaryDirectory() as temporary:
        document = Path(temporary) / "reading.txt"
        for i, case in enumerate(cases, 1):
            try:
                record, delivered, routed, options = prepare_case(case, frontend, profile, router, document)
            except ValueError as error:
                record = dict(case, error=str(error))
            else:
                try:
                    if audio is not None:
                        record["audio"] = audio.measure(record, delivered, args.out, routed=routed, args=options,
                                                        router=router, frontend=frontend,
                                                        foreign_python=args.foreign_python)
                except (OSError, RuntimeError, ValueError) as error:
                    record["error"] = str(error)
            records.append(record)
            if i % 25 == 0:
                print(f"{i} cases", flush=True)
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check Persian pronunciation, delivery and generated speech.")
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--reuse-audio", type=Path, help="transcribe the WAVs of a saved report again")
    parser.add_argument("--asr-model", type=Path, help="local Transformers model directory or whisper.cpp model file")
    parser.add_argument("--asr-cli", type=Path, help="local whisper.cpp executable")
    parser.add_argument("--asr-beams", type=int, help="recognizer beam width (default: 3)")
    parser.add_argument("--spoken-references", type=Path,
                        help="override the bundled approved spoken references for audio evaluation")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--foreign-python", type=Path, default=ROOT / ".venv/bin/python")
    parser.add_argument("--text-only", action="store_true")
    parser.add_argument("--development-only", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--strict", action="store_true", help="require explicit or baseline-derived audio limits")
    mode.add_argument("--report-only", action="store_true", help="report case failures without a failing exit code")
    parser.add_argument("--max-phone-error-rate", type=float, default=0.0)
    parser.add_argument("--max-wer", type=float)
    parser.add_argument("--max-cer", type=float)
    parser.add_argument("--max-spacing-wer", type=float)
    args = parser.parse_args()
    if any(not math.isfinite(value) or value < 0
           for value in (args.max_phone_error_rate, args.max_wer, args.max_cer, args.max_spacing_wer) if value is not None):
        parser.error("error rate limits must be finite and nonnegative")
    if args.text_only and any(value is not None for value in (
        args.max_wer, args.max_cer, args.max_spacing_wer, args.reuse_audio, args.asr_model, args.asr_cli, args.asr_beams,
        args.spoken_references,
    )):
        parser.error("recognizer settings and audio limits require audio")
    if args.asr_cli is not None and args.asr_model is None:
        parser.error("--asr-cli requires a local --asr-model file")
    if args.asr_beams is not None and args.asr_beams < 1:
        parser.error("--asr-beams must be positive")
    args.asr_beams = args.asr_beams or 3
    if args.strict and not args.text_only and not args.baseline and (args.max_wer is None or args.max_cer is None):
        parser.error("strict audio checks require --baseline or both --max-wer and --max-cer")
    raise SystemExit(run(args))
