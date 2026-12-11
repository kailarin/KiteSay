"""Repeatable text, phone, waveform and recognition checks for domain inputs."""

import argparse
from collections import Counter, OrderedDict, defaultdict, deque
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import re
import statistics
import sys
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace

import numpy as np
import torch

from audio_io import playback_gain, read_audio, validate_audio, write_wav
from domain_benchmark_cases import FINANCE, cases
from learned_delivery import load_accent
from persian_runtime import apply_weights, load_start, mix_voice
from prepare import PersianFrontend, SR, file_revision, save_json
from pronunciation import normalize_terminal_marks, normalize_verbal_spaces, unexpected_repetition
from prosody import join_utterances, render_expressive, utterance_gaps
from specialty_lexicon import ARABIC_VARIANTS, VOWELS
from spoken_text import QUOTE_MARKS, anchor_ipa, verbalize
from synthesize import colloquial_pronunciation, colloquial_text, phonemize_for_delivery, utterances
from term_context_cases import term_context_cases


DEFAULT_SEGMENT_CACHE_BYTES = 64 * 1024 * 1024


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        if path.suffix == ".json":
            return json.load(stream)
        return [json.loads(line) for line in stream]


def resume_rows(path):
    rows = []
    if not path.exists():
        return rows
    with path.open("r+b") as stream:
        while line := stream.readline():
            if line.endswith(b"\n"):
                rows.append(json.loads(line))
                continue
            try:
                rows.append(json.loads(line))
            except (ValueError, UnicodeError):
                stream.truncate(stream.tell() - len(line))
            else:
                stream.write(b"\n")
    return rows


def write_row(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def json_report(path, payload):
    save_json(path, payload)


def normalized_words(text):
    result = VOWELS.sub("", text.translate(ARABIC_VARIANTS)).replace("\u200c", " ")
    return " ".join(re.findall(r"\w+", result, flags=re.UNICODE))


def normalized_phones(ipa):
    return "".join(c for c in ipa if c.isalpha())


def missing_sequence(expected, actual, normalize):
    remaining = f" {normalize(actual)} "
    missing = []
    for item in expected:
        key = normalize(item)
        if not key:
            continue
        phrase = " " + key + " " if normalize is normalized_words else key
        index = remaining.find(phrase)
        if index == -1:
            missing.append(item)
        else:
            remaining = remaining[index + len(phrase):]
            if normalize is normalized_words:
                remaining = " " + remaining
    return missing


def plans_for(corpus):
    plans, rejected = {}, {}
    for item in corpus:
        try:
            plans[item["id"]] = utterances(SimpleNamespace(dialogue=None, text=item["text"], style="auto", intensity=.8))
        except ValueError as error:
            rejected[item["id"]] = str(error)
    return plans, rejected


class EvaluationFrontend(PersianFrontend):
    """Reuse identical neural predictions when a phrase occurs in many sentences."""

    def __init__(self, assets, device):
        super().__init__(assets, device)
        self.predictions = OrderedDict()

    def predict(self, normalized, preserve_pauses, generation_options):
        settings = (preserve_pauses, tuple(sorted(generation_options.items())))
        keys = [(text, settings) for text in normalized]
        pending = list(dict.fromkeys(key for key in keys if key not in self.predictions))
        decoded = super().predict([text for text, _ in pending], preserve_pauses, generation_options)
        self.predictions.update(zip(pending, decoded, strict=True))
        results = [self.predictions[key] for key in keys]
        for key in keys:
            self.predictions.move_to_end(key)
        while len(self.predictions) > 50000:
            self.predictions.popitem(last=False)
        return results


def front_end(args, corpus, plans, rejected, numbers):
    normalize_persian, cardinal, ordinal = numbers
    work = {piece: colloquial_text(piece) for plan in plans.values() for piece, _, _ in plan}
    items = sorted(work, key=lambda piece: len(work[piece]))
    results = {}
    started = time.perf_counter()
    if args.stage == "phones":
        frontend = EvaluationFrontend(args.assets, args.device)
        for start in range(0, len(items), args.batch_size):
            texts = items[start:start + args.batch_size]
            rows = frontend.batch([work[p] for p in texts], preserve_pauses=True)
            for piece, row in zip(texts, rows, strict=True):
                marks = lambda text: re.findall(r"[,;]", text.translate(str.maketrans("،؛", ",;")))
                if (row.get("frontend_error") or len(row["ipa"]) > 2 * len(row["normalized"])
                        or marks(row["ipa"]) != marks(row["normalized"])):
                    try:
                        row = phonemize_for_delivery(frontend, piece, preserve_pauses=True, register="colloquial")
                    except ValueError as error:
                        row["error"] = str(error)
                else:
                    row["ipa"] = colloquial_pronunciation(row["normalized"], row["ipa"])
                results[piece] = row
            if start % (32 * args.batch_size) == 0:
                print(f"phones {start + len(texts)}/{len(items)} [{time.perf_counter()-started:.1f}s]", flush=True)
    else:
        for piece in items:
            spans = []
            verbalize(work[piece], cardinal, ordinal, spans=spans)
            spoken = "".join(text if structured else text.translate(QUOTE_MARKS) for text, structured in spans)
            written = normalize_verbal_spaces(normalize_terminal_marks(normalize_persian(spoken, spoken=False)))
            results[piece] = {"normalized": written}

    totals = Counter()
    failures = 0
    by_domain, by_family = defaultdict(Counter), defaultdict(Counter)
    with (args.out / f"{args.stage}.jsonl").open("w", encoding="utf-8") as stream:
        for item in corpus:
            plan = plans.get(item["id"], ())
            rows = [results[piece] for piece, _, _ in plan]
            normalized = " ".join(row["normalized"] for row in rows)
            ipa = " ".join(row.get("ipa", "") for row in rows)
            error = rejected.get(item["id"]) or next((row["error"] for row in rows if row.get("error")), None)
            missing = missing_sequence(item["expected"], normalized, normalized_words)
            anchors = [phones for expected in item["expected"] if (phones := anchor_ipa(expected))]
            missing_phones = missing_sequence(anchors, ipa, normalized_phones) if args.stage == "phones" else []
            reference = item.get("expected_ipa", ())
            missing_reference = missing_sequence(reference, ipa, normalized_phones) if args.stage == "phones" else []
            repeats = args.stage == "phones" and unexpected_repetition(normalized, ipa)
            failures += bool(error or missing or repeats or (missing_reference if reference else missing_phones))
            for count in (totals, by_domain[item["domain"]], by_family[item["family"]]):
                count["inputs"] += 1
                count["rejected"] += bool(error)
                count["text_matches"] += not (error or missing)
                if args.stage == "phones":
                    count["unexpected_repetitions"] += repeats
                    count["with_expected_phones"] += bool(anchors)
                    count["phone_matches"] += bool(anchors) and not (error or missing_phones)
                    if reference:
                        count["independent_phone_cases"] += 1
                        count["independent_phone_matches"] += not (error or missing_reference)
            write_row(stream, dict(**item, normalized=normalized, ipa=ipa, error=error, missing=missing,
                                   missing_phones=missing_phones, missing_reference_phones=missing_reference,
                                   unexpected_repetition=repeats,
                                   segments=[dict(normalized=row["normalized"],
                                   ipa=row.get("ipa", ""), text=piece, style=style, intensity=intensity)
                                   for row, (piece, style, intensity) in zip(rows, plan, strict=True)]))
    json_report(args.out / f"{args.stage}-summary.json",
                dict(overall=totals, failures=failures, by_domain=by_domain, by_family=by_family,
                     seconds=time.perf_counter()-started))
    print(dict(totals), flush=True)
    return failures


def ordered_audio(rows, limit, finance_limit, seed):
    grouped = defaultdict(list)
    for row in rows:
        if not any(row.get(key) for key in ("error", "missing", "missing_phones",
                                            "missing_reference_phones", "unexpected_repetition")):
            grouped[row["domain"]].append(row)
    interleaved = {}
    for domain, choices in grouped.items():
        choices.sort(key=lambda row: sha256(f"{seed}:{row['id']}".encode()).digest())
        by_family = defaultdict(deque)
        queue = deque()
        for row in choices:
            if row["family"] == "finance-golden":
                queue.append(row)
            else:
                by_family[row["family"]].append(row)
        while any(by_family.values()):
            for family in by_family.values():
                if family:
                    queue.append(family.popleft())
        cap = finance_limit if domain == FINANCE and finance_limit is not None else limit
        if cap:
            # Give every annotated term a waveform before filling the remaining quota.
            covered = set()
            preferred, remaining = deque(), deque()
            for row in queue:
                keys = {(term["specialty"], term["written"], term["spoken"]) for term in row.get("terms", ())}
                if row["family"] == "finance-golden" or keys - covered:
                    preferred.append(row)
                    covered.update(keys)
                else:
                    remaining.append(row)
            preferred.extend(remaining)
            queue = preferred
            while len(queue) > cap:
                queue.pop()
        interleaved[domain] = queue
    for _ in range(max(map(len, interleaved.values()), default=0)):
        for domain, queue in sorted(interleaved.items()):
            if queue:
                yield queue.popleft()


def segment_key(segment):
    return segment["ipa"], segment["style"], segment["intensity"]


class SegmentCache:
    def __init__(self, folder, budget):
        self.folder = folder
        self.budget = budget
        self.retained_bytes = 0
        self.entries = {}
        self.next_file = 0

    def get(self, key, *, last):
        entry = self.entries.pop(key, None) if last else self.entries.get(key)
        if isinstance(entry, Path):
            signal = np.load(entry, allow_pickle=False)
            if last:
                entry.unlink()
            return signal
        if last and entry is not None:
            self.retained_bytes -= entry.nbytes
        return entry

    def store(self, key, audio):
        if self.retained_bytes + audio.nbytes <= self.budget:
            self.entries[key] = audio
            self.retained_bytes += audio.nbytes
        else:
            path = self.folder / f"{self.next_file}.npy"
            self.next_file += 1
            np.save(path, audio, allow_pickle=False)
            self.entries[key] = path


def resumable_wave(row):
    if row.get("error"):
        return False
    if "wav" not in row:
        return True
    if not row.get("wav_sha256"):
        return False
    try:
        return file_revision(Path(row["wav"])) == row["wav_sha256"]
    except OSError:
        return False


def render_batch(args):
    phone_file = args.out / "phones.jsonl"
    rows = read_rows(phone_file)
    evidence_dir = args.out / "audio"
    evidence_dir.mkdir(exist_ok=True)
    report = args.out / "waveforms.jsonl"
    settings_file = args.out / "waveforms-settings.json"
    settings = dict(phones_sha256=file_revision(phone_file), device=args.device,
                    assets=str(args.assets.resolve()), checkpoint=str(args.checkpoint.resolve()),
                    checkpoint_sha256=file_revision(args.checkpoint),
                    accent_sha256=file_revision(args.accent_model), voice_mix=[1, 1],
                    voice_sha256=file_revision(args.assets / "base/af_heart.pt"),
                    speed=.73, accent_strength=.6, delivery="dialogue", schema=2,
                    seed=args.seed, audio_per_domain=args.audio_per_domain,
                    finance_audio=args.finance_audio, keep_per_domain=args.keep_per_domain)
    if report.exists() and json.loads(settings_file.read_text(encoding="utf-8")) != settings:
        raise ValueError("saved waveform results belong to different phones or model settings")
    json_report(settings_file, settings)
    previous = {row["id"]: row for row in resume_rows(report)}
    completed = {row["id"] for row in previous.values() if resumable_wave(row)}
    started = time.perf_counter()
    model, voice, identity = load_start(args.assets, args.device, "reference")
    apply_weights(model, args.checkpoint, identity)
    voice = mix_voice(voice, args.assets, 1, 1, None)
    accent = load_accent(args.accent_model, args.device)
    selected = list(ordered_audio(rows, args.audio_per_domain, args.finance_audio, args.seed))
    print(f"waveforms {len(completed)}/{len(selected)} before rendering", flush=True)
    counts = Counter(previous[key]["domain"] for key in completed if "wav" in previous[key])
    remaining = Counter(segment_key(segment) for row in selected if row["id"] not in completed
                        for segment in row["segments"])
    with TemporaryDirectory(prefix="segments-", dir=args.out) as temporary, \
            report.open("a", encoding="utf-8", buffering=1) as stream:
        cache = SegmentCache(Path(temporary), args.segment_cache_bytes)
        for index, row in enumerate(selected, 1):
            if row["id"] in completed:
                continue
            item = {"id": row["id"], "domain": row["domain"], "family": row["family"]}
            start = time.perf_counter()
            try:
                waves = []
                for segment in row["segments"]:
                    key = segment_key(segment)
                    remaining[key] -= 1
                    audio = cache.get(key, last=not remaining[key])
                    if audio is None:
                        audio, _ = render_expressive(model, voice, {**segment, "id": row["id"]},
                                                     style=segment["style"], speed=.73, intensity=segment["intensity"],
                                                     delivery="dialogue", accent=accent, accent_strength=.6)
                        if remaining[key]:
                            cache.store(key, audio)
                    waves.append((audio, segment["style"]))
                waveform = join_utterances(waves, delivery="dialogue",
                    gaps=utterance_gaps([segment["text"] for segment in row["segments"]]))
                gain = playback_gain(waveform)
                waveform = waveform * gain
                validate_audio(waveform, row["id"])
                peak = float(np.max(np.abs(waveform)))
                if peak >= 1:
                    raise ValueError("playback waveform clips")
                # Retain representative files and work in memory for the remaining cases.
                if counts[row["domain"]] < args.keep_per_domain or row["family"] == "finance-golden":
                    path = evidence_dir / f"{row['id']}.wav"
                    write_wav(path, waveform, SR)
                    item["wav"] = str(path.absolute())
                    item["wav_sha256"] = file_revision(path)
                item.update(seconds=len(waveform)/SR, peak=peak, gain=gain, compute_s=time.perf_counter()-start,
                            rms=float(np.sqrt(np.mean(waveform.astype(np.float64)**2))))
                if "wav" in item:
                    counts[row["domain"]] += 1
            except (ValueError, RuntimeError) as error:
                item["error"] = str(error)
            write_row(stream, item)
            if index % 256 == 0:
                print(f"waveforms {index}/{len(selected)} [{time.perf_counter()-started:.1f}s]", flush=True)
    results = {row["id"]: row for row in read_rows(report)}
    chosen = [results[row["id"]] for row in selected if row["id"] in results]
    successful = [row for row in chosen if not row.get("error")]
    summary = dict(requested=len(selected), waveforms=len(successful),
                   errors=sum(bool(row.get("error")) for row in chosen),
                   files=sum("wav" in row for row in successful),
                   by_domain=Counter(row["domain"] for row in successful),
                   gain_adjustments=sum(row["gain"] != 1 for row in successful),
                   median_compute_s=statistics.median(row["compute_s"] for row in successful) if successful else None,
                   seconds=time.perf_counter()-started)
    json_report(args.out / "waveforms-summary.json", summary)
    print(summary, flush=True)
    return summary["errors"] or summary["waveforms"] != summary["requested"]


def recognize(args):
    from evaluate import Recognizer, clean, edit_count

    frontend = {row["id"]: row for row in read_rows(args.out / "phones.jsonl")}
    fields = Counter()
    waveforms = {row["id"]: row for row in read_rows(args.out / "waveforms.jsonl")}
    evidence = [row for row in waveforms.values() if "wav" in row and not row.get("error")]
    for row in evidence:
        if not resumable_wave(row):
            raise ValueError(f"unverified waveform for {row['id']}; run the audio stage again")
    recognizer = Recognizer(args.assets / "asr", args.device)
    with (args.out / "recognition.jsonl").open("w", encoding="utf-8") as stream:
        for row in evidence:
            expected = frontend[row["id"]]
            transcript = recognizer(read_audio(row["wav"], SR))
            ref, hyp = clean(expected["normalized"]).split(), clean(transcript).split()
            edits = edit_count(ref, hyp)
            fields.update({"clips": 1, "reference_words": len(ref), "word_edits": edits})
            write_row(stream, dict(**row, text=expected["text"], normalized=expected["normalized"],
                                   recognized=transcript, word_edits=edits, reference_words=len(ref)))
    json_report(args.out / "recognition-summary.json", fields)
    print(dict(fields), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("corpus", "written", "phones", "audio", "asr"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--accent-model", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--per-domain", type=int, default=1000)
    parser.add_argument("--term-context-total", type=int,
                        help="generate this many sentences, each with a term from its domain")
    parser.add_argument("--audio-per-domain", type=int, default=0)
    parser.add_argument("--finance-audio", type=int)
    parser.add_argument("--keep-per-domain", type=int, default=12)
    parser.add_argument("--segment-cache-bytes", type=int, default=DEFAULT_SEGMENT_CACHE_BYTES,
                        help="RAM budget for reusable audio segments (default: 64 MiB, 0: spill all to disk)")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=32951)
    parser.add_argument("--report-only", action="store_true", help="report failures without setting a failing exit code")
    args = parser.parse_args()
    if (args.per_domain < 1 or args.batch_size < 1 or args.audio_per_domain < 0 or args.keep_per_domain < 0
            or args.term_context_total is not None and args.term_context_total < 1
            or args.finance_audio is not None and args.finance_audio < 0):
        parser.error("corpus and batch sizes must be positive and waveform limits cannot be negative")
    if args.segment_cache_bytes < 0:
        parser.error("segment cache budget cannot be negative")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "audio":
        if not args.checkpoint or not args.accent_model:
            parser.error("audio requires --checkpoint and --accent-model")
        with (args.out / ".waveforms.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            failed = render_batch(args)
        return int(bool(failed) and not args.report_only)
    if args.stage == "asr":
        recognize(args)
        return
    sys.path.insert(0, str(args.assets / "ava/package"))
    from ava_tts.text import normalize_persian, number_to_ordinal, number_to_words

    corpus_file = args.corpus or args.out / "corpus.jsonl"
    if args.stage == "corpus":
        rows = (term_context_cases(number_to_words, total=args.term_context_total, seed=args.seed)
                if args.term_context_total is not None else
                cases(number_to_words, number_to_ordinal, per_domain=args.per_domain, seed=args.seed))
        with corpus_file.open("w", encoding="utf-8") as stream:
            for row in rows:
                write_row(stream, row)
        return
    corpus = read_rows(corpus_file)
    if not corpus:
        parser.error("the evaluation corpus is empty")
    ids = [row["id"] for row in corpus]
    if len(set(ids)) != len(ids) or any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", key) for key in ids):
        parser.error("corpus IDs must be unique filenames")
    plans, rejected = plans_for(corpus)
    failures = front_end(args, corpus, plans, rejected, (normalize_persian, number_to_words, number_to_ordinal))
    return int(bool(failures) and not args.report_only)


if __name__ == "__main__":
    raise SystemExit(main())
