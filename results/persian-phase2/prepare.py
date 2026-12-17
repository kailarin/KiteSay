import argparse
import csv
from hashlib import sha256
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from scipy.signal import resample_poly
from transformers import AutoFeatureExtractor, AutoModelForCTC, AutoTokenizer, T5ForConditionalGeneration

from audio_io import read_audio
from pronunciation import (
    EXPLICIT_MARKS, normalize_terminal_marks, normalize_verbal_spaces, pronunciation_prompt, recover_marked_words,
    restore_spelling, unexpected_repetition, unmatched_marked_words,
)
from spoken_text import ANCHOR_MARKS, QUOTE_MARKS, anchor_ipa, computing_fragments, verbalize

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
PHASE1 = OUT.parent / "persian-phase1"
SR = 24000
FRAME = 600
MARKS = frozenset(' ;:,.!?—…“”"()ˈˌː')
FRONTEND_VERSION = 30


def phone_boundaries(ipa):
    """Map non-space offsets to the positions of word spaces in the sequence."""
    offset = 0
    boundaries = {}
    for index, phone in enumerate(ipa):
        if phone == " ":
            boundaries[offset] = index
        else:
            offset += 1
    return boundaries


STRIP_RETRY_MARKS = str.maketrans("", "", "".join(EXPLICIT_MARKS))
EZAFE_CONTEXT = " واژه."
EZAFE_CONTEXT_IPA = re.compile(r" ?vɒ[ʒ;]e(?:je)?\.?$")
EZAFE_RETRY_IPA = re.compile(r" ?mætn(?:e)?\.?$")
LEADING_PAUSE = re.compile(r"^[،؛,;:]+")
CLAUSE_PAUSES = re.compile(r"([،؛,;—]+)")
DASH_PAUSES = re.compile(r"(—+)")
STRUCTURED_CONNECTIVES = {"تا", "یا", "و"}
ALIASES = {"ʧ": ("tʃ", "t", "ʃ"), "ʤ": ("dʒ", "d", "ʒ"), "ɒ": ("ɑ",),
           "ɣ": ("ɣ", "ʁ"), "ɡ": ("g",), "ɾ": ("r",), "æ": ("a",)}
PROBES = [
    ("homograph-man", "مرد جوان به خانه برگشت."),
    ("homograph-died", "پرنده بیمار بود و دیروز مرد."),
    ("homograph-cream", "قبل از بیرون رفتن کرم ضد آفتاب بزن."),
    ("homograph-worm", "کرم خاکی در باغچه پیدا شد."),
    ("ezafe", "درِ خانهٔ بزرگ باز بود."),
    ("number", "جلسه ۱۲ اسفند، ساعت ۴:۳۰ آغاز می‌شود."),
    ("zhe", "ژاله دربارهٔ پژوهش تازه صحبت کرد."),
]


def load_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def save_json(path, data):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(data, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def file_revision(path):
    fingerprint = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            fingerprint.update(block)
    return fingerprint.hexdigest()


def pin_recordings(rows, *, verify=False):
    """Resolve each dataset directory once for a preparation or training run."""
    directories = {}
    pinned = []
    for row in rows:
        if not row.get("wav"):
            pinned.append(row)
            continue
        path = ROOT / row["wav"]
        if path.parent not in directories:
            directories[path.parent] = path.parent.resolve()
        path = directories[path.parent] / path.name
        if verify:
            if not path.is_file():
                raise ValueError(f"prepared audio is missing for {row['id']}: {path}")
            expected = row.get("wav_revision")
            if expected and file_revision(path) != expected:
                raise ValueError(f"prepared audio differs from the alignment for {row['id']}: {path}")
        pinned.append(dict(row, wav=str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)))
    return pinned


def asset_revision(paths):
    files = {}
    for path in paths:
        entries = path.rglob("*") if path.is_dir() else (path,)
        for entry in entries:
            if entry.is_file() and "__pycache__" not in entry.parts:
                files[str(entry.resolve())] = file_revision(entry)
    return files


class PersianFrontend:
    def __init__(self, assets, device, *, counted_phrases=False):
        self.counted_phrases = counted_phrases
        sys.path.insert(0, str(assets / "ava/package"))
        from ava_tts.frontend import repair_ge2pe_with_text, validate_phonemes
        from ava_tts.g2p import ensure_model
        from ava_tts.pronunciation import apply_lexicon, load_lexicon
        from ava_tts.text import normalize_persian, number_to_ordinal, number_to_words

        path = ensure_model(assets / "ava/cache")
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = T5ForConditionalGeneration.from_pretrained(path, local_files_only=True).eval().to(device)
        self.device = device
        self.lexicon = load_lexicon(assets / "ava/pronunciations.json")
        self.vocab = json.loads((assets / "base/config.json").read_text())["vocab"]
        self.normalize_written = normalize_persian
        self.cardinal = number_to_words
        self.ordinal = number_to_ordinal
        self.validate = validate_phonemes
        self.resolve_ezafe = repair_ge2pe_with_text
        self.apply = apply_lexicon

    def normalize(self, text, *, spoken=True):
        verbalized = verbalize(text, self.cardinal, self.ordinal, spoken=spoken)
        return self.clean_written(verbalized)

    def clean_written(self, text):
        return normalize_verbal_spaces(normalize_terminal_marks(self.normalize_written(text, spoken=False)))

    def decode(self, spoken, generation_options):
        inputs = self.tokenizer(spoken, padding=True, add_special_tokens=False,
                                return_attention_mask=True, return_tensors="pt").to(self.device)
        return self.tokenizer.batch_decode(
            self.model.generate(**inputs, num_beams=5, min_length=1, max_length=512, early_stopping=True,
                                **generation_options),
            skip_special_tokens=True,
        )

    def predict(self, normalized, preserve_pauses, generation_options):
        if not normalized:
            return []
        model_options = {key: value for key, value in generation_options.items() if key != "separate_ezafe"}
        spoken = [pronunciation_prompt(text) for text in normalized]
        raw = self.decode(spoken, model_options)
        mismatches = [unmatched_marked_words(text, phones) for text, phones in zip(normalized, raw, strict=True)]
        retry = [i for i, misses in enumerate(mismatches) if misses != []]
        recovered = {}
        if retry:
            alternate = self.decode([spoken[i].translate(STRIP_RETRY_MARKS) for i in retry], model_options)
            recovered = dict(zip(retry, alternate, strict=True))
        records = []
        for i, (text, phonemes) in enumerate(zip(normalized, raw, strict=True)):
            original = self.apply(text, phonemes, self.lexicon).phonemes
            candidate = (recover_marked_words(text, phonemes, recovered[i], mismatches[i])
                         if i in recovered else phonemes)
            restored = restore_spelling(text, candidate, preserve_pauses=preserve_pauses,
                                        counted_phrases=self.counted_phrases)
            ipa = self.apply(text, restored, self.lexicon).phonemes if restored != phonemes else original
            corrections = ["written-pronunciation"] if ipa != original else []
            ezafe_breaks = []
            if generation_options.get("separate_ezafe") and text not in self.lexicon["full_text_overrides"]:
                resolved = self.resolve_ezafe(text, restored)
                # The zero-width marker survives the word join and is stripped by the phoneme converter.
                separated = re.sub(r"(?<=e)1(?=\s)", "1\u200c", resolved)
                if separated != resolved:
                    clear = self.apply(text, separated, self.lexicon).phonemes
                    if clear != ipa and clear.replace(" ", "") == ipa.replace(" ", "") and len(clear) <= 510:
                        ezafe_breaks = sorted(phone_boundaries(clear).keys() - phone_boundaries(ipa).keys())
                        ipa = clear
                        corrections.append("separate-ezafe-words")
            terminal = text[-1:].translate(str.maketrans({"؟": "?"}))
            if terminal in {".", "?", "!"} and not ipa.endswith((".", "?", "!")):
                ipa += terminal
                corrections.append("restore-terminal-punctuation")
            records.append(dict(ge2pe=phonemes, ipa=ipa, ipa_before_corrections=original, corrections=corrections,
                                ezafe_breaks=ezafe_breaks))
        repeated = [i for i, (text, row) in enumerate(zip(normalized, records, strict=True))
                    if unexpected_repetition(text, row["ipa"])]
        if repeated and generation_options.get("no_repeat_ngram_size") != 5:
            options = {**generation_options, "no_repeat_ngram_size": 5}
            retries = self.predict([normalized[i] for i in repeated], preserve_pauses, options)
            for i, row in zip(repeated, retries, strict=True):
                previous = records[i]
                if (not row.get("repetition_error") and any(char.isalpha() for char in row["ipa"])
                        and not set(row["ipa"]) - self.vocab.keys()
                        and len(row["ipa"]) <= 2 * len(normalized[i])):
                    records[i] = {**row, "ipa_before_corrections": previous["ipa_before_corrections"],
                                  "corrections": [*row["corrections"], "recover-repetition"]}
                else:
                    previous["repetition_error"] = True
        else:
            for i in repeated:
                records[i]["repetition_error"] = True
        return records

    def recover_ezafe(self, chunk, part, preserve_pauses, generation_options):
        def without_context(row, pattern):
            ipa, removed = pattern.subn("", row["ipa"])
            if removed and 0 < len(ipa) <= 2 * len(chunk):
                return {**row, "ipa": ipa, "ge2pe": row["ge2pe"].rsplit(" ", 1)[0],
                        "ezafe_breaks": [point for point in row.get("ezafe_breaks", ()) if point in phone_boundaries(ipa)],
                        "ipa_before_corrections": pattern.sub("", row["ipa_before_corrections"])}
            return None

        restored = without_context(part, EZAFE_CONTEXT_IPA)
        if restored:
            return restored
        retry = self.predict([chunk + " متن."], preserve_pauses, generation_options)[0]
        return (without_context(retry, EZAFE_RETRY_IPA)
                or self.predict([chunk], preserve_pauses, generation_options)[0])

    @torch.inference_mode()
    def batch(self, texts, *, preserve_pauses=False, split_clauses=False, **generation_options):
        requests, unprotected = [], []
        for text in texts:
            spans = []
            verbalize(text, self.cardinal, self.ordinal, spans=spans)
            spans = [(span if structured else span.translate(QUOTE_MARKS), structured)
                     for span, structured in spans]
            normalized = self.clean_written("".join(span for span, _ in spans))
            plan, pending = [], ""
            if normalized not in self.lexicon["full_text_overrides"]:
                fragments = (fragment for span, structured in spans
                             for fragment in (computing_fragments(span) if structured == "computing"
                                              else [(span, structured)]))
                for span, structured in fragments:
                    phones = anchor_ipa(span) if structured else None
                    if phones and set(phones) <= self.vocab.keys():
                        if pending.strip():
                            between = pending.strip()
                            connective = (anchor_ipa(between) if plan and plan[-1][1]
                                          and between in STRUCTURED_CONNECTIVES else None)
                            plan.append((self.clean_written(pending), connective))
                        plan.append((self.clean_written(span), phones))
                        pending = ""
                    else:
                        pending += span
            if not plan:
                plan.append((normalized, None))
            elif pending.strip():
                plan.append((self.clean_written(pending), None))
            if split_clauses or "—" in normalized:
                separator = CLAUSE_PAUSES if split_clauses else DASH_PAUSES
                separated = []
                for chunk, phones in plan:
                    if phones is None:
                        separated.extend((part.strip(), None) for part in separator.split(chunk) if part.strip())
                    else:
                        separated.append((chunk, phones))
                plan = separated
            if any(phones is not None for _, phones in plan):
                with_pauses = []
                for chunk, phones in plan:
                    pause = LEADING_PAUSE.match(chunk) if phones is None and preserve_pauses else None
                    if pause:
                        with_pauses.append((pause[0], None))
                        chunk = chunk[pause.end():].lstrip()
                    if chunk:
                        with_pauses.append((chunk, phones))
                plan = with_pauses
            plan = [(chunk, phones, phones is None and chunk.endswith(("ٔ", "ِ"))
                     and i + 1 < len(plan) and plan[i + 1][1] is not None)
                    for i, (chunk, phones) in enumerate(plan)]
            requests.append((normalized, plan))
            unprotected.extend(chunk + (EZAFE_CONTEXT if context else "") for chunk, phones, context in plan
                               if phones is None and any(char.isalnum() for char in chunk))

        decoded = iter(self.predict(unprotected, preserve_pauses, generation_options))
        records = []
        for text, plan in requests:
            phones_out, raw_out, original_out, corrections = [], [], [], []
            ezafe_breaks = []
            anchored = 0
            repetition_error = False
            for chunk, phones, context in plan:
                if phones is not None:
                    anchored += 1
                    phones_out.append(phones)
                    original_out.append(phones)
                elif any(char.isalnum() for char in chunk):
                    part = next(decoded)
                    if context:
                        part = self.recover_ezafe(chunk, part, preserve_pauses, generation_options)
                    if part.get("ezafe_breaks"):
                        offset = sum(len(segment.replace(" ", "")) for segment in phones_out)
                        ezafe_breaks.extend(offset + point for point in part["ezafe_breaks"])
                    phones_out.append(part["ipa"])
                    raw_out.append(part["ge2pe"])
                    original_out.append(part["ipa_before_corrections"])
                    corrections.extend(part["corrections"])
                    repetition_error |= bool(part.get("repetition_error"))
                else:
                    phones_out.append(chunk.translate(ANCHOR_MARKS))
            ipa = re.sub(r" +(?=[.,;:?!…])", "", " ".join(phones_out))
            if anchored:
                corrections.append("structured-pronunciation")
            unknown = sorted(set(ipa) - self.vocab.keys())
            record = dict(normalized=text, ge2pe=" ".join(raw_out), ipa=ipa, unknown=unknown,
                          frontend_version=FRONTEND_VERSION, ipa_before_corrections=" ".join(original_out),
                          corrections=list(dict.fromkeys(corrections)), structured_spans=anchored,
                          ezafe_breaks=ezafe_breaks)
            try:
                record["ipa"] = self.validate(ipa, self.vocab)
                if repetition_error:
                    raise ValueError("phoneme sequence repeats a phrase absent from the text")
                if not any(phone.isalpha() for phone in ipa) or len(ipa) > 510:
                    raise ValueError("phoneme sequence outside context window")
            except ValueError as error:
                record["frontend_error"] = str(error)
            records.append(record)
        return records


def tokenize_phones(ipa, vocab):
    tokens, positions, substitutions = [], [], Counter()
    for index, phone in enumerate(ipa, 1):
        if phone in MARKS:
            continue
        canonical = {"ʧ": "tʃ", "ʤ": "dʒ"}.get(phone, phone)
        if canonical in vocab:
            parts = (canonical,)
        elif phone in {"ʧ", "ʤ"} and all(part in vocab for part in ALIASES[phone][1:]):
            parts = ALIASES[phone][1:]
        else:
            alternatives = [part for part in ALIASES.get(phone, ()) if part in vocab]
            if not alternatives:
                raise ValueError(f"phone outside alignment vocabulary: {phone!r}")
            parts = (alternatives[0],)
        if parts != (phone,):
            substitutions[f"{phone} → {' '.join(parts)}"] += 1
        tokens.extend(vocab[part] for part in parts)
        positions.extend([index] * len(parts))
    if not tokens:
        raise ValueError("no alignable phones")
    return tokens, positions, dict(substitutions)


def force_align(log_probs, labels, blank, *, return_hits=True):
    """Return the CTC score and, when requested, the frames for each phone."""
    labels = np.asarray(labels, dtype=np.int64)
    states = np.full(labels.size * 2 + 1, blank, dtype=np.int64)
    states[1::2] = labels
    skip = np.zeros(states.size, dtype=bool)
    skip[2:] = (states[2:] != states[:-2]) & (states[2:] != blank)
    old = np.full(states.size, -np.inf, dtype=np.float32)
    old[0] = 0
    moves = np.empty((len(log_probs), states.size), dtype=np.uint8) if return_hits else None
    selected = log_probs[:, states]
    scores = np.empty((3, states.size), dtype=np.float32)
    for index, emission in enumerate(selected):
        scores[0] = old
        scores[1, 0] = -np.inf
        scores[1, 1:] = old[:-1]
        scores[2, :2] = -np.inf
        scores[2, 2:] = np.where(skip[2:], old[:-2], -np.inf)
        if moves is not None:
            moves[index] = scores.argmax(axis=0)
        old = scores.max(axis=0) + emission
    state = states.size - 2 + int(old[-1] > old[-2])
    if not np.isfinite(old[state]):
        raise ValueError("CTC path has no finite score")
    score = float(old[state]) / len(log_probs)
    if moves is None:
        return None, score
    path = np.empty(len(log_probs), dtype=np.int32)
    for index in range(len(log_probs) - 1, -1, -1):
        path[index] = state
        state -= int(moves[index, state])
    hits = [np.flatnonzero(path == 2 * index + 1) for index in range(len(labels))]
    if not all(len(hit) for hit in hits):
        raise ValueError("CTC path skipped a phone")
    return hits, score


def duration_targets(hits, positions, phones, frames):
    count = len(phones) + 2
    if count > frames:
        raise ValueError("more input tokens than acoustic frames")
    seen = sorted(set(positions))
    centers = [0.0]
    for index in seen:
        token_frames = np.concatenate([hit for i, hit in zip(positions, hits) if i == index])
        centers.append((float(token_frames.mean()) * 320 + 200) / 400)
    centers.append(float(frames))
    token_centers = np.interp(np.arange(count), [0, *seen, count - 1], centers)
    boundaries = np.rint((token_centers[:-1] + token_centers[1:]) / 2).astype(int)
    for index in range(len(boundaries)):
        minimum = boundaries[index - 1] + 1 if index else 1
        maximum = frames - (len(boundaries) - index)
        boundaries[index] = np.clip(boundaries[index], minimum, maximum)
    durations = np.diff(np.r_[0, boundaries, frames])
    assert len(durations) == count and durations.sum() == frames and min(durations) > 0
    return durations.tolist()


class AcousticAligner:
    def __init__(self, path, device):
        self.feature = AutoFeatureExtractor.from_pretrained(path, local_files_only=True)
        self.model = AutoModelForCTC.from_pretrained(path, local_files_only=True).eval().to(device)
        self.device = device
        self.vocab = json.loads((path / "vocab.json").read_text())
        self.blank = self.model.config.pad_token_id

    @torch.inference_mode()
    def batch(self, rows, *, retain_hits=False):
        signals, lengths, available = [], [], []
        outputs = [{} for _ in rows]
        for index, row in enumerate(rows):
            try:
                samples = read_audio(ROOT / row["wav"], SR)
            except (OSError, ValueError, RuntimeError) as error:
                outputs[index]["alignment_error"] = str(error)
                continue
            available.append(index)
            signals.append(resample_poly(samples, 2, 3))
            lengths.append(round(len(samples) / FRAME))
        if not available:
            return outputs
        features = self.feature(signals, sampling_rate=16000, padding=True,
                                return_attention_mask=True, return_tensors="pt").to(self.device)
        log_probs = self.model(**features).logits.float().log_softmax(-1).cpu().numpy()
        n_frames = self.model._get_feat_extract_output_lengths(torch.tensor([len(s) for s in signals])).tolist()
        for index, scores, n, frames in zip(available, log_probs, n_frames, lengths, strict=True):
            scores = scores[:n]
            result = outputs[index]
            try:
                phones = rows[index]["ipa"]
                tokens, positions, aliases = tokenize_phones(phones, self.vocab)
                hits, score = force_align(scores, tokens, self.blank)
                _, reversed_score = force_align(scores, tokens[::-1], self.blank, return_hits=False)
                means = [float(scores[hit, token].mean()) for hit, token in zip(hits, tokens)]
                durations = duration_targets(hits, positions, phones, frames)
                if retain_hits:
                    result.update(hits=[h.tolist() for h in hits], positions=positions)
                result.update(durations=durations, ctc_frames=n, ctc_score=score, reverse_margin=score-reversed_score,
                              phone_log_probability=float(np.mean(means)), low_probability_fraction=float(np.mean(np.array(means)<-4)),
                              first_phone_s=float((hits[0][0]*320+200)/16000),
                              last_phone_s=float((hits[-1][-1]*320+200)/16000),
                              alias_counts=aliases)
            except ValueError as error:
                result["alignment_error"] = str(error)
        return outputs


def make_rows(pilot_only):
    all_rows = load_csv(PHASE1 / "phoneme-audit.csv")
    pilot = {row["id"]: row["split"] for row in load_csv(PHASE1 / "pilot.csv")}
    holdout = set(json.loads((PHASE1 / "data-audit.json").read_text())["test_articles"])
    holdout_texts = {row["text"] for row in all_rows if row["article"] in holdout}
    examples = load_csv(PHASE1 / "evaluation.csv")
    rows = []
    for row in all_rows:
        if pilot_only and row["id"] not in pilot:
            continue
        if row["article"] not in holdout and row["text"] in holdout_texts:
            continue
        rows.append(dict(id=row["id"], article=row["article"], text=row["text"],
                         split="test" if row["article"] in holdout else "train",
                         pilot=pilot.get(row["id"], ""), seconds=float(row["seconds"]),
                         espeak_ipa=row["kokoro_ipa"], wav=f"data/prepared/manatts-24k/wavs/{row['id']}.wav"))
    rows.extend(dict(id=row["id"], text=row["text"], split="novel", pilot="", wav="",
                     espeak_ipa=row["kokoro_ipa"]) for row in examples if not row["wav"])
    rows.extend(dict(id=uid, text=text, split="probe", pilot="", wav="") for uid, text in PROBES)
    return rows


def expanded_rows(metadata):
    previous = json.loads((OUT / "full.json").read_text(encoding="utf-8"))
    input_fields = {"id", "text", "split", "pilot", "seconds", "wav", "article", "espeak_ipa"}
    heldout = [{key: value for key, value in row.items() if key in input_fields}
               for row in previous if row["split"] != "train"]
    heldout_articles = {row["article"] for row in heldout if row["split"] == "test"}
    heldout_texts = {row["text"] for row in heldout}
    rows = []
    seen = set()
    metadata = metadata.resolve()
    with metadata.open(encoding="utf-8", newline="") as stream:
        for entry in csv.DictReader(stream, delimiter="|"):
            uid = entry["id"]
            match = re.fullmatch(r"mana_\d+_(\d+)-\d+", uid)
            if not match or uid in seen:
                raise ValueError(f"invalid or repeated utterance id: {uid}")
            seen.add(uid)
            article = match[1]
            if article in heldout_articles or entry["text"] in heldout_texts:
                continue
            wav = metadata.parent / "wavs" / f"{uid}.wav"
            if wav.is_relative_to(ROOT):
                wav = wav.relative_to(ROOT)
            rows.append(dict(id=uid, article=article, text=entry["text"], split="train",
                             pilot="", seconds=float(entry["seconds"]), wav=str(wav)))
    return rows + heldout


def batches(rows, batch_size):
    for index in range(0, len(rows), batch_size):
        yield rows[index:index+batch_size]


def run(args):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    start = time.perf_counter()
    metadata = getattr(args, "metadata", None)
    label = args.label if metadata else "pilot" if args.pilot else "full"
    rows = pin_recordings(expanded_rows(metadata) if metadata else make_rows(args.pilot))
    frontend_revision = asset_revision((args.assets / "ava", args.assets / "base/config.json", ROOT / "lexicons/fa"))
    alignment_revision = asset_revision((args.assets / "align",))
    versions = {"frontend_version": FRONTEND_VERSION, "frontend_assets": frontend_revision,
                "alignment_assets": alignment_revision}
    cache_version = sha256(json.dumps(versions, sort_keys=True).encode()).hexdigest()
    previous = {}
    if not args.pilot:
        for name in (f"{label}-frontend.json", f"{label}.json", f"{label}-progress.json"):
            path = OUT / name
            if path.exists():
                previous.update({row["id"]: row for row in json.loads(path.read_text())
                                 if row.get("cache_version") == cache_version and "ipa" in row})
    for row in rows:
        if row["wav"]:
            try:
                row["wav_revision"] = file_revision(ROOT / row["wav"])
            except OSError:
                row["wav_revision"] = None
        cached = previous.get(row["id"])
        if (cached and cached.get("frontend_version") == FRONTEND_VERSION
                and "frontend_error" not in cached and "alignment_error" not in cached
                and cached["text"] == row["text"] and cached["split"] == row["split"]
                and cached["wav"] == row["wav"] and cached.get("seconds") == row.get("seconds")
                and cached.get("wav_revision") == row.get("wav_revision") and cached.get("pilot") == row.get("pilot")):
            row.update(cached)
    pending = sorted((row for row in rows if "ipa" not in row), key=lambda row: len(row["text"]))
    if pending:
        frontend = PersianFrontend(args.assets, args.device)
        for index, batch in enumerate(batches(pending, args.batch_size), 1):
            for row, result in zip(batch, frontend.batch([row["text"] for row in batch]), strict=True):
                row.update(result)
                row["cache_version"] = cache_version
            if index % 10 == 0:
                print("phonemized", min(index * args.batch_size, len(pending)), "of", len(pending), flush=True)
            if metadata and index % 100 == 0:
                save_json(OUT / f"{label}-progress.json", rows)
        del frontend
        torch.cuda.empty_cache()
    save_json(OUT / f"{label}-frontend.json", rows)
    pending = sorted((row for row in rows if row["wav"] and "frontend_error" not in row
                      and "durations" not in row and "alignment_error" not in row),
                     key=lambda row: row["seconds"])
    if pending:
        aligner = AcousticAligner(args.assets / "align", args.device)
        for index, batch in enumerate(batches(pending, args.batch_size), 1):
            for row, result in zip(batch, aligner.batch(batch), strict=True):
                row.update(result)
            if index % 10 == 0:
                print("aligned", min(index * args.batch_size, len(pending)), "of", len(pending), flush=True)
            if not args.pilot and index % 20 == 0:
                save_json(OUT / f"{label}-progress.json", rows)
    save_json(OUT / f"{label}.json", rows)
    if not args.pilot:
        (OUT / f"{label}-progress.json").unlink(missing_ok=True)
    summary = dict(rows=dict(Counter(row["split"] for row in rows)),
                   frontend_errors=[row["id"] for row in rows if "frontend_error" in row],
                   alignment_errors={row["id"]:row["alignment_error"] for row in rows if "alignment_error" in row},
                   aligned_by_split=dict(Counter(row["split"] for row in rows if "durations" in row)),
                   seconds=time.perf_counter()-start)
    save_json(OUT / f"{label}-preparation.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", default=8, type=int)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--metadata", type=Path, help="prepared dataset manifest for an expanded run")
    parser.add_argument("--label", help="basename of the expanded output manifest")
    args = parser.parse_args()
    if args.metadata and (args.pilot or not args.label or args.label in {"pilot", "full"}
                          or not re.fullmatch(r"[a-zA-Z0-9_-]+", args.label)):
        parser.error("--metadata requires a distinct --label containing letters, digits, dashes or underscores")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    run(args)
