"""Contrast two proposed readings on the same acoustic frames."""

import re
from difflib import SequenceMatcher

import numpy as np
import torch
from scipy.signal import resample_poly

from asr_scoring import clean
from link_evidence import link_features, refine
from phone_recognizer import combine
from phone_probe import SHORT, SYMBOLS, features as probe_features
from prepare import MARKS, force_align, tokenize_phones


# Natural-log score gaps, not probabilities. Both alignment methods must agree.
MIN_GAP = 4.0
MIN_REVERSE = .10
MAX_WEAK_FRACTION = .55
MIN_PHONE_SUPPORT = .90


@torch.inference_mode()
def posteriors(aligner, pcm, probe=None):
    signal = resample_poly(pcm, 2, 3)
    features = aligner.feature([signal], sampling_rate=16000, padding=True,
                               return_attention_mask=True, return_tensors="pt").to(aligner.device)
    output = aligner.model(**features, output_hidden_states=probe is not None)
    frames = output.logits[0].float().log_softmax(-1).cpu().numpy()
    if probe is None:
        return frames
    return frames, probe(probe_features(output)[0]).softmax(-1).cpu().numpy()


def phone_string(ipa):
    return "".join(c for c in ipa if c not in MARKS)


def path_scores(frames, tokens, blank):
    """Best path and log sum over all CTC paths, with no length normalization."""
    hits, best = force_align(frames, tokens, blank)
    total = -torch.nn.functional.ctc_loss(
        torch.from_numpy(frames)[:, None, :], torch.tensor(tokens),
        [len(frames)], [len(tokens)], blank=blank, reduction="sum").item()
    if not np.isfinite(total):
        raise ValueError("no finite forward alignment")
    return hits, best * len(frames), total


def decision(best_gap, total_gap):
    if min(best_gap, total_gap) >= MIN_GAP:
        return "reference"
    if max(best_gap, total_gap) <= -MIN_GAP:
        return "alternative"
    return "uncertain"


def vowel_support(left, right, left_hits, right_hits, probabilities):
    """Compare one changed phone using the alignments of both candidate paths."""
    start = 0
    while start < min(len(left), len(right)) and left[start] == right[start]:
        start += 1
    end = 0
    while (end < min(len(left), len(right)) - start and left[-1-end] == right[-1-end]):
        end += 1
    a, b = left[start:len(left)-end], right[start:len(right)-end]
    if (max(len(a), len(b)) != 1 or not set(a+b).intersection(SHORT)
            or not set(a+b).issubset(SYMBOLS)
            or len(left_hits) != len(left) or len(right_hits) != len(right)):
        return None
    def score(phone, hits):
        if not phone or phone not in SYMBOLS:
            return 0., 0.
        center = round(float(np.mean(hits[start])))
        values = probabilities[:, SYMBOLS.index(phone)]
        neighbours = [float(values[k]) for k in (center-1, center+1) if 0 <= k < len(values)]
        return float(values[center]), max(neighbours, default=0.)

    (x, nx), (y, ny) = score(a, left_hits), score(b, right_hits)
    return dict(position=start, expected=a, rival=b, expected_support=round(x, 5),
                rival_support=round(y, 5), expected_adjacent=round(nx, 5), rival_adjacent=round(ny, 5))


def interval(hits, begin, end):
    # Include both neighbours for an insertion between two reference phones.
    if begin == end:
        begin, end = max(0, begin-1), min(len(hits), end+1)
    return [int(hits[begin][0])*20, int(hits[end-1][-1])*20+25]


class PhoneEvidence:
    def __init__(self, frames, vocab, blank, references, probe=None, calibration=None, sequence=None):
        self.sequence = sequence
        self.calibration = calibration
        self.probe = probe
        self.frames, self.vocab, self.blank = frames, vocab, blank
        self.references = set()
        readings = []
        for ipa in references:
            tokens, positions, aliases = tokenize_phones(ipa, vocab)
            self.references.add(tuple(tokens))
            hits, best, total = path_scores(frames, tokens, blank)
            readings.append((total, best, ipa, tokens, positions, aliases, hits))
        self.total, self.best, self.ipa, self.tokens, positions, aliases, self.hits = max(
            readings, key=lambda row: row[0])
        peaks = [float(frames[h, token].max()) for h, token in zip(self.hits, self.tokens)]
        reverse = force_align(frames, self.tokens[::-1], blank, return_hits=False)[1]
        margin = self.best / len(frames) - reverse
        weak = sum(p < -4 for p in peaks) / len(peaks)
        self.usable = weak <= MAX_WEAK_FRACTION and margin >= MIN_REVERSE
        self.summary = dict(ipa=self.ipa, aliases=aliases, frames=len(frames),
                            reverse_margin=round(margin, 4), weak_fraction=round(weak, 4),
                            usable=self.usable, phones=[
                                dict(symbol=self.ipa[pos-1], position=pos, frame=int(hit[0]),
                                     peak_logp=round(peak, 3))
                                for pos, hit, peak in zip(positions, self.hits, peaks)])

        if sequence is not None and probe is not None and len(sequence.nonblank) == len(probe):
            for item, hit in zip(self.summary["phones"], self.hits):
                center = round(float(np.mean(hit)))
                item["center"] = sequence.center(center, probe[center], SYMBOLS)

    def compare(self, other, *, controlled=False):
        result = dict(alternative=other, verdict="uncertain")
        try:
            tokens, _, aliases = tokenize_phones(other, self.vocab)
            if tuple(tokens) in self.references:
                return dict(result, verdict="equivalent", aliases=aliases)
            other_hits, best, total = path_scores(self.frames, tokens, self.blank)
        except ValueError as exc:
            return dict(result, reason=str(exc))
        changes = [step for step in SequenceMatcher(None, self.tokens, tokens, autojunk=False).get_opcodes()
                   if step[0] != "equal"]
        width = sum(max(j-i, b-a) for _, i, j, a, b in changes)
        result.update(best_gap=round(self.best-best, 3), forward_gap=round(self.total-total, 3),
                      aliases=aliases, changed_tokens=width,
                      intervals_ms=[interval(self.hits, i, j) for _, i, j, _, _ in changes])
        if not self.usable:
            result["reason"] = "weak_alignment"
        elif not controlled and (width > 8 or len(changes) > 3 or
                                 width > .45 * max(len(tokens), len(self.tokens))):
            result["reason"] = "diffuse_difference"
        elif not controlled and abs(len(tokens)-len(self.tokens)) > 3:
            result["reason"] = "length_imbalance"
        else:
            result["verdict"] = decision(self.best-best, self.total-total)
        if self.probe is not None and self.usable:
            support = vowel_support(phone_string(self.ipa), phone_string(other),
                                    self.hits, other_hits, self.probe)
            if support:
                result["vowel"] = support
                x, y = support["expected_support"], support["rival_support"]
                if ((result["verdict"] == "reference" and y >= MIN_PHONE_SUPPORT)
                        or (result["verdict"] == "alternative" and x >= MIN_PHONE_SUPPORT)):
                    result.update(verdict="uncertain", reason="conflicting_phone_evidence")
                if result["verdict"] == "uncertain" and "reason" not in result:
                    if x >= MIN_PHONE_SUPPORT and y <= .10 and min(self.best-best, self.total-total) >= 1:
                        result.update(verdict="reference", method="short_vowel")
                    if y >= MIN_PHONE_SUPPORT and x <= .10 and max(self.best-best, self.total-total) <= -1:
                        result.update(verdict="alternative", method="short_vowel")
            previous = result["verdict"]
            if support and previous == "uncertain" and "reason" not in result:
                # Require very strong or sustained evidence and agreement of both paths.
                if ((x >= .99 or min(x, support["expected_adjacent"]) >= MIN_PHONE_SUPPORT) and y <= .1
                        and min(result["best_gap"], result["forward_gap"]) > 0):
                    result.update(verdict="reference", method="supported_vowel")
                elif ((y >= .99 or min(y, support["rival_adjacent"]) >= MIN_PHONE_SUPPORT) and x <= .1
                      and max(result["best_gap"], result["forward_gap"]) < 0):
                    result.update(verdict="alternative", method="supported_vowel")
            link = link_features(phone_string(self.ipa), phone_string(other), self.hits, other_hits,
                                 self.probe, result)
            if link:
                result["link"] = link
                refine(result, link, self.calibration)
            if previous != result["verdict"]:
                result["prior_verdict"] = previous
        if self.sequence is not None and self.usable:
            try:
                contrast = self.sequence.compare(self.ipa, other)
            except ValueError:
                result["sequence_error"] = "unsupported_phone"
            else:
                combine(result, contrast)
        return result

    def contrast(self, expected, alternative):
        """Change a single unambiguous phone span, holding its context fixed."""
        ipa = phone_string(self.ipa)
        left, right = phone_string(expected), phone_string(alternative)
        if not left or not right or left == right or ipa.count(left) != 1:
            return dict(verdict="uncertain", reason="ambiguous_or_missing_span")
        return self.compare(ipa.replace(left, right, 1), controlled=True)

    def local_changes(self, alternative):
        """Keep the rest of the reference fixed when testing distant edits."""
        left, right = phone_string(self.ipa), phone_string(alternative)
        groups = []
        for op, i, j, a, b in SequenceMatcher(None, left, right, autojunk=False).get_opcodes():
            if op == "equal":
                continue
            if groups and i - groups[-1][1] < 3:
                i, _, a, _ = groups.pop()
            groups.append((i, j, a, b))
        if len(groups) < 2:
            return []
        details = []
        for i, j, a, b in groups:
            if max(j-i, b-a) > 8:
                details.append(dict(start=i, expected=left[i:j], alternative=right[a:b],
                                    verdict="uncertain", reason="long_span"))
                continue
            test = self.compare(left[:i] + right[a:b] + left[j:])
            test.update(start=i, expected=left[i:j], alternative=right[a:b])
            details.append(test)
        return details


def resolve_local(reading):
    """A large total gap cannot cancel a weak or contradictory local edit."""
    spans = reading.get("local", [])
    if (reading.get("reason") in {"diffuse_difference", "length_imbalance"}
            and reading.get("independent", {}).get("gap", 0) > -6
            and len(spans) >= 2 and all(s["verdict"] == "reference" for s in spans)
            and decision(reading["best_gap"], reading["forward_gap"]) == "reference"):
        reading["verdict"] = "reference"
        reading["method"] = "all_local"


def choices(reference, contrasts):
    for pair in contrasts:
        marked = clean(pair[0]["text"]) == clean(pair[1]["text"])
        value = reference if marked else clean(reference)
        for source, other in (pair, pair[::-1]):
            cue = source["text"] if marked else clean(source["text"])
            if cue and re.search(r"(?<!\w)" + re.escape(cue) + r"(?!\w)", value):
                yield source, other


def attribution(readings, probes, usable):
    """Retain uncertainty and conflicting evidence even with unanimous transcripts."""
    if not usable:
        return "review"
    tests = [p["verdict"] for p in probes]
    if "alternative" in tests:
        return "speech_risk"
    if "uncertain" in tests:
        return "review"
    conflicts = [r for r in readings if r["status"] == "different"]
    if not conflicts:
        return "spacing" if any(r["status"] == "spacing" for r in readings) else "text_match"
    if all(r["verdict"] in ("reference", "equivalent") for r in conflicts) and any(
            r["verdict"] == "reference" for r in conflicts):
        if any(t["verdict"] == "alternative" or t.get("reason") in {"conflicting_phone_evidence", "ambiguous_link", "sequence_conflict"}
               for r in conflicts for t in r.get("local", ())):
            return "review"
        return "recognizer_risk"
    if (len(conflicts) >= 2 and all(r["verdict"] == "alternative" for r in conflicts)
            and len({phone_string(r["alternative"]) for r in conflicts}) == 1):
        return "speech_risk"
    if all(r["verdict"] == "equivalent" for r in conflicts):
        return "same_phones"
    return "review"
