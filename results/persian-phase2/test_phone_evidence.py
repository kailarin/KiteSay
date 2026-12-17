import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from assess_phone_evidence import evaluate, validate_rows, validate_transcripts
from phone_evidence import PhoneEvidence, attribution, choices, decision, resolve_local, vowel_support
from phone_probe import SYMBOLS, recordings
from train import digest


VOCAB = {"a": 1, "b": 2, "c": 3}
PAIR = [{"text": "یک", "ipa": "ab"}, {"text": "دو", "ipa": "ac"}]


def frames(*labels):
    x = np.full((len(labels), 4), -12., dtype=np.float32)
    x[np.arange(len(labels)), labels] = 0.
    return x


class PhoneEvidenceTests(unittest.TestCase):
    def test_same_wave_reverses_the_contrast_when_the_reference_is_swapped(self):
        audio = frames(0, 1, 0, 2, 0)
        for left, right, expected in (("ab", "ac", "reference"), ("ac", "ab", "alternative")):
            test = PhoneEvidence(audio, VOCAB, 0, [left]).contrast(left, right)
            self.assertEqual(test["verdict"], expected)
            self.assertEqual(test["intervals_ms"], [[60, 85]])

    def test_no_decision_on_disagreement_small_gap_or_unusable_signal(self):
        self.assertEqual(decision(9, -9), "uncertain")
        self.assertEqual(decision(-.5, -.2), "uncertain")
        self.assertEqual(attribution([], [{"verdict": "alternative"}], False), "review")
        self.assertFalse(PhoneEvidence(frames(0, 0, 0), VOCAB, 0, ["ab"]).usable)

    def test_keep_alternate_readings_and_ambiguous_spans(self):
        row = PhoneEvidence(frames(1, 0, 2, 0, 1, 0, 2), VOCAB, 0, ["abab", "acac"])
        self.assertEqual(row.compare("a c a c")["verdict"], "equivalent")
        self.assertEqual(row.contrast("ab", "ac")["verdict"], "uncertain")
        self.assertEqual(row.compare("az")["verdict"], "uncertain")

    def test_diacritics_are_required_for_an_ambiguous_written_form(self):
        pair = [{"text": "مَرد"}, {"text": "مُرد"}]
        self.assertFalse(list(choices("مرد", [pair])))
        self.assertEqual(list(choices("او مُرد.", [pair])), [(pair[1], pair[0])])
        self.assertFalse(list(choices("یکم", [PAIR])))

    def test_agreeing_transcripts_cannot_override_a_contradictory_wave(self):
        row = dict(key="demo", group="test", reference="یک", reference_ipa="ab", sha256="wave")
        result = evaluate(row, ["یک", "یک"], {}, None, SimpleNamespace(vocab=VOCAB, blank=0),
                          frames(0, 1, 0, 3, 0), [PAIR])
        self.assertEqual(result["attribution"], "speech_risk")
        self.assertEqual(result["readings"][0]["scores"]["word_edits"], 0)

    def test_disagreeing_recognizers_and_spacing_have_separate_results(self):
        row = dict(key="demo", group="test", reference="یک", sha256="wave")
        for text, expected in [("دو", "recognizer_risk"), ("ی ک", "spacing")]:
            result = evaluate(row, ["یک", text], {"یک": "abc", "دو": "aba"}, None,
                              SimpleNamespace(vocab=VOCAB, blank=0), frames(0, 1, 0, 2, 0, 3, 0), [])
            self.assertEqual(result["attribution"], expected)
            self.assertGreater(result["readings"][1]["scores"]["word_edits"], 0)

    def test_score_local_contrast_separately_from_unrelated_errors(self):
        row = dict(key="demo", group="test", reference="یک", reference_ipa="ab", sha256="wave")
        result = evaluate(row, ["یک", "دو"], {"دو": "ac"}, None,
                          SimpleNamespace(vocab=VOCAB, blank=0), frames(0, 1, 0, 2, 0), [PAIR])
        self.assertEqual(result["probes"][0]["attribution"], "recognizer_risk")
        self.assertEqual(result["probes"][0]["rival_recognizers"], [2])
        self.assertEqual(result["attribution"], "review")

    def test_distant_errors_are_scored_with_the_other_span_unchanged(self):
        audio = frames(1, 0, 2, 0, 3, 0, 1, 0, 2, 0, 3)
        row = PhoneEvidence(audio, VOCAB, 0, ["abcabc"])
        changes = row.local_changes("accaba")
        self.assertEqual([(t["expected"], t["alternative"]) for t in changes], [("b", "c"), ("c", "a")])

    def test_mismatched_saved_audio_and_duplicate_ids_are_rejected(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.wav"
            path.write_bytes(b"first")
            row = dict(key="a", group="test", reference="test", wav=str(path), sha256=digest(path))
            validate_rows([row])
            with self.assertRaises(ValueError):
                validate_rows([row, row])
            path.write_bytes(b"second")
            with self.assertRaises(ValueError):
                validate_rows([row])

    def test_two_distinct_recognizers_and_bound_inputs_required(self):
        def report(model, wave="w"):
            return dict(input_sha256="i", signature=dict(model_sha256=model),
                        records={"k": dict(sha256=wave, recognized="ok")})
        rows = [dict(key="k", sha256="w")]
        validate_transcripts(rows, [report("a"), report("b")], "i")
        for second in [report("a"), report("b", "changed"), dict(report("b"), records={})]:
            with self.assertRaises(ValueError):
                validate_transcripts(rows, [report("a"), second], "i")

    def test_short_vowel_needs_support_from_acoustic_paths_and_classifier(self):
        vocab = {"b": 1, "e": 2, "d": 3, "æ": 4}
        x = np.pad(frames(0, 1, 0, 2, 0, 3, 0), ((0, 0), (0, 1)), constant_values=-12.)
        x[3, 4] = -2
        prob = np.zeros((7, len(SYMBOLS)))
        prob[3, SYMBOLS.index("e")] = .97
        self.assertEqual(PhoneEvidence(x, vocab, 0, ["bed"]).compare("bæd")["verdict"], "uncertain")
        for left, right, verdict in (("bed", "bæd", "reference"), ("bæd", "bed", "alternative")):
            result = PhoneEvidence(x, vocab, 0, [left], prob).compare(right)
            self.assertEqual(result["verdict"], verdict)
            self.assertEqual(result["method"], "short_vowel")
        x[3, 4] = -10
        prob[3] = 0
        prob[3, SYMBOLS.index("æ")] = .95
        result = PhoneEvidence(x, vocab, 0, ["bed"], prob).compare("bæd")
        self.assertEqual(result["verdict"], "uncertain")
        self.assertEqual(result["reason"], "conflicting_phone_evidence")

    def test_insertion_uses_its_own_path_and_multi_phone_changes_are_excluded(self):
        prob = np.zeros((4, len(SYMBOLS)))
        prob[1, SYMBOLS.index("o")] = .96
        left, right = [[0], [3]], [[0], [1], [3]]
        self.assertEqual(vowel_support("bd", "bod", left, right, prob)["rival_support"], .96)
        self.assertIsNone(vowel_support("bd", "boed", left, [[0], [1], [2], [3]], prob))
        self.assertIsNone(vowel_support("bd", "bod", left, left, prob))

    def test_local_resolution_needs_every_span_and_both_global_scores(self):
        for votes, gap, expected in [
                (["reference"] * 2, 6, "reference"), (["reference"], 6, "uncertain"),
                (["reference", "alternative"], 9, "uncertain"),
                (["reference", "uncertain"], 9, "uncertain"), (["reference"] * 2, -5, "uncertain")]:
            row = dict(reason="diffuse_difference", verdict="uncertain", best_gap=20,
                       forward_gap=gap, local=[dict(verdict=v) for v in votes])
            resolve_local(row)
            self.assertEqual(row["verdict"], expected)

    def test_article_leakage_rejected_even_for_distinct_recordings(self):
        import json
        with TemporaryDirectory() as folder:
            base = Path(folder)
            (base / "pairs").mkdir()
            rows = [dict(id=s, sha256=s, text=s, ipa=s, article="a", split=s) for s in ("train", "valid")]
            path = base / "evidence.json"
            path.write_text(json.dumps(dict(rows=rows)))
            (base / "pairs/split.json").write_text(json.dumps(dict(
                waveform="recording", evidence=digest(path), rows=rows)))
            with self.assertRaisesRegex(ValueError, "overlapping article"):
                recordings(base)
