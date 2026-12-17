from collections import OrderedDict
from copy import deepcopy
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import torch
from transformers.feature_extraction_utils import BatchFeature

import assess_spoken_regression as audit
from evaluate import Recognizer


class EvaluationExitTests(TestCase):
    def run_incomplete(self, report_only):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            profile = root / "profile.json"
            profile.write_text("{}", encoding="utf-8")
            references = root / "references.json"
            audit.save_json(references, {"status": "approved", "references": [
                {"id": "example", "text": "آب", "spoken_reference": "آب"}]})
            args = SimpleNamespace(profile=profile, out=root / "result", text_only=False,
                                   development_only=False, reuse_audio=None, baseline=None,
                                   max_phone_error_rate=0, max_wer=None, max_cer=None,
                                   max_spacing_wer=None, strict=False, report_only=report_only, spoken_references=references)
            record = dict(key="example", text="آب", split="development", source="fixture", error="audio unavailable")
            with patch.object(audit, "RecognitionAudit", return_value=SimpleNamespace(signature={})), \
                    patch.object(audit, "fixtures", return_value=[record]), \
                    patch.object(audit, "render_cases", return_value=[record]), redirect_stdout(StringIO()):
                status = audit.run(args)
            report = audit.load_json(args.out / "report.json")
            self.assertIn("incomplete_audio", report["quality_failures"])
        return status

    def test_incomplete_run_fails_by_default(self):
        self.assertTrue(self.run_incomplete(report_only=False))

    def test_report_only_preserves_report_and_success_exit(self):
        self.assertFalse(self.run_incomplete(report_only=True))

    def test_strict_audio_rejects_regression_hidden_by_better_total(self):
        cases = [dict(key=str(i), text="آب", split="test", source="fixture") for i in (1, 2)]
        empty_score = dict.fromkeys(audit.SCORE_FIELDS, 0)
        empty_score.update(chars=4, words=4, normalized_chars=4, normalized_words=4)
        original = [dict(case, audio=dict(empty_score, word_edits=edits)) for case, edits in zip(cases, (0, 2))]
        updated = [dict(case, audio=dict(empty_score, word_edits=edits)) for case, edits in zip(cases, (1, 0))]
        with TemporaryDirectory() as folder:
            root = Path(folder)
            profile = root / "profile.json"
            profile.write_text("{}", encoding="utf-8")
            baseline = root / "baseline.json"
            references = {case["key"]: "آب" for case in cases}
            audit.save_json(baseline, dict(cases_sha256=audit.fixture_digest(cases), asr={},
                                          scoring_version=audit.SCORING_VERSION, records=original,
                                          references_sha256=audit.fixture_digest(references),
                                          summary=audit.summarize(original)))
            args = SimpleNamespace(profile=profile, out=root / "result", text_only=False,
                                   development_only=False, reuse_audio=None, baseline=baseline,
                                   max_phone_error_rate=None, max_wer=None, max_cer=None, max_spacing_wer=None,
                                   strict=True, report_only=False, spoken_references=None)
            with (patch.object(audit, "RecognitionAudit", return_value=SimpleNamespace(signature={})),
                  patch.object(audit, "approved_references", return_value=references),
                  patch.object(audit, "fixtures", return_value=cases),
                  patch.object(audit, "render_cases", return_value=updated), redirect_stdout(StringIO())):
                self.assertTrue(audit.run(args))
            report = audit.load_json(args.out / "report.json")
            self.assertEqual(report["quality_failures"], ["case_audio_regression"])
            self.assertEqual(report["comparison"]["audio_regressions"], [
                {"key": "1", "split": "test", "increased": {"word_edits": {"before": 0, "after": 1}}}
            ])


class AcousticProfileTests(TestCase):
    def test_audio_measurement_uses_the_profile_filter(self):
        audit_engine = audit.AcousticAudit.__new__(audit.AcousticAudit)
        audit_engine.model = audit_engine.voice = None
        audit_engine.options = {"delivery": "classic", "accent": None, "timing": None}
        audit_engine.recognition = SimpleNamespace(score_pcm=Mock(return_value={}))
        audit_engine.reduce_periodicity = True
        audio = np.array([.1, -.1], dtype=np.float32)
        delivered = [(("سلام.", "neutral", .5), {"ipa": "sælɒm."})]
        with (TemporaryDirectory() as folder,
              patch.object(audit, "render_expressive", return_value=(audio, {"clipped_samples": 0})),
              patch.object(audit, "decorrelate_frames", return_value=audio[::-1]) as filter_audio):
            audit_engine.measure({"key": "sample"}, delivered, Path(folder), routed=[], args=None,
                                 router=None, frontend=SimpleNamespace(cardinal=None), foreign_python=None)
        filter_audio.assert_called_once_with(audio)
        self.assertLess(audit_engine.recognition.score_pcm.call_args.args[1][0], 0)


class RecognitionPrecisionTests(TestCase):
    def test_cpu_recognition_converts_a_half_precision_checkpoint(self):
        model = Mock(dtype=torch.float16)
        model.eval.return_value = model.to.return_value = model
        model.float.side_effect = lambda: setattr(model, "dtype", torch.float32)
        processor = Mock()
        processor.feature_extractor.return_value = BatchFeature({
            "input_features": torch.ones(1, 2, dtype=torch.float16),
            "attention_mask": torch.ones(1, 2, dtype=torch.long),
        })
        processor.batch_decode.return_value = ["سلام"]
        with (patch("evaluate.WhisperForConditionalGeneration.from_pretrained", return_value=model),
              patch("evaluate.WhisperProcessor.from_pretrained", return_value=processor)):
            recognizer = Recognizer(Path("local"), "cpu")
        self.assertEqual(recognizer(np.zeros(24, dtype=np.float32)), "سلام")
        model.float.assert_called_once()
        forwarded = model.generate.call_args.kwargs
        self.assertEqual(forwarded["input_features"].dtype, torch.float32)
        self.assertEqual(forwarded["attention_mask"].dtype, torch.long)


class SpokenReferenceTests(TestCase):
    def test_audio_evaluation_loads_the_approved_reference_set_by_default(self):
        path = audit.ROOT / "bench" / "spoken-references.json"
        cases = list(audit.fixtures(False))
        references = audit.approved_references(path, cases)
        self.assertEqual(len(references), 197)
        self.assertEqual({entry["id"] for entry in audit.load_json(path)["references"]}, references.keys())
        with TemporaryDirectory() as folder:
            root = Path(folder)
            profile = root / "profile.json"
            profile.write_text("{}", encoding="utf-8")
            args = SimpleNamespace(profile=profile, out=root / "result", text_only=False,
                                   development_only=False, reuse_audio=None, baseline=None, spoken_references=None,
                                   max_phone_error_rate=0, max_wer=None, max_cer=None, max_spacing_wer=None,
                                   strict=False, report_only=True)
            with patch.object(audit, "RecognitionAudit", return_value=SimpleNamespace(signature={})), \
                    patch.object(audit, "render_cases", side_effect=lambda args, cases, *rest: cases), \
                    redirect_stdout(StringIO()):
                audit.run(args)
            report = audit.load_json(args.out / "report.json")
            self.assertEqual(report["references_sha256"], audit.fixture_digest(references))
            self.assertEqual({row["key"]: row["spoken_reference"] for row in report["records"]}, references)

    def test_score_sees_omission_from_generated_reading(self):
        engine = audit.RecognitionAudit.__new__(audit.RecognitionAudit)
        engine.signature = {}
        engine.transcripts = OrderedDict()
        engine.decode = lambda *args: "آب"
        result = engine.score_pcm({"normalized": "آب", "spoken_reference": "آب را بیاور"},
                                  audit.np.zeros(audit.SR), None)
        self.assertEqual(result["spacing_word_edits"], 2)
        self.assertEqual(result["reference_source"], "approved")

    def test_rejects_unreviewed_candidates_and_changed_source_text(self):
        cases = [{"key": "one", "text": "آب را بیاور."}]
        with TemporaryDirectory() as folder:
            path = Path(folder) / "references.json"
            audit.save_json(path, {"status": "unreviewed", "candidates": [
                {"id": "one", "text": "آب را بیاور.", "spoken_reference_candidate": "آب را بیاور."}]})
            with self.assertRaisesRegex(ValueError, "approved"):
                audit.approved_references(path, cases)
            audit.save_json(path, {"status": "approved", "references": [
                {"id": "one", "text": "متن دیگر", "spoken_reference": "آب را بیاور."}]})
            with self.assertRaisesRegex(ValueError, "source text"):
                audit.approved_references(path, cases)
            audit.save_json(path, {"status": "approved", "references": [
                {"id": "one", "text": "آب را بیاور.", "spoken_reference": "آب را بیاور."}]})
            self.assertEqual(audit.approved_references(path, cases), {"one": "آب را بیاور."})


class RecognitionIdentityTests(TestCase):
    def test_transformer_configuration_changes_identity_with_the_same_weights(self):
        with TemporaryDirectory() as folder:
            model = Path(folder)
            (model / "model.safetensors").write_bytes(b"same model")
            config = model / "generation_config.json"
            config.write_text('{"suppress_tokens": []}', encoding="utf-8")
            args = SimpleNamespace(asr_cli=None, asr_model=model, device="cpu", asr_beams=3)
            with patch.object(audit, "Recognizer"):
                before = audit.RecognitionAudit(args).signature
                config.write_text('{"suppress_tokens": [42]}', encoding="utf-8")
                after = audit.RecognitionAudit(args).signature
        self.assertEqual(before["model_sha256"], after["model_sha256"])
        self.assertNotEqual(before, after)

    def test_whisper_linked_decoder_changes_identity_with_the_same_cli(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            cli, model, library = root / "whisper-cli", root / "model.bin", root / "libwhisper.so.1"
            cli.write_bytes(b"same executable")
            model.write_bytes(b"same model")
            library.write_bytes(b"first decoder")
            args = SimpleNamespace(asr_cli=cli, asr_model=model, device="cpu", asr_beams=3)
            link_info = SimpleNamespace(returncode=0, stdout=f"libwhisper.so.1 => {library} (0x123)\n")
            with patch("shutil.which", return_value="/usr/bin/ldd"), patch("subprocess.run", return_value=link_info):
                before = audit.RecognitionAudit(args).signature
                library.write_bytes(b"second decoder")
                after = audit.RecognitionAudit(args).signature
        self.assertEqual(before["executable_sha256"], after["executable_sha256"])
        self.assertNotEqual(before, after)


class TranscriptReuseTests(TestCase):
    def new_engine(self, use_cli):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            model = root / "model.bin"
            model.write_bytes(b"weights")
            (root / "generation_config.json").write_text("{}")
            cli = root / "whisper-cli"
            cli.write_bytes(b"executable")
            args = SimpleNamespace(asr_cli=cli if use_cli else None, asr_model=model if use_cli else root,
                                   device="cpu", asr_beams=3)
            with patch.object(audit, "Recognizer"), patch.object(audit, "asr_linked_libraries",
                                                                return_value={"libwhisper": "hash"}):
                engine = audit.RecognitionAudit(args)
        engine.decode = Mock(return_value="آب")
        return engine

    @staticmethod
    def identity_leaves(value, parent=()):
        if isinstance(value, dict):
            for key, child in value.items():
                yield from TranscriptReuseTests.identity_leaves(child, (*parent, key))
        elif isinstance(value, list):
            for index, child in enumerate(value):
                yield from TranscriptReuseTests.identity_leaves(child, (*parent, index))
        else:
            yield parent

    def test_reuses_transcript_and_scores_the_new_reference(self):
        engine = self.new_engine(use_cli=True)
        pcm = audit.np.zeros(20, dtype=audit.np.float32)
        first = engine.score_pcm({"normalized": "آب"}, pcm, None)
        second = engine.score_pcm({"normalized": "آب را بیاور"}, pcm.copy(), None)
        self.assertEqual(engine.decode.call_count, 1)
        self.assertEqual(first["recognized"], second["recognized"])
        self.assertEqual((first["word_edits"], second["word_edits"]), (0, 2))

    def test_each_recognizer_identity_field_invalidates_the_transcript(self):
        pcm = audit.np.zeros(20, dtype=audit.np.float32)
        row = {"normalized": "آب"}
        for use_cli in (True, False):
            engine = self.new_engine(use_cli=use_cli)
            signature = deepcopy(engine.signature)
            engine.score_pcm(row, pcm, None)
            for path in self.identity_leaves(signature):
                with self.subTest(use_cli=use_cli, path=path):
                    engine.signature = deepcopy(signature)
                    target = engine.signature
                    for key in path[:-1]:
                        target = target[key]
                    target[path[-1]] = "new setting"
                    engine.decode.reset_mock()
                    engine.score_pcm(row, pcm, None)
                    engine.score_pcm(row, pcm, None)
                    self.assertEqual(engine.decode.call_count, 1)

    def test_audio_language_token_budget_and_boundaries_invalidate_reuse(self):
        pcm = audit.np.zeros(20, dtype=audit.np.float32)
        row = {"normalized": "آب"}
        for changed_row, changed_pcm, cuts, calls in (
            (row, pcm + 1, [], 1),
            (row, pcm[:-1], [], 1),
            (row, pcm.view(audit.np.int32), [], 1),
            ({"normalized": "water"}, pcm, [], 1),
            ({**row, "document": True}, pcm, [], 1),
            (row, pcm, [10], 2),
        ):
            engine = self.new_engine(use_cli=False)
            engine.score_pcm(row, pcm, None)
            engine.decode.reset_mock()
            with patch.object(audit, "recognition_cuts", return_value=cuts):
                engine.score_pcm(changed_row, changed_pcm, None)
                engine.score_pcm(changed_row, changed_pcm, None)
            self.assertEqual(engine.decode.call_count, calls)


class RecognitionSegmentationTests(TestCase):
    def score_chunks(self, signal):
        engine = audit.RecognitionAudit.__new__(audit.RecognitionAudit)
        engine.signature = {}
        engine.transcripts = OrderedDict()
        parts = []

        def decode(part, language, tokens):
            parts.append(part)
            return "متن"

        engine.decode = decode
        result = engine.score_pcm({"normalized": "متن"}, signal, None)
        audit.np.testing.assert_array_equal(audit.np.concatenate(parts), signal)
        return [len(part) for part in parts], result

    def test_long_clip_cuts_inside_a_pause_near_the_window_limit(self):
        rate = audit.SR
        signal = audit.np.full(31 * rate, 0.1, dtype=audit.np.float32)
        pause_start, pause_end = (255 * rate // 10, 258 * rate // 10)
        signal[pause_start:pause_end] = 0
        lengths, result = self.score_chunks(signal)
        self.assertTrue(pause_start < lengths[0] < pause_end, lengths)
        self.assertEqual(result["recognition_cut_samples"], lengths[:1])
        self.assertEqual(result["recognition_scope"], "by-window")

    def test_continuous_audio_uses_a_hard_limit_and_short_clips_keep_one_pass(self):
        rate = audit.SR
        long_audio = audit.np.full(28 * rate, 0.1, dtype=audit.np.float32)
        lengths, result = self.score_chunks(long_audio)
        self.assertEqual(lengths, [27 * rate, rate])
        self.assertEqual(result["recognition_cut_samples"], [27 * rate])
        lengths, result = self.score_chunks(long_audio[:27 * rate])
        self.assertEqual(lengths, [27 * rate])
        self.assertEqual(result["recognition_scope"], "complete")
        self.assertNotIn("recognition_cut_samples", result)
