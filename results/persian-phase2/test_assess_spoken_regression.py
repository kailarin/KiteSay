from collections import OrderedDict
from copy import deepcopy
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import assess_spoken_regression as audit


class EvaluationExitTests(TestCase):
    def run_incomplete(self, report_only):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            profile = root / "profile.json"
            profile.write_text("{}", encoding="utf-8")
            args = SimpleNamespace(profile=profile, out=root / "result", text_only=False,
                                   development_only=False, reuse_audio=None, baseline=None,
                                   max_phone_error_rate=0, max_wer=None, max_cer=None,
                                   max_spacing_wer=None, strict=False, report_only=report_only, spoken_references=None)
            record = dict(key="example", split="development", source="fixture", error="audio unavailable")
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


class SpokenReferenceTests(TestCase):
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
