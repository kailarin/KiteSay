from io import StringIO
from pathlib import Path
from contextlib import redirect_stdout
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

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
                                   max_spacing_wer=None, strict=False, report_only=report_only)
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
