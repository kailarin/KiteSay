import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import check_synthesis_baseline as baseline_check


class SynthesisBaselineTests(unittest.TestCase):
    def test_smoke_writes_report_and_fails_if_audio_differs(self):
        record = dict(id="persian-colloquial", text="سلام.", normalized="سلام.", sample_rate=24000,
                      samples=24000, wav_sha256="expected")
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            baseline = root / "baseline.json"
            baseline.write_text(json.dumps({"records": [record]}), encoding="utf-8")
            for digest in ("expected", "changed"):
                with self.subTest(digest=digest):
                    out = root / digest
                    argv = ["check", "--assets", str(root), "--out", str(out),
                            "--baseline", str(baseline), "--smoke"]
                    with (patch("sys.argv", argv),
                          patch.object(baseline_check, "render_cases",
                                       return_value={"records": [dict(record, wav_sha256=digest)]})):
                        if digest == "expected":
                            baseline_check.main()
                        else:
                            with self.assertRaisesRegex(SystemExit, "audio differs from baseline"):
                                baseline_check.main()
                    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
                    self.assertEqual(report["records"][0]["audio_matches_baseline"], digest == "expected")
