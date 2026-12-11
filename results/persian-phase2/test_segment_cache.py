import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import assess_domain_scale as domain


class SegmentCacheTests(TestCase):
    def test_zero_budget_spills_and_reuses_the_exact_segment(self):
        segment = {"ipa": "ɒb", "text": "آب", "style": "conversational", "intensity": 0.8}
        rows = [dict(id=key, domain="everyday", family="check", segments=[segment]) for key in ("a", "b")]
        signal = np.linspace(-0.2, 0.2, domain.SR, dtype=np.float32)
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            base = folder / "base"
            base.mkdir()
            checkpoint = folder / "model.pth"
            accent = folder / "accent.pth"
            for path in (checkpoint, accent, base / "af_heart.pt"):
                path.write_bytes(b"asset")
            (folder / "phones.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
            args = SimpleNamespace(out=folder, device="cpu", assets=folder, checkpoint=checkpoint, accent_model=accent,
                                   seed=1, audio_per_domain=0, finance_audio=None, keep_per_domain=2,
                                   segment_cache_bytes=0)
            with patch.object(domain, "load_start", return_value=(None, None, None)), \
                    patch.object(domain, "apply_weights"), patch.object(domain, "mix_voice"), \
                    patch.object(domain, "load_accent"), \
                    patch.object(domain, "render_expressive", return_value=(signal, {})) as render, \
                    patch.object(np, "save", wraps=np.save) as save, patch.object(np, "load", wraps=np.load) as load:
                self.assertFalse(domain.render_batch(args))
            self.assertEqual(render.call_count, 1)
            self.assertEqual(save.call_count, 1)
            self.assertEqual(load.call_count, 1)
            np.testing.assert_array_equal(save.call_args.args[1], signal)
            self.assertFalse(list(folder.glob("segments-*")))
            results = domain.read_rows(folder / "waveforms.jsonl")
            self.assertEqual(len(results), 2)
            self.assertEqual(results[0]["wav_sha256"], results[1]["wav_sha256"])
