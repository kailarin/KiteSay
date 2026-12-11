from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import assess_spoken_regression as spoken
import assess_domain_scale as domain
from assess_domain_scale import resumable_wave
from train import digest


class WaveResumeTests(TestCase):
    def test_waveform_settings_hash_files_without_reading_them_whole(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            base = folder / "base"
            base.mkdir()
            inputs = {
                "phones_sha256": (folder / "phones.jsonl", b""),
                "checkpoint_sha256": (folder / "model.pth", b"model"),
                "accent_sha256": (folder / "accent.pth", b"accent"),
                "voice_sha256": (base / "af_heart.pt", b"voice"),
            }
            for path, content in inputs.values():
                path.write_bytes(content)
            args = SimpleNamespace(out=folder, assets=folder, checkpoint=folder / "model.pth",
                                   accent_model=folder / "accent.pth", device="cpu", seed=1,
                                   audio_per_domain=0, finance_audio=None, keep_per_domain=1)
            with patch.object(Path, "read_bytes", side_effect=AssertionError("loaded a whole file")), \
                    patch.object(domain, "load_start", side_effect=RuntimeError("settings saved")), \
                    self.assertRaisesRegex(RuntimeError, "settings saved"):
                domain.render_batch(args)
            settings = json.loads((folder / "waveforms-settings.json").read_text())
            for key, (_, content) in inputs.items():
                self.assertEqual(settings[key], sha256(content).hexdigest())

    def test_missing_or_tampered_evidence_must_be_rendered_again(self):
        with TemporaryDirectory() as directory:
            wave = Path(directory) / "clip.wav"
            wave.write_bytes(b"original waveform")
            fingerprint = digest(wave)
            self.assertTrue(resumable_wave({"wav": str(wave), "wav_sha256": fingerprint}))
            self.assertTrue(resumable_wave({"id": "measured-without-a-file"}))
            self.assertFalse(resumable_wave({"wav": str(wave)}))
            wave.write_bytes(b"replaced waveform")
            self.assertFalse(resumable_wave({"wav": str(wave), "wav_sha256": fingerprint}))

    def test_spoken_evaluation_rejects_an_unverified_old_wave_before_scoring(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / "clip.wav").write_bytes(b"archived but unverified")
            out = folder / "new"
            out.mkdir()
            recognizer = Mock()
            recognizer.score_pcm.return_value = {}
            with patch.object(spoken, "read_audio"), self.assertRaisesRegex(ValueError, "SHA-256"):
                spoken.reuse_record({"audio": {"wav": "clip.wav"}}, folder, out, recognizer, None)
            self.assertFalse((out / "clip.wav").exists())
