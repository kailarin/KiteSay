from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import assess_spoken_regression as spoken
from assess_domain_scale import resumable_wave
from train import digest


class WaveResumeTests(TestCase):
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
