import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from prepare import asset_revision, file_revision, pin_recordings


class PreparationCacheTests(TestCase):
    def test_same_size_and_timestamp_cannot_hide_an_asset_change(self):
        with TemporaryDirectory() as folder:
            wav = Path(folder) / "voice.wav"
            wav.write_bytes(b"old content")
            before = asset_revision((wav,))
            original = wav.stat()
            wav.write_bytes(b"new content")
            os.utime(wav, ns=(original.st_atime_ns, original.st_mtime_ns))
            self.assertNotEqual(before, asset_revision((wav,)))

    def test_touching_an_asset_keeps_its_content_identity(self):
        with TemporaryDirectory() as folder:
            asset = Path(folder) / "config.json"
            asset.write_text("{}", encoding="utf-8")
            before = asset_revision((asset,))
            stat = asset.stat()
            os.utime(asset, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
            self.assertEqual(before, asset_revision((asset,)))

    def test_training_rejects_new_audio_under_an_old_alignment(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            first, second = root / "first", root / "second"
            for directory, data in ((first, b"original"), (second, b"changed")):
                directory.mkdir()
                (directory / "voice.wav").write_bytes(data)
            current = root / "current"
            current.symlink_to(first, target_is_directory=True)
            row = dict(id="sample", wav=str(current / "voice.wav"), wav_revision=file_revision(first / "voice.wav"))
            pinned, = pin_recordings([row], verify=True)
            current.unlink()
            current.symlink_to(second, target_is_directory=True)
            self.assertEqual(Path(pinned["wav"]).read_bytes(), b"original")
            with self.assertRaisesRegex(ValueError, "differs from the alignment for sample"):
                pin_recordings([row], verify=True)
            legacy, = pin_recordings([dict(row, wav_revision=None)], verify=True)
            self.assertEqual(Path(legacy["wav"]).read_bytes(), b"changed")
