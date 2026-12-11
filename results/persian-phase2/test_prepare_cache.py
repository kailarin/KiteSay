import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from prepare import asset_revision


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
