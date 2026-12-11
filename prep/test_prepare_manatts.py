from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import prepare_manatts
from prepare_manatts import prepare


class PrepareManaTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.pending = self.root / "pending"
        self.pending.mkdir()
        self.output = self.root / "output"
        self.output.mkdir()

    def shard(self, filename, text, seconds=2, period=40):
        path = self.root / filename
        rate = 24000
        pcm = 0.2 * np.sin(np.arange(int(rate * seconds)) / period)
        pq.write_table(pa.table({
            "file name": ["42-1.wav"], "transcript": [text], "duration": [2.0],
            "match quality": ["HIGH"], "samplerate": [rate], "audio": [pcm.tolist()],
        }), path)
        return path

    def test_duplicate_preserves_a_published_dataset(self):
        first = self.shard("a_001.parquet", "متن اول")
        second = self.shard("b_001.parquet", "متن دوم")
        prepare([first], None, {"HIGH"}, 0, self.output, self.pending)
        old_manifest = (self.output / "metadata.csv").read_bytes()
        old_wave = (self.output / "wavs/mana_001_42-1.wav").read_bytes()
        with self.assertRaisesRegex(ValueError, "duplicate utterance id"):
            prepare([first, second], None, {"HIGH"}, 0, self.output, self.pending)
        self.assertEqual((self.output / "metadata.csv").read_bytes(), old_manifest)
        self.assertEqual((self.output / "wavs/mana_001_42-1.wav").read_bytes(), old_wave)

    def test_duration_mismatch_does_not_publish_an_empty_manifest(self):
        path = self.shard("a_001.parquet", "متن اول", seconds=.5)
        with self.assertRaisesRegex(ValueError, "no audio passed validation"):
            prepare([path], None, {"HIGH"}, 0, self.output, self.pending)
        self.assertFalse((self.output / "metadata.csv").exists())
        self.assertFalse((self.output / "wavs").exists())

    def test_selects_audio_across_batch_and_row_group_boundaries(self):
        path = self.root / "part_001.parquet"
        rate = 24000
        pcm = (0.2 * np.sin(np.arange(rate) / 40)).tolist()
        names = [f"42-{index}.wav" for index in range(7)]
        pq.write_table(pa.table({
            "file name": names,
            "transcript": [f"متن شماره {index}" for index in range(7)],
            "duration": [1.0] * 7,
            "match quality": ["HIGH"] * 7,
            "samplerate": [rate] * 7,
            "audio": [pcm] * 7,
        }), path, row_group_size=3)
        read_table = pq.read_table

        def reject_eager_audio(*args, **kwargs):
            self.assertNotIn("audio", kwargs["columns"], "audio must be read in batches")
            return read_table(*args, **kwargs)

        with patch.object(pq, "read_table", side_effect=reject_eager_audio), \
                patch.object(prepare_manatts, "AUDIO_BATCH_ROWS", 2, create=True):
            prepare([path], {path: {1, 3, 6}}, {"HIGH"}, 0, self.output, self.pending)

        self.assertEqual((self.output / "metadata.csv").read_text(encoding="utf-8").splitlines(), [
            "id|text|seconds|quality",
            "mana_001_42-1|متن شماره ۱|1.0|HIGH",
            "mana_001_42-3|متن شماره ۳|1.0|HIGH",
            "mana_001_42-6|متن شماره ۶|1.0|HIGH",
        ])

    def test_switching_generation_drops_stale_wavs_from_the_active_dataset(self):
        first = self.shard("a_001.parquet", "متن اول")
        second = self.shard("b_002.parquet", "متن دوم")
        prepare([first, second], None, {"HIGH"}, 0, self.output, self.pending)
        previous = self.output.resolve()
        prepare([first], None, {"HIGH"}, 0, self.output, self.pending)

        self.assertEqual({path.name for path in (self.output / "wavs").iterdir()}, {"mana_001_42-1.wav"})
        self.assertTrue((previous / "wavs/mana_002_42-1.wav").is_file())
        self.assertIn("mana_002_42-1", (previous / "metadata.csv").read_text(encoding="utf-8"))

    def test_failed_publication_preserves_the_previous_wave_and_manifest(self):
        first = self.shard("a_001.parquet", "متن اول")
        update = self.shard("b_001.parquet", "متن دیگر", period=47)
        prepare([first], None, {"HIGH"}, 0, self.output, self.pending)
        manifest = self.output / "metadata.csv"
        audio = self.output / "wavs/mana_001_42-1.wav"
        before = manifest.read_bytes(), audio.read_bytes()
        generations = set(self.root.glob(".output.generation-*"))
        replace = Path.replace

        def fail_switch(source, destination):
            if destination in {self.output, manifest}:
                raise OSError("simulated publication failure")
            return replace(source, destination)

        with patch.object(Path, "replace", fail_switch):
            with self.assertRaisesRegex(OSError, "simulated publication failure"):
                prepare([update], None, {"HIGH"}, 0, self.output, self.pending)
        self.assertEqual(manifest.read_bytes(), before[0])
        self.assertTrue(audio.read_bytes() == before[1], "previous WAV changed")
        self.assertEqual(set(self.root.glob(".output.generation-*")), generations)

    def test_upgrades_a_legacy_directory_and_preserves_other_files(self):
        legacy_wavs = self.output / "wavs"
        legacy_wavs.mkdir()
        (legacy_wavs / "legacy.wav").write_bytes(b"previous recording")
        (self.output / "metadata.csv").write_bytes(b"previous manifest")
        (self.output / "notes.txt").write_text("annotations", encoding="utf-8")
        first = self.shard("a_001.parquet", "متن اول")

        prepare([first], None, {"HIGH"}, 0, self.output, self.pending)

        self.assertTrue(self.output.is_symlink())
        self.assertEqual((self.output / "notes.txt").read_text(encoding="utf-8"), "annotations")
        previous, = self.root.glob(".output.previous-*")
        self.assertEqual((previous / "metadata.csv").read_bytes(), b"previous manifest")
        self.assertEqual((previous / "wavs/legacy.wav").read_bytes(), b"previous recording")
