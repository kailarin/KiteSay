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

    def shard(self, filename, text, seconds=2):
        path = self.root / filename
        rate = 24000
        pcm = 0.2 * np.sin(np.arange(int(rate * seconds)) / 40)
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
