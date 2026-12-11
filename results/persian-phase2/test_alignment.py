from unittest import TestCase
from unittest.mock import patch

import numpy as np

from prepare import force_align


class ReverseAlignmentTests(TestCase):
    def test_score_only_matches_the_path_score_without_building_phone_hits(self):
        scores = np.array([
            [-0.1, -1.5, -2.0],
            [-3.2, -0.5, -1.4],
            [-0.2, -2.4, -1.0],
            [-0.3, -0.1, -1.6],
            [-0.4, -0.7, -1.2],
            [-0.4, -1.0, -0.7],
            [-0.2, -3.0, -3.3],
        ], dtype=np.float32)
        labels = [1, 1, 2]
        hits, reference = force_align(scores, labels, 0)
        self.assertEqual(len(hits), len(labels))
        with patch.object(np, "flatnonzero", side_effect=AssertionError("phone hits requested")):
            paths, score = force_align(scores, labels, 0, return_hits=False)
        self.assertIsNone(paths)
        self.assertEqual(score.hex(), reference.hex())

    def test_score_only_preserves_the_unreachable_path_failure(self):
        scores = np.zeros((1, 3), dtype=np.float32)
        for return_hits in (True, False):
            with self.assertRaisesRegex(ValueError, "CTC path has no finite score"):
                force_align(scores, [1, 1], 0, return_hits=return_hits)
