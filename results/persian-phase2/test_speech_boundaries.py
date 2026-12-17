import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from human_timing import BoundaryPredictor, load_boundary
from learned_timing import apply_timing
from speech_boundaries import STEP, SUB, fractional_expansion, speech_targets


class BoundaryTests(unittest.TestCase):
    def setUp(self):
        self.x = np.repeat(np.r_[np.zeros(8), np.ones(36)*.08, np.zeros(8)], STEP)

    def test_outer_silence(self):
        ref = speech_targets(self.x, 'ha', [[4], [8]], [1,2])[0]
        ext = speech_targets(np.pad(self.x, 9600), 'ha', [[24], [28]], [1,2])[0]
        np.testing.assert_array_equal(ext-ref, [80, 0, 0, 80])

    def test_inner_silence_is_shared_by_boundary_tokens(self):
        a = speech_targets(np.r_[self.x,self.x], 'a, h', [[8],[17]], [1,4])[0]
        x = np.r_[self.x, np.zeros(9600), self.x]
        b, _, _, quiet = speech_targets(x, 'a, h', [[8],[37]], [1,4])
        np.testing.assert_array_equal(b-a, [0,0,40,40,0,0])
        self.assertEqual(int(quiet[2:4].sum()), 96)

    def test_quiet_runs_separated_by_noise_keep_both_boundaries(self):
        x = self.x.copy()
        y = self.x.copy()
        x[-STEP:] = .03
        y[:STEP] = .03
        a = speech_targets(np.r_[x,y], 'a s', [[8],[17]], [1,3])[0]
        b = speech_targets(np.r_[x,np.zeros(9600),y], 'a s', [[8],[37]], [1,3])[0]
        np.testing.assert_array_equal(b-a, [0,0,80,0,0])

    def test_unpadded_speech(self):
        x = np.full(40*STEP,.1)
        ref = speech_targets(x, 'ma', [[2], [8]], [1,2])[0]
        ext = speech_targets(np.pad(x, 9600), 'ma', [[22], [28]], [1,2])[0]
        np.testing.assert_array_equal(ext-ref, [80,0,0,80])

    def test_no_forced_break_and_no_breath_mask_on_consonants(self):
        x = np.tile([-.01,.01], 26*STEP)
        units, _, airy, quiet = speech_targets(x, 's h', [[4],[8]], [1,3])
        self.assertEqual(units[2], 0)
        np.testing.assert_array_equal((airy+quiet)[[1,3]], [0,0])

    def test_bad_evidence(self):
        for wave, hits, positions in [(self.x,[[4]],[1]), (self.x,[[5],[4]],[1,2]),
                                      (self.x*0,[[4],[8]],[1,2]), (self.x,[[4],[90]],[1,2])]:
            with self.assertRaises(ValueError):
                speech_targets(wave, 'ba', hits, positions)

    def test_fractional_conservation(self):
        duration = torch.tensor([1,1.4,0,1.6,1])
        weights, dominant = fractional_expansion(duration)
        torch.testing.assert_close(weights.sum(0), torch.ones(5))
        torch.testing.assert_close(weights.sum(1), duration)
        self.assertTrue((dominant.diff() >= 0).all())
        self.assertEqual(dominant.tolist(), [0,1,3,3,4])
        self.assertEqual(fractional_expansion(torch.tensor([1.,1/SUB]))[0].shape, (2,2))

    def test_safe_adjustment(self):
        model = BoundaryPredictor(4).eval()
        hidden = torch.randn(1,5,4)
        original = torch.tensor([9,2,1,2,9])
        for phones in ("h a", "s f", "b i"):
            result = apply_timing(model, hidden, original, phones, .65)
            self.assertTrue(torch.all(result[[1,3]] >= 1))
            self.assertEqual(original.tolist(), [9,2,1,2,9])
            audio = np.repeat([.001,.1,.001,.001,.001,.1,.001], 600).astype("float32")
            ids = torch.tensor([0,1,2,2,2,3,4])
            out = model.levels(hidden, phones, ids, audio, .65)
            self.assertTrue(np.all((out > 0) & (out <= audio)))
            np.testing.assert_array_equal(model.levels(hidden, phones, ids, audio, 0), audio)

    def test_unrelated_split_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp)/"timing.pt"
            torch.save(dict(data="incorrect"), checkpoint)
            with self.assertRaises(ValueError):
                load_boundary(checkpoint, checkpoint, "cpu")
