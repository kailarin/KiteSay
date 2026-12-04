import unittest

import torch

from adapt_acoustic import peak_penalty


class PeakTrainingChecks(unittest.TestCase):
    def test_isolated_transient_is_not_diluted_by_clip_length(self):
        for size in (120, 24000):
            audio = torch.zeros(size)
            audio[17] = -0.85
            audio.requires_grad_()
            penalty = peak_penalty(audio, 0.75)
            self.assertAlmostEqual(penalty.item(), 0.01, places=6)
            penalty.backward()
            self.assertAlmostEqual(audio.grad[17].item(), -0.2, places=6)
            self.assertEqual(torch.count_nonzero(audio.grad).item(), 1)

    def test_quiet_audio_and_original_training_objective(self):
        self.assertEqual(peak_penalty(torch.tensor([0.6, -0.75]), 0.75).item(), 0)
        self.assertAlmostEqual(peak_penalty(torch.tensor([1.0, 0.0])).item(), 0.005, places=6)
