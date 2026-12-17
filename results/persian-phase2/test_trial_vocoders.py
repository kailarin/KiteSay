import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

from decoder_pairs import PROFILE, normalized, shingles
from train import digest
from train_trial_vocoders import batch, objective
from trial_vocoders import Generator, Replacement, Resample, excitation


class TrialTests(unittest.TestCase):
    def test_constant_response_at_every_phase(self):
        for rate in (4, 5):
            x = torch.ones(2, 3, 17)
            y = Resample(rate)(x)
            self.assertEqual(y.shape, (2, 3, 17*rate))
            torch.testing.assert_close(y, torch.ones_like(y), atol=2e-6, rtol=0)

    def test_unvoiced_source(self):
        noise = torch.randn(2, 2400)
        result = excitation(torch.zeros(2, 8), noise)
        torch.testing.assert_close(result, noise)

    def test_decoder_gradient_and_length(self):
        for mode in ("fir", "complex"):
            decoder = Generator(mode)
            out = decoder(torch.randn(2, 1090, 13), torch.full((2, 26), 180.), torch.randn(2, 7800))
            self.assertEqual(out.shape, (2, 7800))
            loss = objective(out, torch.randn_like(out)*.05, [torch.hann_window(128)])
            loss.backward()
            for p in decoder.parameters():
                self.assertIsNotNone(p.grad)
                self.assertTrue(torch.isfinite(p.grad).all())

    def test_reload_without_running_original_generator(self):
        with tempfile.TemporaryDirectory() as folder:
            f = Path(folder) / "candidate.pt"
            for kind in ("fir", "complex"):
                model = Generator(kind).eval()
                torch.save(dict(weights=model.state_dict(), kind=kind, parent=digest(PROFILE)), f)
                parent = nn.Linear(1, 1).eval()
                decoder = Replacement(parent, f)
                h = torch.randn(1, 1090, 12)
                pitch = torch.full((1, 24), 200.)
                with patch("trial_vocoders.context", return_value=h):
                    first = decoder(None, pitch, None, None)
                    second = decoder(None, pitch, None, None)
                torch.testing.assert_close(first, second, rtol=0, atol=0)
                noise = torch.randn(1, 7200, generator=torch.Generator().manual_seed(27))
                torch.testing.assert_close(first[:, 0], model(h, pitch, noise))

    def test_reject_other_profile(self):
        with tempfile.TemporaryDirectory() as folder:
            f = Path(folder) / "candidate.pt"
            torch.save(dict(parent="different"), f)
            with self.assertRaises(ValueError):
                Replacement(nn.Identity(), f)

    def test_validation_never_crosses_utterance_boundaries(self):
        bank = [torch.arange(12).view(-1, 1).float().expand(12, n) for n in (1, 2, 600)]
        a, _, _, _ = batch(bank, torch.tensor([[0, 4], [6, 6]]), 4, 2, torch.Generator(), fixed=True)
        self.assertEqual(a.shape, (2, 1, 4))
        self.assertLess(a[0].max(), 4)
        self.assertGreaterEqual(a[1].min(), 6)

    def test_persian_duplicate_normalization(self):
        a = normalized("هنوز آنجا هستی؟")
        b = normalized("هنوز آنجا هستي")
        self.assertTrue(shingles(a) & shingles(b))
