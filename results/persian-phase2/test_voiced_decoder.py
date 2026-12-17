import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn

from assess_frame_periodicity import periodicity, SR
from decoder_pairs import PROFILE
from train import digest
from trial_vocoders import Generator
from select_clear_audio import prefer_candidate
from voiced_decoder import combine, match_envelope, voice_weight, VoicedDecoder


class BandTests(unittest.TestCase):
    def setUp(self):
        self.time = np.arange(12000)/SR

    def tone(self, hz, amp=.05):
        return (amp*np.sin(2*np.pi*hz*self.time)).astype("float32")

    def test_envelope_changes_relative_energy_without_reversing_phase(self):
        low, high = self.tone(200), self.tone(2400)
        source = low + high
        reference = -.6*low - 1.8*high
        adjusted = match_envelope(reference, source)
        self.assertEqual(adjusted.dtype, source.dtype)
        self.assertEqual(adjusted.shape, source.shape)
        for component, ratio in ((low, .6), (high, 1.8)):
            self.assertAlmostEqual(float(adjusted @ component / (source @ component)), ratio, delta=.02)

    def test_envelope_cannot_synthesize_a_missing_carrier(self):
        reference = self.tone(1000)[:600]
        silence = np.zeros_like(reference)
        np.testing.assert_array_equal(match_envelope(reference, silence), silence)
        np.testing.assert_allclose(match_envelope(reference, reference), reference, atol=1e-6)
        np.testing.assert_allclose(match_envelope(reference*10, reference), 2.5*reference, atol=1e-6)
        with self.assertRaises(ValueError):
            match_envelope(reference, self.tone(1000))

    def test_accept_only_clearer_audio_without_added_periodicity_or_quality_loss(self):
        parent = dict(hits=0, peak=.6, naturalness=4., confidence=-2.)
        candidate = dict(parent, confidence=-1.)
        self.assertTrue(prefer_candidate(parent, candidate))
        for change in [dict(hits=1), dict(peak=1.), dict(naturalness=3.95), dict(confidence=-2.)]:
            self.assertFalse(prefer_candidate(parent, dict(candidate, **change)))

    def test_keep_periodic_voice_without_changing_phase(self):
        x = self.tone(200) + self.tone(1200, .01)
        self.assertGreater(voice_weight(x)[600:-600].min(), .999)
        y = combine(-x, x, np.full(40,200.))
        np.testing.assert_allclose(y[1200:-1200], x[1200:-1200], atol=1e-6)

    def test_unvoiced_noise_uses_resampled_path(self):
        residual = self.tone(4800)
        carrier = self.tone(3200)
        y = combine(residual, carrier, np.zeros(40))
        np.testing.assert_allclose(y[600:-600], residual[600:-600], atol=2e-6)
        self.assertTrue(np.isfinite(y).all())

    def test_no_voiced_energy_without_pitch(self):
        residual = self.tone(3200,.01)
        source = self.tone(320,.03) + self.tone(800,.02)
        y = combine(residual, source, np.zeros(40))
        np.testing.assert_array_equal(y, residual)
        with self.assertRaises(ValueError):
            combine(residual,source,np.ones(39))

    def test_no_sound_in_silence(self):
        x = np.zeros(600, dtype=np.float32)
        np.testing.assert_array_equal(combine(x,x,np.zeros(2)),x)
        with self.assertRaises(ValueError):
            combine(x,x[:-1],np.zeros(2))

    def test_dependent_harmonics_keep_the_raw_warning(self):
        x = self.tone(200,.04)+self.tone(1200,.05)
        observations = periodicity(x)
        self.assertGreater(observations["hits"], 0)
        frame = observations["flagged"][0]
        self.assertAlmostEqual(frame["pitch_hz"], 200, delta=1)
        self.assertGreater(frame["pitch_period_correlation"], .9)

    def test_repeating_noise_is_retained_in_the_audit(self):
        noise = np.random.default_rng(76).normal(0,.05,600)
        results = periodicity(np.tile(noise,20))
        self.assertGreater(results["hits"], 0)
        self.assertLess(np.median([r["pitch_period_correlation"] for r in results["flagged"]]),.65)

    def test_two_heads_use_identical_context(self):
        class Final(nn.Module):
            def forward(self, h, style):
                return h[:, :1, :]

        class Source(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.zeros(1))
                self.decode = nn.ModuleList([Final()])

            def generator(self, features, style, pitch):
                return features.repeat_interleave(600, dim=-1)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"fir.pt"
            model = Generator("fir").eval()
            torch.save(dict(weights=model.state_dict(), kind="fir", parent=digest(PROFILE)), path)
            decoder = VoicedDecoder(Source(), path)
            h = torch.randn(1,1090,9)*.03
            pitch = torch.full((1,18),200.)
            noise = torch.randn(1,5400)
            first = decoder.synthesize(h,pitch,None,noise)
            second = decoder.synthesize(h,pitch,None,noise)
            self.assertEqual(first.shape,(1,1,5400))
            torch.testing.assert_close(first,second,atol=0,rtol=0)
