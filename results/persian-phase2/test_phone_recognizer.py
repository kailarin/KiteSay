import unittest

import torch

from check_phone_recognizer import matches
from phone_recognizer import PHONES, Recognizer, SequenceEvidence, combine, normalized
from refine_phone_recognizer import weighted_loss


class SequenceTests(unittest.TestCase):
    def test_repeated_phone_and_direction(self):
        scores = torch.full((5, len(PHONES)), -12.)
        for i, ch in enumerate("be_ed"):
            scores[i, PHONES.index(ch)] = 0.
        evidence = SequenceEvidence(scores.log_softmax(-1))
        self.assertEqual(evidence.transcript, "beed")
        a = evidence.compare("beed", "bed")
        b = evidence.compare("bed", "beed")
        self.assertEqual(a["gap"], -b["gap"])
        self.assertGreater(a["gap"], 6)

    def test_vowel_needs_more_corroboration(self):
        prior = dict(verdict="uncertain", best_gap=1., forward_gap=.5, vowel={})
        for gap, outcome in [(4, "uncertain"), (7, "reference"), (-8, "uncertain")]:
            result = prior.copy()
            combine(result, dict(gap=gap, usable=True))
            self.assertEqual(result["verdict"], outcome)
        result = dict(prior, verdict="reference")
        combine(result, dict(gap=-4, usable=True))
        self.assertEqual(result["reason"], "sequence_conflict")

    def test_no_rescue_with_weak_signal(self):
        result = dict(verdict="uncertain", best_gap=2, forward_gap=2, reason="weak_alignment")
        combine(result, dict(gap=10, usable=True))
        self.assertEqual(result["verdict"], "uncertain")
        result.pop("reason")
        combine(result, dict(gap=10, usable=False))
        self.assertEqual(result["verdict"], "uncertain")
        with self.assertRaises(ValueError):
            normalized("x*")

    def test_soft_alignment_masks_padding(self):
        values = torch.zeros(2, 2, len(PHONES)).log_softmax(-1)
        losses = weighted_loss(values, [[2], [3, 1]], torch.tensor([1, 2]))
        self.assertAlmostEqual(float(losses[0]), -1.5*float(values[0, 0, 2]), places=5)
        self.assertTrue(torch.isfinite(losses).all())

    def test_padding_does_not_change_decoding(self):
        net = Recognizer().eval()
        with torch.no_grad():
            sample = torch.randn(2, 10, 3, 768)
            a = net(sample[:1, :6], torch.tensor([6]))[0]
            b = net(sample, torch.tensor([6, 10]))[0]
            torch.testing.assert_close(a[0], b[0, :6], atol=1e-5, rtol=1e-5)

    def test_free_decoding_alignment_does_not_credit_insertions(self):
        self.assertEqual(matches("bed", "beod"), dict(b=1, e=1, d=1))
        self.assertEqual(matches("bod", "bd"), dict(b=1, d=1))

    def test_center_combines_neighbours_and_rejects_invalid_grids(self):
        scores = torch.full((3, len(PHONES)), -15.)
        scores[:, PHONES.index("o")] = 0.
        ev = SequenceEvidence(scores.log_softmax(-1))
        prior = torch.zeros(len(PHONES)-1)
        prior[PHONES.index("e")-1] = .6
        prior[PHONES.index("o")-1] = .4
        for frame in range(3):
            votes = ev.center(frame, prior.numpy(), PHONES[1:])
            self.assertEqual(votes, dict(previous="e", independent="o", combined="o"))
        with self.assertRaises(ValueError):
            ev.center(-1, prior.numpy(), PHONES[1:])
