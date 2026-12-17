import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from assess_hambam import calibrate, trials
from link_evidence import fit, link_features, load_calibration, refine
from phone_evidence import PhoneEvidence
from phone_probe import SYMBOLS
from prepare_hambam import ezafe, normalize
from train import digest


class HumanReferenceTests(unittest.TestCase):
    def test_require_surface_and_grammar(self):
        words = [("ruz=e", "day=EZ"), ("hame=ye", "all=EZ"), ("xub=e", "good=COP")]
        self.assertEqual(ezafe("ruze hameye xube", words), [(3, "e"), (9, "ye")])
        self.assertEqual(ezafe("ruze ruze hame xube", words), [])
        self.assertEqual(normalize("s\u030c"), "š")

    def test_test_data_cannot_train_calibration(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)
            (path / "scores.json").write_text(json.dumps(dict(split="test")))
            with self.assertRaises(ValueError):
                calibrate(path)
        with self.assertRaises(ValueError):
            fit([dict(values=[1]*9, sign=1)] * 50)

    def test_checkpoint_and_manifest_are_bound(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)
            model = path / "model"
            model.write_bytes(b"frozen")
            cal = path / "cal.json"
            cal.write_text(json.dumps(dict(checkpoint=digest(model), manifest="bad", version=1)))
            with self.assertRaises(ValueError):
                load_calibration(cal, model, model)
            model.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                load_calibration(cal, model)

    def test_positive_and_negative_controls(self):
        items = list(trials(dict(id="sample", ipa="hɒje dær", ezafe=[[3, "ye"]])))
        self.assertIn(("omit_ye", 2, "je", ""), items)
        self.assertIn(("ezafe_ye", 3, "e", ""), items)
        self.assertIn(("extra_ye", 4, "", "je"), items)

    def test_same_evidence_with_reversed_reference(self):
        p = np.zeros((8, len(SYMBOLS)))
        p[4, SYMBOLS.index("e")] = .99
        hits = [[0], [2], [4], [6]]
        forward = link_features("ɒjeb", "ɒb", hits, [], p, dict(forward_gap=1, best_gap=1))
        reverse = link_features("ɒb", "ɒjeb", [], hits, p, dict(forward_gap=-1, best_gap=-1))
        self.assertEqual(forward["values"], reverse["values"])
        for feature, expected in [(forward, "reference"), (reverse, "alternative")]:
            result = dict(verdict="uncertain")
            refine(result, feature, {"2": [0]*9+[6]})
            self.assertEqual(result["verdict"], expected)
        self.assertIsNone(link_features("ɒjejeb", "ɒjeb", [[i] for i in range(6)], [], p, {}))

    def test_do_not_override_bad_alignment_or_contradiction(self):
        evidence = dict(width=1, values=[1]*9, sign=1)
        for state in (dict(verdict="uncertain", reason="weak_alignment"), dict(verdict="alternative")):
            refine(state, evidence, {"1": [0]*9+[6]})
            self.assertEqual(state["verdict"], "uncertain")

    def test_weak_path_needs_strong_or_continuous_support(self):
        frames = np.full((7, 5), -12., dtype=np.float32)
        frames[np.arange(7), [0, 1, 0, 2, 0, 3, 0]] = 0
        frames[3, 4] = -.5
        p = np.zeros((7, len(SYMBOLS)))
        p[3, SYMBOLS.index("æ")] = .95
        scorer = PhoneEvidence(frames, {"b": 1, "æ": 2, "d": 3, "o": 4}, 0, ["bæd"], p)
        self.assertEqual(scorer.compare("bod")["verdict"], "uncertain")
        p[4, SYMBOLS.index("æ")] = .92
        self.assertEqual(scorer.compare("bod")["verdict"], "reference")
