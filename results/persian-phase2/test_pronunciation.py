import json
import os
from pathlib import Path
import re
import unittest

from prepare import PersianFrontend
from pronunciation import restore_spelling
from synthesize import phonemize_for_delivery


class PronunciationChecks(unittest.TestCase):
    def test_apply_explicit_vowels_per_occurrence(self):
        self.assertEqual(restore_spelling("او مَرد است و او مُرد.", "@u mord @/st o @u m/rd"),
                         "@u m/rd @/st o @u mord.")
        self.assertEqual(restore_spelling("جای گُل و گِل", "jaye1 gel o gol"), "jaye1 gol o gel")
        self.assertEqual(restore_spelling("اِشکال", "@/$kal"), "@e$kal")

    def test_explicit_ezafe_after_consonant_and_silent_he(self):
        self.assertEqual(restore_spelling("درِ خانهٔ بزرگ", "d/r xane bozorg"), "d/re1 xaneye1 bozorg")
        self.assertEqual(restore_spelling("کتابِ من", "ketabe1 m/n"), "ketabe1 m/n")
        self.assertEqual(restore_spelling("با کیسهٔ آرد", "ba kiseh @ard"), "ba kiseye1 @ard")

    def test_contextual_homographs(self):
        self.assertEqual(restore_spelling("این کرم مرطوب‌کننده است.", "@in kerme1 m/rtub kon/nde @/st"),
                         "@in kereme1 m/rtub kon/nde @/st.")
        self.assertEqual(restore_spelling("کرم ابریشم", "kereme1 @/bri$/m"), "kerme1 @/bri$/m")
        self.assertEqual(restore_spelling("یک مرد جوان آمد.", "yek morde1 j/van @am/d"),
                         "yek m/rde1 j/van @am/d.")
        self.assertEqual(restore_spelling("آن پرنده مرد.", "@an p/r/nde mord"), "@an p/r/nde mord.")
        self.assertEqual(restore_spelling("این مرد؟", "@in mord@"), "@in mord؟")
        self.assertEqual(restore_spelling("کَرَم دوست ماست.", "kereme1 duste1 mast"), "k/r/me1 duste1 mast.")

    def test_unmatched_stem_and_split_are_left_intact(self):
        self.assertEqual(restore_spelling("دِل", "delb/r"), "delb/r")
        self.assertEqual(restore_spelling("دِل پرنده", "del o p/r/nde"), "del o p/r/nde")

    def test_question_marker_is_not_a_glottal_stop(self):
        self.assertEqual(restore_spelling("«رسید؟!»", "resid@!"), "resid؟!")
        self.assertEqual(restore_spelling("جزء؟", "joz@@"), "joz@@؟")

    def test_pauses_are_kept_when_requested(self):
        text = "خب، بیا؛ همین‌جا."
        raw = "xob biya h/minja"
        self.assertEqual(restore_spelling(text, raw), "xob biya h/minja.")
        self.assertEqual(restore_spelling(text, raw, preserve_pauses=True), "xob, biya; h/minja.")
        self.assertEqual(restore_spelling(text, "xob، biya؛ h/minja", preserve_pauses=True),
                         "xob, biya; h/minja.")


@unittest.skipUnless(os.environ.get("PERSIAN_TTS_ASSETS"), "requires the local Persian G2P assets")
class PersianPronunciationIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        torch.set_num_threads(4)
        cls.frontend = PersianFrontend(Path(os.environ["PERSIAN_TTS_ASSETS"]), "cpu")

    def test_reviewed_development_cases_on_synthesis_path(self):
        path = Path(__file__).resolve().parents[2] / "bench" / "persian_pronunciation.json"
        cases = json.loads(path.read_text(encoding="utf-8"))
        for case in cases:
            if case["split"] != "development" or case["id"] == "d07":
                continue
            with self.subTest(text=case["text"]):
                row = phonemize_for_delivery(self.frontend, case["text"], preserve_pauses=True, register="colloquial")
                self.assertRegex(row["ipa"], re.compile(case["expect"]))

    def test_unvowelled_and_verbatim_text_on_synthesis_path(self):
        for text, pattern in [
            ("او مرد است.", "mæɾd"),
            ("او مرد.", "moɾd"),
            ("کتابِ من را بده.", "ketɒbemæn"),
            ("فردا می‌آیی؟", r"\?$"),
        ]:
            with self.subTest(text=text):
                row = phonemize_for_delivery(self.frontend, text, preserve_pauses=True, register="verbatim")
                self.assertRegex(row["ipa"], pattern)


if __name__ == "__main__":
    unittest.main()
