import unittest
from types import SimpleNamespace

import numpy as np
import torch

from learned_delivery import apply_accent, natural_targets
from learned_timing import redistribute
from prepare import SR
from prosody import PROFILES, change_pitch, delivery_profile, infer_style, join_utterances, split_sentences
from synthesize import colloquial_pronunciation, colloquial_text, utterances


class ProsodyChecks(unittest.TestCase):
    def test_route_question_types_and_interjections(self):
        self.assertEqual(infer_style("بسته رسید؟"), "question")
        self.assertEqual(infer_style("چرا؟"), "wh-question")
        self.assertEqual(infer_style("واقعاً؟!"), "surprise")
        self.assertEqual(infer_style("چه عالی، قبول شدی!"), "joy")
        self.assertEqual(infer_style("همین‌جا بمان!"), "emphasis")

    def test_split_keeps_decimal_and_combined_punctuation(self):
        self.assertEqual(split_sentences("ساعت ۴.۵ است. واقعاً؟!وای!\nتمام شد."),
                         ["ساعت ۴.۵ است.", "واقعاً؟!", "وای!", "تمام شد."])

    def test_accept_two_modes_and_reject_unknown(self):
        profile = delivery_profile("surprise+question")
        self.assertEqual(profile.pitch[0], (PROFILES["surprise"].pitch[0] + PROFILES["question"].pitch[0])/2)
        with self.assertRaises(ValueError):
            delivery_profile("question+unknown")

    def test_pitch_control_preserves_nonvoiced_values(self):
        f0 = torch.tensor([[0.] + [200.] * 31 + [0.]])
        result, _, metrics = change_pitch(f0, PROFILES["question"], .65)
        self.assertEqual(result[0, 0].item(), 0.)
        self.assertEqual(result[0, -1].item(), 0.)
        self.assertGreater(result[0, -2].item(), result[0, 1].item())
        self.assertGreater(metrics["pitch_shift_end_st"], 0.)

    def test_dialogue_question_has_stronger_tail_and_keeps_neutral(self):
        self.assertGreater(delivery_profile("question", "dialogue").pitch[-1], PROFILES["question"].pitch[-1])
        self.assertEqual(delivery_profile("neutral", "dialogue"), PROFILES["neutral"])

    def test_colloquial_contractions_only_replace_complete_words(self):
        self.assertEqual(colloquial_text("نمی‌دانم می‌توانی کمک کنی یا نه؛ همین حالا بگو."),
                         "نمی‌دونم می‌تونی کمک کنی یا نه؛ همین الان بگو.")
        self.assertEqual(colloquial_text("می‌خواهید بروید؟ اطلاعیهٔ رسمی."), "می‌خواهید بروید؟ اطلاعیهٔ رسمی.")

    def test_colloquial_pronunciation_does_not_change_formal_words(self):
        self.assertEqual(colloquial_pronunciation("خونهٔ ما", "xɒnejemɒ"), "xunejemɒ")
        self.assertEqual(colloquial_pronunciation("کتابخانه", "ketɒbxɒne"), "ketɒbxɒne")
        self.assertEqual(colloquial_pronunciation("نمی‌دونم", "nemidonæm"), "nemidunæm")
        self.assertEqual(colloquial_pronunciation("یه کم", "jekæm", clear=True), "je kæm")
        self.assertEqual(colloquial_pronunciation("کم", "jekæm", clear=True), "jekæm")

    def test_neutral_keeps_text_as_one_utterance(self):
        args = SimpleNamespace(dialogue=None, text="بسته رسید؟ خیلی خوب شد.", style="neutral", intensity=.65)
        self.assertEqual(len(utterances(args)), 1)
        args.style = "auto"
        self.assertEqual([style for _, style, _ in utterances(args)], ["question", "conversational"])

    def test_join_provides_silence_between_turns(self):
        sample = np.ones(SR, dtype=np.float32) * .08
        joined = join_utterances([(sample, "question"), (sample, "joy")])
        self.assertGreater(len(joined), 2 * SR)
        self.assertTrue(np.all(joined[SR:SR+round(.35*SR)] == 0))

    def test_learned_accent_keeps_unvoiced_frames_unchanged(self):
        matching = torch.tensor([0, 1, 1, 2, 2, 3, 3, 4])
        pitch = torch.tensor([[0., 190., 190., 205., 205., 215., 215., 0.]])

        def predictor(hidden):
            return torch.tensor([[[0., 0.], [0., 0.], [2., 1.], [3., 1.], [0., 0.]]])

        adjusted, level = apply_accent(predictor, None, pitch, matching, "aio", .6)
        self.assertEqual(adjusted.shape, pitch.shape)
        self.assertEqual(level.shape, pitch.shape)
        self.assertEqual(adjusted[0, 0].item(), 0.)
        self.assertEqual(adjusted[0, -1].item(), 0.)
        self.assertFalse(torch.equal(adjusted, pitch))

    def test_natural_accent_targets_reject_silence(self):
        self.assertIsNone(natural_targets(np.zeros(SR, dtype=np.float32), [5, 20, 10, 5], "ai"))

    def test_timing_preserves_total_and_leaves_consonants_untouched(self):
        duration = torch.tensor([3, 12, 4, 9, 5, 10, 6])
        mask = torch.tensor([False, True, False, True, False, True, False])
        correction = torch.tensor([9., .4, 9., -.4, 9., .2, 9.])
        adjusted = redistribute(duration, mask, correction, 1.)
        self.assertEqual(int(adjusted.sum()), int(duration.sum()))
        self.assertTrue(torch.equal(adjusted[~mask], duration[~mask]))
        self.assertTrue(torch.all(adjusted >= 1))
        self.assertGreater(int(adjusted[1]), int(duration[1]))
        self.assertTrue(torch.equal(redistribute(duration, mask, correction, 0.), duration))


if __name__ == "__main__":
    unittest.main()
