import tracemalloc
from unittest import TestCase

from asr_scoring import recognition_scores, spacing_edits


class RecognitionScoringTests(TestCase):
    def test_marked_letter_name_matches_the_standalone_latin_letter(self):
        score = recognition_scores("اِکس مساوی دو است", "X مساوی دو است")
        self.assertEqual(score["word_edits"], 1)
        self.assertEqual(score["spacing_word_edits"], 0)
        self.assertGreater(recognition_scores("اِکس مساوی دو است", "X-ray مساوی دو است")["spacing_word_edits"], 0)

    def test_punctuation_after_a_marked_letter_preserves_its_equivalence(self):
        score = recognition_scores("اِکس، سپس برو.", "X، سپس برو.")
        self.assertEqual(score["word_edits"], 1)
        self.assertEqual(score["normalized_word_edits"], 0)
        self.assertEqual(score["spacing_word_edits"], 0)

    def test_matching_transcript_has_zero_errors_with_both_letter_spellings(self):
        text = "اِکس و x را بخوان."
        score = recognition_scores(text, text)
        self.assertEqual(score["normalized_char_edits"], 0)
        self.assertEqual(score["normalized_word_edits"], 0)

    def test_spacing_does_not_count_as_recognition_error(self):
        score = recognition_scores("می‌روم و کتاب‌ها را می‌خوانم", "میروم و کتابها را میخوانم")
        self.assertEqual(score["word_edits"], 6)
        self.assertEqual(score["spacing_word_edits"], 0)
        self.assertEqual(spacing_edits("از نو شت".split(), "ازنوشت".split()), 0)

    def test_lexical_difference_is_preserved_when_spacing_changes(self):
        score = recognition_scores("آن کتاب‌ها را می‌خوانم", "آن دفترها را میخوانم")
        self.assertEqual(score["spacing_word_edits"], 2)
        self.assertGreater(score["normalized_char_edits"], 0)

    def test_long_spacing_comparison_bounds_working_memory(self):
        reference = [f"واژه{index}" for index in range(240)]
        hypothesis = ["".join(reference[index:index + 3]) for index in range(0, len(reference), 3)]
        tracemalloc.start()
        try:
            self.assertEqual(spacing_edits(reference, hypothesis), 0)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertLess(peak, 150_000)

    def test_digits_and_case_are_normalized_without_losing_a_sign(self):
        words = {12: "دوازده"}
        reference = "Save مبلغ منفی دوازده دلار"
        score = recognition_scores(reference, "save مبلغ −١٢ دلار", cardinal=words.__getitem__)
        self.assertEqual(score["normalized_word_edits"], 0)
        wrong_sign = recognition_scores(reference, "save مبلغ ١٢ دلار", cardinal=words.__getitem__)
        self.assertEqual(wrong_sign["spacing_word_edits"], 1)

    def test_mathematical_signs_do_not_disappear_in_any_error_metric(self):
        scores = recognition_scores("تمرین x+y", "تمرین x-y")
        for metric in ("char_edits", "word_edits", "normalized_char_edits", "normalized_word_edits", "spacing_word_edits"):
            with self.subTest(metric=metric):
                self.assertGreater(scores[metric], 0)
        self.assertEqual(recognition_scores("x × y", "x*y")["spacing_word_edits"], 0)
        self.assertEqual(recognition_scores("Save، بعد برو.", "Save بعد برو")["word_edits"], 0)

    def test_units_keep_meaningful_case_and_match_their_spoken_name(self):
        self.assertGreater(recognition_scores("توان ۵ MW", "توان ۵ mW")["spacing_word_edits"], 0)
        scores = recognition_scores("توان پنج مگا وات", "توان ۵ MW", cardinal={5: "پنج"}.__getitem__)
        self.assertEqual(scores["normalized_word_edits"], 0)
        self.assertEqual(recognition_scores("فایل SAVE", "فایل save")["spacing_word_edits"], 0)
