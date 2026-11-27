import unicodedata
import unittest
from collections import defaultdict

from specialty_lexicon import phrase_key, pronunciations, specialty_spans, terms
from spoken_text import verbalize


class SpecialtyLexiconTests(unittest.TestCase):
    def test_coverage_and_unconditional_readings(self):
        by_domain = defaultdict(set)
        readings = defaultdict(set)
        for term in terms():
            by_domain[term.domain[:2]].add(term.specialty)
            self.assertTrue(phrase_key(term.written))
            if not term.cues:
                readings[phrase_key(term.written)].add(term.spoken)
        self.assertEqual(sorted(by_domain), [f"{number:02}" for number in range(1, 15)])
        self.assertTrue(all(len(branches) >= 6 for branches in by_domain.values()))
        self.assertFalse({key: values for key, values in readings.items() if len(values) > 1})

    def test_acronyms_choose_by_nearby_words_on_either_side(self):
        examples = [
            ("در تصویربرداری، CT بررسی شد.", "سی تی اِسکَن"),
            ("CT کنار رله به تابلو برق وصل شد.", "ترانسِ جریان"),
            ("نتیجهٔ PT آزمایش خون در بخش انعقاد ثبت شد.", "زمانِ پروترومبین"),
            ("در برنامهٔ توانبخشی مقدار PT ثبت شد.", "فیزیوتراپی"),
            ("HR در بخش استخدام مطرح شد.", "مَنابِعِ اِنسانی"),
            ("در پروندهٔ قلب، HR ثبت شد.", "ضربانِ قلب"),
            ("در جلسهٔ دیپلماسی دربارهٔ IR گفتند.", "روابطِ بین‌المِلَل"),
            ("IR در طیف‌سنجی مطرح است.", "طیف‌سنجیِ فروسرخ"),
            ("در گزارش تصویربرداری IR مطرح شد.", "رادیولوژیِ مداخله‌ای"),
            ("در کنترلِ کارگاه periodization در تمرین مطرح شد.", "دوره‌بَندیِ تَمرین"),
        ]
        for text, spoken in examples:
            with self.subTest(text=text):
                self.assertIn(spoken, [value for _, _, value in specialty_spans(text, [])])

    def test_unknown_and_ambiguous_abbreviations_keep_spelling(self):
        for text in ("گفتند CT نوشته شد.", "CT ثبت شد. رادیولوژی در جملهٔ بعد است.",
                     "در تصویربرداری ct آمده است.", "قلب HR استخدام"):
            with self.subTest(text=text):
                self.assertEqual(list(specialty_spans(text, [])), [])

    def test_aliases_and_writing_variants(self):
        examples = [
            ("Finite-element analysis انجام شد.", "تحلیلِ اِلِمانِ محدود"),
            ("در متن mise en scene را بخوان.", "میزانْسِن"),
            ("در قرارداد اجرت المثل درج شده است.", "اُجرَت‌المِثل"),
            ("برای برق ضريب توان مهم است.", "ضریبِ توان"),
        ]
        for text, spoken in examples:
            with self.subTest(text=text):
                self.assertIn(spoken, [value for _, _, value in specialty_spans(text, [])])
        self.assertEqual(list(specialty_spans("اصلِ اَجرت‌المثل را خواندم.", [])), [])

    def test_protected_structured_content(self):
        text = 'در بخش قلب `CAD` و «$x^2$» و https://example.org/haiku را دیدند.'
        spoken = verbalize(text, str, str)
        self.assertNotIn("بیماریِ عروقِ کُرونَر", spoken)
        self.assertNotIn("هایکو", spoken)
        self.assertIn("به توان", spoken)

    def test_reviewed_phonemes_are_aligned_to_the_spoken_reading(self):
        self.assertEqual(pronunciations()["آرایهٔ آنتن"], "ʔɒɾɒjeje ʔɒnten")
        self.assertEqual(pronunciations()[unicodedata.normalize("NFC", "حَقِّ شُفعه")], "hæɣɣe ʃofʔe")
