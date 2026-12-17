import json
import os
from pathlib import Path
import re
from types import SimpleNamespace
import unittest

from prepare import PersianFrontend
from assess_domain_scale import missing_sequence, normalized_phones, normalized_words
from assess_pronunciation import assess_case
from domain_benchmark_cases import fixed_finance_cases
from pronunciation import (
    align_written_words, pronunciation_prompt, recover_marked_words, restore_spelling, unexpected_repetition,
    unmatched_marked_words,
)
from spoken_text import anchor_ipa
from synthesize import phonemize_for_delivery, synthesis_pieces, utterances


class PronunciationChecks(unittest.TestCase):
    def test_unstressed_conjunction_requires_two_verbs_in_one_clause(self):
        for text, raw in (("نوشت و رفت.", "neve$t @o r/ft"),
                          ("رفت و برگشت.", "r/ft @o b/rg/$t")):
            with self.subTest(text=text):
                self.assertEqual(restore_spelling(text, raw), raw + ".")
                self.assertEqual(restore_spelling(text, raw, counted_phrases=True),
                                 raw.replace("@o", "o") + ".")
        for text, raw in (("نوشت، و رفت.", "neve$t @o r/ft"),
                          ("نوشت و رفت.", "neve$t v/ r/ft"),
                          ("هشت و پنج", "h/$t @o p/nj"),
                          ("نوشت و دفتر را بست.", "neve$t @o d/ft/r ra b/st")):
            with self.subTest(text=text):
                self.assertEqual(restore_spelling(text, raw, counted_phrases=True),
                                 restore_spelling(text, raw))

    def test_counted_object_preserves_the_surface_vowel_and_initial_ezafe(self):
        text = "روی برگه دو خط نوشت."
        raw = "ruye1 b/rgeye1 do x/t neve$t"
        self.assertEqual(restore_spelling(text, raw, preserve_pauses=True), raw + ".")
        self.assertEqual(restore_spelling(text, raw, counted_phrases=True), "ruye1 b/rge do x/t neve$t.")
        for written, source, expected in (
            (text, raw, "ruye1 b/rge; do x/t neve$t."),
            ("در دفتر دو خط نوشت.", "d/r d/ft/re1 do x/t neve$t", "d/r d/ft/r do x/t neve$t."),
            ("روی صفحه سه جمله بنویس.", "ruye1 s/fheye1 se jomle benevis", "ruye1 s/fhe; se jomle benevis."),
            ("در دفترچه سه نکته یادداشت کرد.", "d/r d/ft/rCeye1 se nokteye1 yadda$t k/rd",
             "d/r d/ft/rCe; se nokte yadda$t k/rd."),
            ("سه واژه ثبت کن.", "se vaZeye1 s/bt kon", "se vaZe s/bt kon."),
        ):
            with self.subTest(written=written):
                self.assertEqual(restore_spelling(written, source, preserve_pauses=True, counted_phrases=True),
                                 expected)

    def test_counted_object_respects_explicit_links_and_clause_limits(self):
        for text, raw in (
            ("روی برگهٔ دو خط نوشت.", "ruye1 b/rgeye1 do x/t neve$t"),
            ("روی برگه دو خط، نوشت.", "ruye1 b/rgeye1 do x/t neve$t"),
            ("روی برگه دو نفر علامت زد.", "ruye1 b/rgeye1 do n/f/r @/lam/t z/d"),
            ("روی جلد دو کتاب نوشت.", "ruye1 jelde1 do ketab neve$t"),
            ("سه نکتهٔ یادداشت را خواند.", "se nokteye1 yadda$t ra xand"),
            ("سه خط یادداشت روی میز بود.", "se x/te1 yadda$t ruye1 miz bud"),
            ("روی برگه دو خط بود اما ننوشت.", "ruye1 b/rgeye1 do x/t bud @/mma n/neve$t"),
        ):
            with self.subTest(text=text):
                self.assertEqual(restore_spelling(text, raw, preserve_pauses=True, counted_phrases=True),
                                 restore_spelling(text, raw, preserve_pauses=True))

    def test_repetition_detection_distinguishes_spoken_loops_from_input_repeat(self):
        self.assertTrue(unexpected_repetition("توضیحِ وضعیت مرتع ثبت شد.", "tozihe væzʔihe væzʔihe mæɾtæʔ"))
        self.assertTrue(unexpected_repetition("آزمونِ الف و ب", "ʔɒzmuneʔe ʔɒzmuneʔe bi"))
        self.assertFalse(unexpected_repetition("صبر کن، صبر کن.", "sæbɾ kon sæbɾ kon"))
        self.assertFalse(unexpected_repetition("هفتصد و هفتصد", "hæftsæd o hæftsæd"))

    def test_adjacent_consonants_do_not_become_a_digraph(self):
        examples = (
            ("تسهیلاتشان رسید.", "t/shilate$an resid.", "t/s‌hilate$an resid."),
            ("تَسْهیلات رسید.", "t/sfhilat resid.", "t/s‌hilat resid."),
            ("بهرهٔ تسهیلات ثبت شد.", "b/hreye1t/shilat s/bt $od.", "b/hreye1t/s‌hilat s/bt $od."),
            ("آبگیر و گلخانه", "@abgir o golxane", "@abgir o golxane"),
            ("او شاید رفت.", "@u shay/d r/ft.", "@u shay/d r/ft."),
            ("رو به پیش‌خوان رفت.", "ru be pi$ khan r/ft.", "ru be pi$ khan r/ft."),
        )
        for text, decoded, expected in examples:
            with self.subTest(text=text):
                self.assertEqual(restore_spelling(text, decoded), expected)

    def test_zhe_survives_joined_phoneme_words(self):
        self.assertEqual(restore_spelling("مثالِ اکسیژن‌خواهی", "mesale1@oksi;en xahi"), "mesale1@oksiZen xahi")
        self.assertEqual(restore_spelling("ژاله؛", "Zale;"), "Zale;")

    def test_z_survives_joined_phoneme_words(self):
        self.assertEqual(restore_spelling("در زمینهٔ بازرسی هواپیما", "d/r z/mineye1ba;r/siye1h/vapeyma"),
                         "d/r z/mineye1bazr/siye1h/vapeyma")
        self.assertEqual(restore_spelling("بازرسی؛ آغاز شد", "ba;r/si; @aqaz $od"), "ba;r/si; @aqaz $od")

    def test_apply_explicit_vowels_per_occurrence(self):
        self.assertEqual(restore_spelling("او مَرد است و او مُرد.", "@u mord @/st o @u m/rd"),
                         "@u m/rd @/st o @u mord.")
        self.assertEqual(restore_spelling("جای گُل و گِل", "jaye1 gel o gol"), "jaye1 gol o gel")
        self.assertEqual(restore_spelling("اِشکال", "@/$kal"), "@e$kal")

    def test_explicit_shadda_recovers_gemination_without_doubling_it_twice(self):
        for phonemes in ("t/$/kor k/rd", "t/$/kkor k/rd"):
            self.assertEqual(restore_spelling("تَشَکُّر کرد.", phonemes), "t/$/kkor k/rd.")
        self.assertEqual(restore_spelling("جُزء را نوشت.", "joz ra neve$t"), "joz@ ra neve$t.")

    def test_recovery_replaces_only_the_corrupt_marked_word(self):
        text = "گفت برگهٔ تمرین رسید."
        original = "goft b/reye1 t/mrin resid"
        alternate = "gof b/rgeye1 t/mrin resid"
        indices = unmatched_marked_words(text, original)
        self.assertEqual(indices, [1])
        self.assertEqual(recover_marked_words(text, original, alternate, indices), "goft b/rgeye1 t/mrin resid")

    def test_half_space_joins_do_not_create_ezafe(self):
        self.assertEqual(restore_spelling("پشت‌بام خیس بود.", "po$te1 bam xis bud"), "po$t bam xis bud.")

    def test_long_vowels_and_literal_consonants_before_ezafe(self):
        examples = (
            ("دُکّان تعطیل شد.", "dokk/n t/@til $od", "dokkan t/@til $od."),
            ("پرتوِ صبح را دیدم.", "p/rtove1 sobh ra did/m", "p/rtoye1 sobh ra did/m."),
            ("پرتوِ صبح را دیدم.", "p/rtooye1 sobh ra did/m", "p/rtoye1 sobh ra did/m."),
            ("گاوِ همسایه برگشت.", "gave1 h/msaye b/rga$t", "gave1 h/msaye‌ b/rga$t."),
            ("او خاک را کَند.", "@u xak ra k/n/d", "@u xak ra k/nd."),
            ("باید خاک را کَند.", "bay/d xak ra k/n/d", "bay/d xak ra k/n/d."),
            ("آن‌طرفِ میدان بایست.", "ant/r/fe1 meydan bayest", "ant/r/fe1 meydan bayist."),
            ("بایست این کار را می‌کرد.", "bayest @in kar ra mik/rd", "bayest @in kar ra mik/rd."),
            ("هنوز نرسید؛ دوباره صبر کرد.", "h/nuz n/r/sid dob/re s/br k/rd",
             "h/nuz n/resid; dob/re s/br k/rd."),
            ("دیر می‌رسیدند.", "dir mir/sid/nd", "dir miresid/nd."),
        )
        for text, raw, expected in examples:
            with self.subTest(text=text):
                self.assertEqual(restore_spelling(text, raw, preserve_pauses=True), expected)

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

    def test_motion_verb_and_sweeping_homograph(self):
        cases = (
            ("خودم رفتم و باهاش حرف زدم.", "xod/m roft/m v/ bah/$ h/rf z/d/m",
             "xod/m r/ft/m v/ bah/$ h/rf z/d/m."),
            ("هنوز نرفتم، صبر کن.", "h/nuz n/roft/m s/br kon", "h/nuz n/r/ft/m, s/br kon."),
            ("نمی‌رفتم.", "nemiroft/m", "nemir/ft/m."),
            ("حیاط را رفتم.", "h/yat ra roft/m", "h/yat ra roft/m."),
            ("رُفت و روب", "roft v/ rub", "roft v/ rub"),
            ("رفت و رو", "roft v/ ru", "roft v/ ru"),
            ("روفتن", "ruft/n", "ruft/n"),
            ("پیشرفتم", "pi$r/ft/m", "pi$r/ft/m"),
        )
        for text, raw, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(restore_spelling(text, raw, preserve_pauses=True), expected)

    def test_motion_reading_survives_an_inserted_preposition(self):
        text = "با عجله رفتم و بعد اومدم سمتت."
        raw = "ba @/j/le roft/m v/ b/@d @/z @um/d/m sem/t/t"
        self.assertEqual(restore_spelling(text, raw), "ba @/j/le r/ft/m v/ b/@d @um/d/m sem/t/t.")
        text = "بعد از اومدنم دیدم."
        raw = "b/@d @/z @um/d/n/m did/m"
        self.assertEqual(restore_spelling(text, raw), raw + ".")

    def test_after_then_does_not_invent_a_preposition_before_soraq(self):
        raw = "v/ b/@d @/z soraqe1 kar/$ r/ft"
        self.assertEqual(restore_spelling("و بعد سراغ کارش رفت.", raw), "v/ b/@d soraqe1 kar/$ r/ft.")
        self.assertEqual(restore_spelling("بعد از سراغ گرفتن رفت.", "b/@d @/z soraq gereft/n r/ft"),
                         "b/@d @/z soraq gereft/n r/ft.")

    def test_converter_has_the_active_participle_vowel_in_device_context(self):
        self.assertEqual(restore_spelling("دو سوی مبدل", "do suye1 mob/dd/l"), "do suye1 mob/ddel")
        self.assertEqual(restore_spelling("مبدل حرارتی", "mob/dd/le1 h/r/r/ti"), "mob/ddele1 h/r/r/ti")
        self.assertEqual(restore_spelling("به بخار مبدل شد.", "be boxar mob/dd/l $od"), "be boxar mob/dd/l $od.")

    def test_open_and_closed_are_predicates_before_a_conjunction(self):
        raw = "d/re1 xaneye1 h/msayeye1 baz bud v/ z/ng @/z kar @oftade bud"
        self.assertEqual(restore_spelling("درِ خانهٔ همسایه باز بود و زنگ از کار افتاده بود.", raw),
                         "d/re1 xaneye1 h/msaye‌ baz bud v/ z/ng @/z kar @oftade bud.")
        self.assertEqual(restore_spelling("درِ باز را بست.", "d/re1 baz ra b/st"), "d/re1 baz ra b/st.")

    def test_location_does_not_take_ezafe_before_a_first_person_verb(self):
        self.assertEqual(restore_spelling("کنار پل برگشتم پیشش.", "kenareye1 pole1 b/rg/$t/m pishe$"),
                         "kenare1 pol b/rg/$t/m pishe$.")
        self.assertEqual(restore_spelling("نظر مردم عوض شد.", "n/z/re1 m/rdom @/v/z $od"),
                         "n/z/re1 m/rdom @/v/z $od.")
        self.assertEqual(restore_spelling("توی ایستگاه برگشتم پیشش.", "tuye @istgahe1 b/rg/$t/m pishe$"),
                         "tuye @istgah b/rg/$t/m pishe$.")

    def test_unmatched_stem_and_split_are_left_intact(self):
        self.assertEqual(restore_spelling("دِل", "delb/r"), "delb/r")
        self.assertEqual(restore_spelling("دِل پرنده", "del o p/r/nde"), "del o p/r/nde")

    def test_mixed_half_space_splits_keep_marks_aligned(self):
        written = "نیم‌ساعت لَک‌لَک رسید.".split()
        raw = "nim sa@/t l/kl/k resid".split()
        self.assertEqual(align_written_words(written, raw), ("نیم", "ساعت", "لَک‌لَک", "رسید."))
        self.assertEqual(restore_spelling("نیم‌ساعت لَک‌لَک رسید.", "nim sa@/t loklek resid"),
                         "nim sa@/t l/kl/k resid.")

    def test_clause_endings_and_explicit_ezafe_are_distinct(self):
        self.assertEqual(restore_spelling("گربه رسید.", "gorbeye1 resid"), "gorbe resid.")
        self.assertEqual(restore_spelling("گربهٔ همسایه رسید.", "gorbeye1 h/msaye resid"),
                         "gorbeye1 h/msaye‌ resid.")
        self.assertEqual(restore_spelling("پرندهٔ زخمی رسید.", "p/r/ndeye1 z/xmi resid"),
                         "p/r/ndeye1 z/xmi resid.")
        self.assertEqual(restore_spelling("آبیِ دریا", "@abiye d/rya"), "@abiye1 d/rya")
        self.assertEqual(restore_spelling("پرتوِ صبح", "p/rto sobh"), "p/rtoye1 sobh")

    def test_color_predicate_does_not_override_the_other_reading(self):
        self.assertEqual(restore_spelling("دیوار کرم بود.", "divare1 k/r/m bud"), "divar kerem bud.")
        self.assertEqual(restore_spelling("تو ظرف کرم بود.", "to z/rf kerm bud"), "to z/rf kerm bud.")
        self.assertEqual(restore_spelling("پارچهٔ سبز بود.", "parceye1 s/bz bud"), "parceye1 s/bz bud.")
        self.assertEqual(restore_spelling("پارچهٔ کِرِم بود.", "parceye1 kerer/m bud"), "parceye1 kerem bud.")
        self.assertEqual(restore_spelling("رنگِ کَرَم", "r/nge1 kerem"), "r/nge1 k/r/m")

    def test_question_marker_is_not_a_glottal_stop(self):
        self.assertEqual(restore_spelling("«رسید؟!»", "resid@!"), "resid؟!")
        self.assertEqual(restore_spelling("جزء؟", "joz@@"), "joz@@؟")

    def test_predictor_receives_stable_terminal_marks(self):
        self.assertEqual(pronunciation_prompt("واقعاً!؟"), "واقعاً؟")
        self.assertEqual(pronunciation_prompt("باشه …"), "باشه")

    def test_compound_predicates_do_not_create_ezafe(self):
        self.assertEqual(restore_spelling("شیرِ جنگل تشنه است.", "$ire1 j/ng/le1 te$ne @/st"),
                         "$ire1 j/ng/l te$ne @/st.")
        self.assertEqual(restore_spelling("روی میز گذاشته بودند.", "ruye1 mize1 goza$te bud/nd"),
                         "ruye1 miz goza$te bud/nd.")

    def test_locative_predicate_preserves_only_the_written_links(self):
        self.assertEqual(
            restore_spelling("ترانسِ جریان نزدیک رله است.", "teranse1 j/ryane1 n/zdike1 r/le @/st"),
            "teranse1 j/ryan n/zdike1 r/le @/st.",
        )
        self.assertEqual(
            restore_spelling("خانهٔ کنارِ رود روشن است.", "xaneye1 kenare1 rud ro$/n @/st"),
            "xaneye1 kenare1 rud ro$/n @/st.",
        )
        self.assertEqual(restore_spelling("امروز بازار شلوغ بود.", "@emruz bazare1 $oluq bud"),
                         "@emruz bazar $oluq bud.")

    def test_lexical_repair_preserves_consonants_vowels_and_one_ezafe(self):
        examples = (
            ("گزارش را بخوان.", "go/re$ ra bexan", "gozare$ ra bexan."),
            ("تدارکات باشگاه", "t/darkate1 ba$gah", "t/darokate1 ba$gah"),
            ("دربارهٔ کتاب", "d/rbareyeye1 ketab", "d/rbareye1 ketab"),
            ("برای بررسی", "b/rayeye1 b/rresi", "b/raye1 b/rresi"),
            ("شروع برنامه", "$oruye1@ye b/rname", "$oru@e1 b/rname"),
        )
        for text, observed, expected in examples:
            with self.subTest(text=text):
                self.assertEqual(restore_spelling(text, observed), expected)

    def test_duration_of_a_comparative_follows_its_subject_without_ezafe(self):
        self.assertEqual(restore_spelling("قطار یک ساعت دیرتر رسید.",
                                          "q/tare1 yek sa@/t dirt/r resid"),
                         "q/tar yek sa@/t dirt/r resid.")
        self.assertEqual(restore_spelling("پرواز دو دقیقه زودتر رسید.",
                                          "p/rvaze1 do d/qiqe zudt/r resid"),
                         "p/rvaz do d/qiqe zudt/r resid.")

    def test_ezafe_in_bell_phrases_stops_at_the_end_of_the_subject(self):
        self.assertEqual(restore_spelling("زنگ تلفن بلند شد.", "z/ng telefon bol/nd $od", preserve_pauses=True),
                         "z/nge1 telefon bol/nd $od.")
        self.assertEqual(restore_spelling("زنگ در به صدا درآمد.", "z/ne1 d/r be seda d/ram/d"),
                         "z/nge1 d/r be seda d/ram/d.")
        self.assertEqual(restore_spelling("زنگ ساعت خوابم را پاره کرد.", "z/ng sa@/te xab/m ra pare k/rd",
                                          preserve_pauses=True), "z/nge1 sa@/t, xab/m ra pare k/rd.")
        self.assertEqual(restore_spelling("زنگ بلند شد.", "z/ng bol/nd $od"), "z/ng bol/nd $od.")
        self.assertEqual(restore_spelling("زنگ در تلفن همراه پخش شد.", "z/ng d/r telefon h/mrah p/x$ $od"),
                         "z/ng d/r telefon h/mrah p/x$ $od.")
        self.assertEqual(restore_spelling("زنگ ساعت هفت به صدا درآمد.", "z/ng sa@/t h/ft be seda d/ram/d"),
                         "z/ng sa@/t h/ft be seda d/ram/d.")

    def test_subject_boundary_preserves_gemination_and_explicit_ezafe(self):
        text = "معلم گزارشِ کلاس را نوشت."
        raw = "mo@/lleme1 gozare$e1 kelas ra neve$t"
        self.assertEqual(restore_spelling(text, raw, preserve_pauses=True), "mo@/llem, gozare$e1 kelas ra neve$t.")
        self.assertEqual(restore_spelling(text, raw), "mo@/llem gozare$e1 kelas ra neve$t.")
        self.assertEqual(restore_spelling("معلمِ کلاس را دیدم.", "mo@/lleme1 kelas ra did/m", preserve_pauses=True),
                         "mo@/lleme1 kelas ra did/m.")

    def test_spelled_sequence_has_one_pronunciation_per_atom(self):
        self.assertEqual(anchor_ipa("اِکس صفر دو نقطه اِم"), "ʔeks sefɾ do noɣte ʔem")
        self.assertEqual(anchor_ipa("میلی ثانیه"), "mili sɒnije")

    def test_pauses_are_kept_when_requested(self):
        text = "خب، بیا؛ همین‌جا."
        raw = "xob biya h/minja"
        self.assertEqual(restore_spelling(text, raw), "xob biya h/minja.")
        self.assertEqual(restore_spelling(text, raw, preserve_pauses=True), "xob, biya; h/minja.")
        self.assertEqual(restore_spelling(text, "xob، biya؛ h/minja", preserve_pauses=True),
                         "xob, biya; h/minja.")

    def test_ezafe_after_a_consonant_has_no_extra_glide(self):
        self.assertEqual(restore_spelling("کنار پنجره", "kenareye1 p/nj/re"), "kenare1 p/nj/re")
        self.assertEqual(restore_spelling("پشت در", "po$teye1 d/r"), "po$te1 d/r")
        self.assertEqual(restore_spelling("خانه همسایه", "xaneye1 h/msaye"), "xaneye1 h/msaye")


@unittest.skipUnless(os.environ.get("PERSIAN_TTS_ASSETS"), "requires the local Persian G2P assets")
class PersianPronunciationIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        torch.set_num_threads(4)
        cls.frontend = PersianFrontend(Path(os.environ["PERSIAN_TTS_ASSETS"]), "cpu")

    def test_counted_phrase_reaches_the_synthesizer_without_rewriting_text(self):
        self.addCleanup(setattr, self.frontend, "counted_phrases", self.frontend.counted_phrases)
        self.frontend.counted_phrases = True
        for text, phrase in (("روی برگه دو خط نوشت.", "ɾujebæɾɡe; do xæt neveʃt."),
                             ("روی صفحه چهار عدد نوشت.", "ɾujesæfhe; ʧæhɒɾ"),
                             ("روی برگهٔ دو نفر علامت زد.", "ɾujebæɾɡejedo næfæɾ")):
            with self.subTest(text=text):
                row = phonemize_for_delivery(self.frontend, text, preserve_pauses=True, register="verbatim")
                self.assertEqual(row["normalized"], text)
                self.assertIn(phrase, row["ipa"])

    def test_count_and_conjunction_cues_are_opt_in(self):
        text = "روی تخته سه خط نوشت و برگشت."
        self.addCleanup(setattr, self.frontend, "counted_phrases", self.frontend.counted_phrases)
        for enabled in (False, True):
            self.frontend.counted_phrases = enabled
            row = phonemize_for_delivery(self.frontend, text, preserve_pauses=True, register="colloquial")
            self.assertEqual(row["normalized"], text)
            self.assertIn("neveʃt o " if enabled else "neveʃt ʔo ", row["ipa"])
            self.assertEqual(bool(row.get("count_breaks")), enabled)

    def test_clear_delivery_keeps_ezafe_vowels_and_restores_word_boundaries(self):
        text = "موجب بی‌هویتی و مشکلات فرهنگی و اجتماعی خواهد شد."
        joined = phonemize_for_delivery(self.frontend, text, preserve_pauses=True, register="colloquial")
        clear = phonemize_for_delivery(self.frontend, text, preserve_pauses=True, register="colloquial-clear")
        self.assertIn("moʤebebihovijjæti", joined["ipa"])
        self.assertIn("moʤebe bihovijjæti", clear["ipa"])
        self.assertEqual(joined["ipa"].replace(" ", ""), clear["ipa"].replace(" ", ""))
        self.assertEqual(joined["ezafe_breaks"], [])
        self.assertIn(len("moʤebe"), clear["ezafe_breaks"])

    def test_signed_amount_subtraction_and_short_clock(self):
        examples = (
            ("مبلغ –۵۰۰ دلار است.", "منفی پانصد دلار", "mænfi pɒnsæd dolɒɾ"),
            ("حاصل ۲۰-۳-۲ را بخوان.", "بیست منهای سه منهای دو", "bist mænhɒje se mænhɒje do"),
            ("جلسه ساعت ۸:۵ شروع می‌شود.", "ساعت هشت و پنج دقیقه", "hæʃt"),
        )
        for text, spoken, phones in examples:
            with self.subTest(text=text):
                row = phonemize_for_delivery(self.frontend, text, preserve_pauses=True, register="verbatim")
                self.assertIn(spoken, row["normalized"])
                self.assertIn(phones, row["ipa"])

    def test_colloquial_home_keeps_its_vowel_with_a_clitic(self):
        row = phonemize_for_delivery(self.frontend, "من اون موقع خونه‌ام.",
                                     preserve_pauses=True, register="colloquial")
        self.assertRegex(row["ipa"], r"xune(?:ʔ)?æm")

    def test_isolated_persian_letter_gets_a_readable_name(self):
        row = phonemize_for_delivery(self.frontend, "ص.", preserve_pauses=True, register="colloquial")
        self.assertEqual(row["normalized"], "صاد.")
        self.assertEqual(row["ipa"], "sɒd.")

    def test_numeric_forms_keep_every_digit_and_sign(self):
        cases = (
            ("مقدار ۱٬۲۳۴۵ ثبت شد.", "یک دو سه چهار پنج", "jek do se ʧæhɒɾ pænʤ"),
            ("دما -5-2 درجه است.", "منفی پنج تا دو", "mænfi pænʤ tɒ do"),
            ("عدد ⅓ است.", "یک سوم", "jek sevvom"),
            ("جلسه ساعت ۲۵:۳۰:۰۰ است.", "بیست و پنج دونقطه سی دونقطه صفر", "donoɣte si donoɣte"),
            ("کد 0xFF را ثبت کن.", "مبنای شانزده، اِف اِف", "ʃɒnzdæh, ʔef ʔef"),
        )
        for text, written, phones in cases:
            with self.subTest(text=text):
                row = phonemize_for_delivery(self.frontend, text, preserve_pauses=True, register="colloquial")
                self.assertIn(written, row["normalized"])
                self.assertIn(phones, row["ipa"])

    def test_linked_nouns_and_separate_subjects_on_synthesis_path(self):
        cases = (
            ("زنگ تلفن بلند شد.", "zænɡetelefon"),
            ("زنگ در به صدا درآمد.", "zænɡedæɾ"),
            ("معلم معیارنامهٔ نمره‌دهی را روی میز گذاشت و خودش رفت.", "moʔællem, meʔjɒɾnɒmejenomɾedæhi"),
            ("این معلم معیارنامه نمره دهی را روی میز گذاشت و خودش رفت.", "moʔællem, meʔjɒɾnɒmejenomɾedæhi"),
            ("مدیر برنامهٔ جلسه را تغییر داد.", "modiɾ, bæɾnɒmejeʤælæse"),
            ("معلم مدرسه برگهٔ نمره‌دهی را بررسی کرد.", "moʔællememædɾese, bæɾɡejenomɾedæhi"),
            ("معلمِ کلاس را دیدم.", "moʔællemekelɒs"),
            ("لباسِ آبیِ خواهرم کنار درِ ورودی بود.", "kenɒɾedæɾevoɾudi"),
            ("دیروز، پزشک پروندهٔ بیمار را روی میز گذاشت.", "pezeʃk, pæɾvændejebimɒɾ"),
        )
        for text, expected in cases:
            with self.subTest(text=text):
                row = phonemize_for_delivery(self.frontend, text, preserve_pauses=True, register="colloquial")
                self.assertIn(expected, row["ipa"])

    def test_reviewed_development_cases_on_synthesis_path(self):
        path = Path(__file__).resolve().parents[2] / "bench" / "persian_pronunciation.json"
        cases = json.loads(path.read_text(encoding="utf-8"))
        for case in cases:
            if case["split"] != "development":
                continue
            with self.subTest(text=case["text"]):
                row = phonemize_for_delivery(self.frontend, case["text"], preserve_pauses=True, register="colloquial")
                self.assertRegex(row["ipa"], re.compile(case["expect"]))

    def test_release_sentences_on_synthesis_path(self):
        path = Path(__file__).resolve().parents[2] / "bench" / "persian_release.json"
        for case in json.loads(path.read_text(encoding="utf-8")):
            with self.subTest(case=case["id"]):
                plan = utterances(SimpleNamespace(dialogue=None, text=case["text"], style="auto", intensity=.8))
                rows = [phonemize_for_delivery(self.frontend, piece, preserve_pauses=True, register="colloquial")
                        for piece, _, _ in plan]
                written = " ".join(row["normalized"] for row in rows)
                ipa = " ".join(row["ipa"] for row in rows)
                self.assertFalse(missing_sequence(case["expected"], written, normalized_words), written)
                self.assertFalse(missing_sequence(case.get("expected_ipa", ()), ipa, normalized_phones), ipa)

    def test_amounts_ids_and_time_keep_values_in_less_common_formats(self):
        examples = (
            ("مبلغ €1 250.05 ثبت شد.", "هزار و دویست و پنجاه ممیز صفر پنج یورو"),
            ("در فاکتور CHF 1’250.05 نوشته شد.", "هزار و دویست و پنجاه ممیز صفر پنج فرانک سوئیس"),
            ("مبلغ −€۱ ۰۵۰٫۰۰ ثبت شد.", "منفی هزار و پنجاه ممیز صفر صفر یورو"),
            ("عدد اعشاری ۲,۵ را بخوان.", "دو ممیز پنج"),
            ("عدد اعشاری منفی −۰,۰۵ است.", "منفی صفر ممیز صفر پنج"),
            ("مبلغ €12,340 ثبت شد.", "دوازده هزار و سیصد و چهل یورو"),
            ("کد پیگیری: ۱۲۳۴۵۶ را بخوان.", "یک دو سه چهار پنج شش"),
            ("رمز ورود：۰۰۴-۲۹ را بخوان.", "صفر صفر چهار دو نُه"),
            ("شمارهٔ ملی: 012-345678-9 را بخوان.", "صفر یک دو سه چهار پنج شش هفت هشت نُه"),
            ("شمارهٔ پروندهٔ ۱۲۳۴۵ و شمارهٔ فاکتورِ ۰۰۷‑۹ را بخوان.",
             "یک دو سه چهار پنج و شماره فاکتور صفر صفر هفت نه"),
            ("مدت آزمایش بر حسب دقیقه و ثانیه 01:30 ثبت شد.", "یک دقیقه و سی ثانیه"),
            ("نسبت 01:30 ثبت شد.", "یک به سی"),
            ("نسبت: 01:30 ثبت شد.", "یک به سی"),
            ("ساعت 7:30 PM است.", "ساعت هفت و سی دقیقه بعد از ظهر"),
            ("زمان قطع ثبت 12:00 AM است.", "ساعت دوازده نیمه‌شب"),
            ("زمان شروع 12:10 AM است.", "ساعت دوازده و ده دقیقه بامداد"),
            ("زمان تحویل 12:00 PM است.", "ساعت دوازده ظهر"),
            ("تاریخ میلادی 28/11/2026 است.", "ماه یازدهم، روز بیست و هشتم"),
            ("تاریخ به ترتیب ماه، روز، سال 11/28/2026 است.", "ماه یازدهم، روز بیست و هشتم، سال دو هزار و بیست و شش"),
            ("تاریخ به ترتیب روز، ماه، سال 05/06/2026 است.", "روز پنجم، ماه ششم، سال دو هزار و بیست و شش"),
            ("تاریخ 05/06/2026 را از روی برگه بخوان.", "پنج خط مورب شش خط مورب"),
            ("فشار ۱۲۰ mmHg و جرم ۵ ug ثبت شد.", "صد و بیست میلی متر جیوه و جرم پنج میکرو گرم"),
        )
        for text, expected in examples:
            with self.subTest(text=text):
                row = phonemize_for_delivery(self.frontend, text, preserve_pauses=True, register="colloquial")
                self.assertIn(normalized_words(expected), normalized_words(row["normalized"]))

    def test_mixed_latin_fallback_preserves_word_boundaries(self):
        for text, expected in (
            ("نام André و François را بخوان.", "اِی اِن دی آر ای و اِف آر اِی اِن سی اُ آی اِس"),
            ("نشانی https://مثال.ایران/صفحه را بخوان.", "مثال نقطه ایران خط مورب صفحه"),
        ):
            with self.subTest(text=text):
                row = phonemize_for_delivery(self.frontend, text, preserve_pauses=True, register="colloquial")
                self.assertIn(expected, row["normalized"])

    def test_piecewise_expressions_and_floor_are_verbalized(self):
        for text, expected in (
            (r"فرمول $$\begin{cases}x & x>0\\0 & x\le0\end{cases}$$ را بخوان.",
             "حالت‌ها اِکس اگر اِکس بزرگ‌تر از صفر؛ صفر اگر اِکس کوچک‌تر یا مساوی صفر پایان حالت‌ها"),
            (r"فرمول $f(x)=\begin{cases}x & \text{if} x>0\\0 & \text{otherwise}\end{cases}$ را بخوان.",
             "صفر در غیر این صورت پایان حالت‌ها"),
            (r"عبارت $\left\lfloor x\right\rfloor$ را بخوان.", "کفِ اِکس پایان کف"),
        ):
            with self.subTest(text=text):
                row = phonemize_for_delivery(self.frontend, text, preserve_pauses=True, register="colloquial")
                self.assertIn(expected, row["normalized"])

    def test_radical_marker_supplies_ezafe_before_a_number(self):
        for text, expected in (("جواب جذر ۹ را حساب کن.", "ʤæzɾe noh"),
                               ("حاصل جذرِ ۲۵ را بنویس.", "ʤæzɾe bist o pænʤ")):
            with self.subTest(text=text):
                row = phonemize_for_delivery(self.frontend, text, preserve_pauses=True, register="colloquial")
                self.assertIn(expected, row["ipa"])

    def test_repeated_specialty_fragments_use_the_reviewed_phones_once(self):
        examples = (
            ("این نام — A/B testing — در حاشیهٔ یادداشت بازبینی شد.", "ʔɒzmune ʔej bi"),
            ("ردیفِ «initial value problem» مقدار −٥٦٫۱۲ را نشان می‌داد.", "mæsʔæleje meɣdɒɾe ʔævvælije"),
            ("عنوانِ قدیمی (sculptural volume) در ویرایش جدید کوتاه شد.", "hæʤme moʤæssæme"),
            ("در ۱۴۰۵/۰۷/۱۶ توضیحِ «rangeland condition» به گزارش افزوده شد.", "væzʔijjæte mæɾtæʔ"),
            ("در جلسه توضیح دادند که «rangeland condition» در انتهای دفتر ثبت شده است.", "væzʔijjæte mæɾtæʔ"),
        )
        for text, expected in examples:
            with self.subTest(text=text):
                row = phonemize_for_delivery(self.frontend, text, preserve_pauses=True, register="colloquial")
                self.assertEqual(row["ipa"].count(expected), 1)
                self.assertFalse(unexpected_repetition(row["normalized"], row["ipa"]))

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

    def test_reviewed_context_cases_use_complete_phone_sequences(self):
        path = Path(__file__).resolve().parents[2] / "bench" / "persian_context.json"
        cases = json.loads(path.read_text(encoding="utf-8"))
        for case in cases:
            if case.get("split") == "contrast":
                continue
            with self.subTest(text=case["text"]):
                result = assess_case(self.frontend, case, "colloquial")
                self.assertEqual(result["phone_edits"], 0, result["ipa"])
                self.assertTrue(result["punctuation_match"])
                self.assertIsNot(result["style_match"], False)

    def test_structured_text_semantics_and_pronounced_spans(self):
        examples = [
            ("نسبت ۲:۰۳ بود.", "نسبت دو به سه بود.", "do be se"),
            ("ضریب ۳/۸ را بنویس.", "ضریب سه هشتم را بنویس.", "se hæʃtom"),
            ("کسر -1/2 را حساب کن.", "کسر منفی یک دوم را حساب کن.", "mænfi jek dovvom"),
            ("کسر −۱/۲ را حساب کن.", "کسر منفی یک دوم را حساب کن.", "mænfi jek dovvom"),
            ("کسر +½ را بخوان.", "کسر مثبت یک دوم را بخوان.", "mosbæt jek dovvom"),
            ("کسر ۱/-۲ را بخوان.", "کسر یک تقسیم بر منفی دو را بخوان.", "jek tæɣsim bæɾ mænfi do"),
            ("زمان ۲۷:۴۵:۰۸ بود.", "زمان بیست و هفت ساعت و چهل و پنج دقیقه و هشت ثانیه بود.",
             "bist o hæft sɒʔæt o ʧehel o pænʤ dæɣiɣe o hæʃt sɒnije"),
            ("کد ورود ۰۰۷۵ بود.", "کد ورود صفر صفر هفت پنج بود.", "sefɾ sefɾ hæft pænʤ"),
            ("حجم ۴GB است.", "حجم چهار گیگا بایت است.", "ʧæhɒɾ ɡiɡɒ bɒjt"),
            ("توان 3e-4 است.", "توان سه ضرب در ده به توان منفی چهار است.", "se zæɾb dæɾ dæh be tævɒn mænfi ʧæhɒɾ"),
            ("نسخهٔ Python 3.12 را نصب کن.", "نسخهٔ پایتون سه نقطه دوازده را نصب کن.", "pɒjton se noɣte dævɒzdæh"),
            ("نمودار ۳، صفحهٔ ۲۷ را بررسی کن.", "نمودار سه، صفحهٔ بیست و هفت را بررسی کن.",
             "se, sæfheje bist o hæft"),
        ]
        for text, normalized, phones in examples:
            with self.subTest(text=text):
                row = phonemize_for_delivery(self.frontend, text, preserve_pauses=True, register="colloquial")
                self.assertEqual(row["normalized"], normalized)
                self.assertIn(phones, row["ipa"])
                self.assertGreater(row["structured_spans"], 0)

    def test_persian_clock_abbreviations_match_their_latin_equivalents(self):
        for pair, expected in (
            (("پایان وقت ساعت ۱۲:۳۰ ب.ظ است.", "پایان وقت ساعت ۱۲:۳۰ PM است."), "سی دقیقه ظهر"),
            (("قرار ساعت ۸:۱۵ ق.ظ است.", "قرار ساعت ۸:۱۵ AM است."), "پانزده دقیقه قبل از ظهر"),
        ):
            with self.subTest(text=pair[0]):
                written, latin = [phonemize_for_delivery(self.frontend, text, preserve_pauses=True, register="verbatim")
                                  for text in pair]
                self.assertIn(expected, written["normalized"])
                self.assertIn("zohɾ", written["ipa"])
                self.assertEqual((written["normalized"], written["ipa"]), (latin["normalized"], latin["ipa"]))

    def test_mehr_is_read_as_a_month_only_in_a_calendar_date(self):
        for text, expected in (("امروز ۱۵ مهر ۱۴۰۳ است.", "mehɾ"),
                               ("جلسه در 01 مهر 1404 برگزار شد.", "mehɾ"),
                               ("مُهر را روی برگه زد.", "mohɾ")):
            with self.subTest(text=text):
                row = phonemize_for_delivery(self.frontend, text, preserve_pauses=True, register="verbatim")
                self.assertIn(expected, row["ipa"])

    def test_localized_version_separators_preserve_decimal_reading_in_prose(self):
        for text, expected in (("نسخهٔ ۱٫۲ منتشر شد.", "یک نقطه دو"),
                               ("نسخهٔ ۱٫۲٫۳ منتشر شد.", "یک نقطه دو نقطه سه"),
                               ("عدد ۱٫۲ ثبت شد.", "یک ممیز دو")):
            with self.subTest(text=text):
                row = phonemize_for_delivery(self.frontend, text, preserve_pauses=True, register="verbatim")
                self.assertIn(expected, row["normalized"])

    def test_technical_notation_is_spoken_in_source_order(self):
        cases = [
            (r"این مقدار $\int_{۲}^{۴} x^2\,dx$ بود.",
             "انتگرال از دو تا چهار اِکس به توان دو دی اِکس",
             "ʔenteɡɾɒl ʔæz do tɒ ʧæhɒɾ ʔeks be tævɒn do di ʔeks"),
            (r"بخوان \(\sqrt[۳]{۸}\) چند می‌شود؟",
             "ریشهٔ مرتبهٔ سه از هشت", "ɾiʃeje moɾtæbeje se ʔæz hæʃt"),
            (r"حاصل $\sqrt{25}$ را بخوان.", "جذرِ بیست و پنج", "ʤæzɾe bist o pænʤ"),
            (r"حاصل $\sqrt{2+7}$ را بخوان.", "جذرِ دو به علاوه هفت پایان جذر", "ʤæzɾe do"),
            ("فرمول d²y/dx² را بخوان.", "مشتق مرتبهٔ دو وای نسبت به اِکس",
             "moʃtæɣ moɾtæbeje do vɒj nesbæt be ʔeks"),
            ("شتاب a=۹٫۸ m/s² ثبت شد.", "اِی مساوی نه ممیز هشت متر بر مجذور ثانیه",
             "ʔej mosɒvi noh momæjjez hæʃt metɾ bæɾ mæʤzuɾ sɒnije"),
            ("دربارهٔ ۵ kg·m/s² صحبت کن.", "پنج کیلو گرم ضرب در متر بر مجذور ثانیه",
             "pænʤ kilu ɡæɾm zæɾb dæɾ metɾ bæɾ mæʤzuɾ sɒnije"),
            ("واکنش H₂ + Cl₂ → 2HCl را بخوان.",
             "هیدروژن دو به علاوه کلر دو تبدیل می‌شود به دو هیدروژن کلر",
             "hidɾoʒen do be ʔælɒve koloɾ do tæbdil miʃævæd be do hidɾoʒen koloɾ"),
            ("بار یون Fe³⁺ مثبت است.", "آهن با بار سه مثبت", "ʔɒhæn bɒ bɒɾ se mosbæt"),
            ("در C++ و C#:", "سی پلاس پلاس و سی شارپ", "si pelɒs pelɒs"),
            ("شرط `x != ۲ && y == ۳` را بررسی کن.",
             "اِکس مساوی نیست با دو و منطقی وای آزمون برابری سه",
             "ʔeks mosɒvi nist bɒ do o mænteɣi vɒj ʔɒzmune bæɾɒbæɾi se"),
        ]
        for text, phrase, phones in cases:
            with self.subTest(text=text):
                row = phonemize_for_delivery(self.frontend, text, preserve_pauses=True, register="colloquial")
                self.assertIn(phrase, row["normalized"])
                self.assertIn(phones, row["ipa"])
                self.assertGreater(row["structured_spans"], 0)

    def test_context_disambiguates_compact_numbers_and_letter_suffixes(self):
        cases = [
            ("صفحه‌های ۲-۸ را بخوان.", "دو تا هشت"),
            ("حاصل عبارت ۲-۸ را بخوان.", "دو منهای هشت"),
            ("تاریخ ۱۴۰۳-۰۸-۰۱ را بنویس.", "ماه هشتم، روز یکم"),
            ("در فرمت H2 ذخیره شد.", "اِچ دو"),
            ("فرمول شیمیایی H2 را بنویس.", "هیدروژن دو"),
            ("محاسبه کن $4/2$ را.", "چهار تقسیم بر دو"),
            ("فرمول $4x^2+3m$ را بخوان.", "چهار اِکس به توان دو به علاوه سه اِم"),
            ("نسبت ۴/۲ را بنویس.", "چهار دوم"),
        ]
        for text, phrase in cases:
            with self.subTest(text=text):
                self.assertIn(phrase, self.frontend.normalize(text))

    def test_computing_words_and_tokens_on_synthesis_path(self):
        cases = [
            ("خطای `TypeError: cannot read properties of undefined` ثبت شد.",
             "تایپ اِرور دونقطه کَنات رید پراپِرتیز آو آندِفایند",
             "tɒjp ʔeɾoɾ donoɣte kænɒt ɾid pɾopæɾtiz ʔɒv ʔɒndefɒjnd"),
            ("تابع `userProfile.getDisplayName()` را بخوان.",
             "یوزِر پروفایل نقطه گِت دیسپلی نِیم پرانتز باز پرانتز بسته",
             "juzeɾ pɾofɒjl noɣte ɡet displej nejm"),
            ("دستور `git checkout --sort-by=2.5 ./src/app.py` را بخوان.",
             "دو خط تیره سورت خط تیره بای علامت مساوی دو ممیز پنج نقطه خط مورب",
             "do xætetiɾe soɾt xætetiɾe bɒj ʔælɒmæt mosɒvi do momæjjez pænʤ"),
            ("نشانی IPv6 [2001:db8::10]:443 را بازگو کن.",
             "دو صفر صفر یک دونقطه دی بی هشت دو دونقطه یک صفر، درگاه",
             "do sefɾ sefɾ jek donoɣte di bi hæʃt do donoɣte jek sefɾ, dæɾɡɒhe"),
            ("عدد `0x0A + 0b1011 + 1.25e-3` در کد است.",
             "مبنای شانزده، صفر اِی به علاوه مبنای دو، یک صفر یک یک",
             "mæbnɒje ʃɒnzdæh, sefɾ ʔej be ʔælɒve mæbnɒje do, jek sefɾ jek jek"),
            ("بستهٔ @app/client@1.4.0-rc.2 نصب شد.",
             "اَت اَپ خط مورب کلایِنت، نسخهٔ یک نقطه چهار نقطه صفر خط تیره آر سی نقطه دو",
             "ʔæt ʔæp xætemoɾæb klɒjent, nosxeje jek noɣte ʧæhɒɾ noɣte sefɾ"),
        ]
        for text, phrase, phones in cases:
            with self.subTest(text=text):
                row = phonemize_for_delivery(self.frontend, text, preserve_pauses=True, register="colloquial")
                self.assertIn(phrase, row["normalized"])
                self.assertIn(phones, row["ipa"])

    def test_fenced_code_keeps_indentation_strings_and_language(self):
        text = ('بخوان.\n```python\nif ready:\n    print("سلام!")\n'
                '    value = 8 // 2\n```\nپایان.')
        parts = list(synthesis_pieces(text, split_prose=True))
        self.assertEqual(len(parts), 5)
        first, literal, operator = [
            phonemize_for_delivery(self.frontend, part, preserve_pauses=True, register="colloquial")
            for part in parts[1:4]
        ]
        self.assertEqual(first["normalized"], "ایف رِدی دونقطه")
        self.assertIn("تورفتگی چهار فاصله، پرینت پرانتز باز نقل قول دوتایی باز سلام علامت تعجب",
                      literal["normalized"])
        self.assertIn("sælɒm ʔælɒmæt tæʔæʤob", literal["ipa"])
        self.assertIn("هشت تقسیم صحیح دو", operator["normalized"])
        javascript = self.frontend.normalize("```javascript\nvalue = 8 // note\n```")
        self.assertIn("هشت توضیح،", javascript)

    def test_explicit_code_precedes_date_quantity_and_url_rules(self):
        cases = [
            ("مقدار `2026-07-12` را در کد ببین.", "منهای صفر هفت منهای دوازده"),
            ("تاریخ 2026-07-12 را بنویس.", "ماه هفتم، روز دوازدهم"),
            ("در کد `2m + 4` آمده است.", "دو اِم به علاوه چهار"),
            ("شتاب 2 m/s² ثبت شد.", "دو متر بر مجذور ثانیه"),
            ("نشانی `https://example.org/a?v=1.2.3` را بخوان.", "علامت سؤال وی علامت مساوی یک نقطه دو نقطه سه"),
            ("در .NET و Node.js یک API ساختیم.", "دات نِت و نود جِی اِس"),
            ("فایل .env را بخوان.", "نقطه ای اِن وی"),
            ("فرمول شیمیایی H2O را بخوان.", "هیدروژن دو اکسیژن"),
        ]
        for text, phrase in cases:
            with self.subTest(text=text):
                self.assertIn(phrase, self.frontend.normalize(text))

    def test_semantic_punctuation_and_verb_spacing_on_synthesis_path(self):
        for text in ("باشه…", "بله…", "نه …", "باشه..."):
            self.assertTrue(phonemize_for_delivery(self.frontend, text, preserve_pauses=True,
                                                  register="colloquial")["ipa"].endswith("…"))
        left = "بیژن نمی‌داند کلید را کجا گذاشته است."
        right = left.replace("نمی‌داند", "نمی داند")
        for register in ("verbatim", "colloquial", "colloquial-clear"):
            a, b = [phonemize_for_delivery(self.frontend, text, preserve_pauses=True, register=register)["ipa"]
                    for text in (left, right)]
            self.assertEqual(a, b)
            self.assertIn("ʒ", b)

    def test_short_exclamation_recovers_without_losing_its_mark(self):
        row = phonemize_for_delivery(self.frontend, "خب!", preserve_pauses=True, register="colloquial")
        self.assertEqual(row["normalized"], "خب!")
        self.assertEqual(row["ipa"], "xob!")

    def test_repeated_prose_recovers_around_specialty_words_and_numbers(self):
        for text, snippets in (
            ("این نام — busbar — در حاشیهٔ یادداشت بازبینی شد.", ("ʔin nɒm —", "ʃine —", "bɒzbini")),
            ("در زمینهٔ نفت، این نام — PVT — در حاشیهٔ یادداشت بازبینی شد.", ("ʔin nɒm —", "pi vi ti —")),
            ("این نام — tide table — در حاشیهٔ یادداشت بازبینی شد.", ("ʤædvæle ʤæzɾ o mæd —",)),
            ("گوینده «expansion joint» را در آخرین بخش، هنگام مرورِ ۷۶ مثال، به کار برد.",
             ("dæɾze ʔenbesɒt", "hæftɒd o ʃeʃ", "be kɒɾ boɾd")),
            ("در جلسهٔ مرور پرونده، متخصص دربارهٔ «attributable risk» توضیح داد.",
             ("motexæsses", "xætæɾe montæsæb", "tozih dɒd")),
        ):
            with self.subTest(text=text):
                row = phonemize_for_delivery(self.frontend, text, preserve_pauses=True, register="colloquial")
                self.assertLessEqual(len(row["ipa"]), 2 * len(row["normalized"]))
                for snippet in snippets:
                    self.assertEqual(row["ipa"].count(snippet), 1, row["ipa"])

    def test_specialty_readings_reach_the_speech_model(self):
        examples = [
            ("در مخابرات، antenna-array ثبت شد.", "ʔɒɾɒjeje ʔɒnten"),
            ("دایرةالبروج را در درس نجوم خواند.", "dɒjeɾætolboɾuʤ"),
            ("در گزارش پزشکی، palpation ذکر شد.", "læmse bɒlini"),
            ("حق شفعه را در قرارداد شرح بده.", "hæɣɣe ʃofʔe"),
            ("در موسیقی legato را دوباره بخوان.", "leɡɒto"),
            ("برای نانوایی، ganache را خواند.", "ɡɒnɒʃ"),
        ]
        for text, ipa in examples:
            with self.subTest(text=text):
                row = phonemize_for_delivery(self.frontend, text, preserve_pauses=True, register="colloquial")
                self.assertIn(ipa, row["ipa"])
                self.assertGreater(row["structured_spans"], 0)

    def test_financial_amounts_and_identifiers_keep_their_values(self):
        for text, phrases in fixed_finance_cases():
            with self.subTest(text=text):
                row = phonemize_for_delivery(self.frontend, text, preserve_pauses=True, register="colloquial")
                remaining = row["normalized"].replace("نُه", "نه")
                for phrase in phrases:
                    _, found, remaining = remaining.partition(phrase)
                    self.assertTrue(found, row["normalized"])
                    if phones := anchor_ipa(phrase):
                        self.assertIn(phones, row["ipa"])

    def test_numeric_dates_and_units_keep_their_role(self):
        cases = [
            ("زمانِ گزارش UTC+03:30 بود.", "یو تی سی مثبت سه ساعت و سی دقیقه"),
            ("استاندارد EN 1992-1-1 درج شد.", "ای اِن هزار و نهصد و نود و دو خط تیره یک خط تیره یک"),
            ("مقدار ۵۰mg/100mL ثبت شد.", "پنجاه میلی گرم بر صد میلی لیتر"),
            ("مقدار −.075kg ثبت شد.", "منفی صفر ممیز صفر هفت پنج کیلو گرم"),
            ("عبارت $.5+1$ را بخوان.", "صفر ممیز پنج به علاوه یک"),
        ]
        for text, phrase in cases:
            with self.subTest(text=text):
                self.assertIn(phrase, self.frontend.normalize(text).replace("نُه", "نه"))

    def test_connective_between_structured_ranges_is_spoken_once(self):
        row = phonemize_for_delivery(self.frontend, "از ۵ تا ۷ صفحه بخوان.",
                                     preserve_pauses=True, register="colloquial")
        self.assertIn("pænʤ tɒ hæft", row["ipa"])
        self.assertNotIn("tɒ tɒ", row["ipa"])

    def test_ezafe_before_formula_does_not_repeat_the_clause(self):
        row = phonemize_for_delivery(self.frontend, "brand equity و محاسبهٔ 41−43 را بخوان.",
                                     preserve_pauses=True, register="colloquial")
        self.assertEqual(row["ipa"].count("mohɒsebeje"), 1)
        self.assertRegex(row["ipa"], r"mohɒsebeje ʧehel o jek mænhɒje ʧehel o se")


if __name__ == "__main__":
    unittest.main()
