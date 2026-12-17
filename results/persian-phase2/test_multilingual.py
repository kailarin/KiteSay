import json
from concurrent.futures import Future
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from audio_io import match_speech_level, speech_level
from multilingual import ForeignSpeech, VoiceRouter, spoken_letter
from prosody import utterance_gaps
from synthesize import routed_turns, shared_speaker_plan, spoken_spans, split_long_piece, utterances
from synthesize_multilingual import language_parts


class MultilingualChecks(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.manifest = self.root / "voices.json"
        locales = "ar-JO el-GR en-US en-GB es-ES fr-FR hi-IN it-IT ja-JP ko-KR ur-PK ru-RU uk-UA zh-CN".split()
        self.manifest.write_text(json.dumps({locale: {} for locale in locales}), encoding="utf-8")
        self.router = VoiceRouter(self.manifest)

    def switches(self, text):
        return [(span.locale, span.text) for span in self.router.plan(text) if span.locale != "fa"]

    def test_spell_initialisms_before_specialty_expansion(self):
        cases = [
            ("در تابلو برق، CT نزدیک رله است و PT را نصب کردند.", "CTPT", "cee tee pee tee"),
            ("IR را در جدول سیاست خارجی نوشتند.", "IR", "eye are"),
        ]
        for text, _, _ in cases:
            self.assertEqual(self.switches(text), [])
        self.router = VoiceRouter(self.manifest, spell_initialisms=True)
        for text, letters, names in cases + [("C.T. و U.S.A.", "CTUSA", "cee tee you ess ay")]:
            self.assertEqual(self.switches(text), [("en-US", ch) for ch in letters])
            self.assertEqual([spoken_letter(*item) for item in self.switches(text)], names.split())
            spans = self.router.plan(text)
            self.assertTrue(all(a.end <= b.start for a, b in zip(spans, spans[1:])))
            for span in spans:
                self.assertEqual(text[span.start:span.end].rstrip("."), span.text.rstrip("."))

    def test_spelling_preserves_structured_notation_and_language_tags(self):
        literal = VoiceRouter(self.manifest, spell_initialisms=True)
        for text in ("نشانی https://EXAMPLE.com/CT", "`CT`", "حجم ۴ MB", "CT-12", "[[fr-FR:IR]]"):
            self.assertEqual(literal.plan(text), self.router.plan(text))

    def test_spelled_names_use_letter_dictionary_and_internal_boundaries(self):
        options = SimpleNamespace(preserve_pauses=True, register="verbatim", text_file=None)
        router = VoiceRouter(self.manifest, spell_initialisms=True)
        vocab = dict.fromkeys(" ˈIɑɹAɛfiOst")

        def plan(text):
            (_, row), = shared_speaker_plan(options, router, [(text, "neutral", .8)], None, vocab)
            return row

        for spelling in ("IR", "I.R"):
            row = plan(spelling)
            self.assertEqual(row["ipa"], "ˈI ɑɹ")
            self.assertEqual(row["letter_breaks"], [2])
        self.assertEqual(plan("ER")["letter_breaks"], [2])
        self.assertEqual(plan("AF")["ipa"], "ˈA ɛf")
        self.assertEqual(plan("IR ER")["letter_breaks"], [2, 6])
        for separate in ("CT", "EE", "IO", "AI", "II RR", "[[en-US:I]] [[en-US:R]]"):
            self.assertNotIn("letter_breaks", plan(separate))

    def test_native_script_does_not_conflict_with_notation(self):
        self.assertEqual(self.switches("به او گفتم θα τα πούμε αύριο و رفتم."),
                         [("el-GR", "θα τα πούμε αύριο")])
        self.assertEqual(self.switches("زاویه α + β را همراه pH و ۴ mg ثبت کن."), [])
        self.assertEqual(self.switches("او こんにちは و 내일 아침에 만나요 را تکرار کرد."),
                         [("ja-JP", "こんにちは"), ("ko-KR", "내일 아침에 만나요")])

    def test_person_names_and_short_shared_script_use_the_given_locale(self):
        self.assertEqual(self.switches("واژهٔ [[fr-FR:Jean]] را نشنیدم."), [("fr-FR", "Jean")])
        self.assertEqual(self.switches("مرحباً يا صديقي را بخوان."), [])
        self.assertEqual(self.switches("به عربی مرحباً يا صديقي را بخوان."),
                         [("ar-JO", "مرحباً يا صديقي")])
        self.assertEqual(self.switches("به اردو بہت خوب را دوباره بخوان."), [("ur-PK", "بہت خوب")])
        self.assertEqual(self.switches("از [[fa-IR:hello]] گذشت."), [])

    def test_common_words_split_english_from_a_foreign_insertion(self):
        self.assertEqual(self.switches("Say hello and merci."),
                         [("en-US", "Say hello and"), ("fr-FR", "merci")])
        self.assertEqual(self.switches("Hello, bonjour."), [("en-US", "Hello,"), ("fr-FR", "bonjour")])
        self.assertEqual(self.switches("Bonjour à tous, merci."), [("fr-FR", "Bonjour à tous, merci")])
        self.assertEqual(self.switches("[[fr-FR:Hello merci]]."), [("fr-FR", "Hello merci")])

    def test_language_hint_survives_opening_punctuation(self):
        examples = (
            ("به فرانسوی (Élodie) را صدا زد.", [("fr-FR", "Élodie")]),
            ("نام اسپانیایی [Guadalupe] را بلند بگو.", [("es-ES", "Guadalupe")]),
            ("به فرانسوی 'Élise' را بنویس.", [("fr-FR", "Élise")]),
            ("به عربی (سلام عليكم) را دو بار بگو.", [("ar-JO", "سلام عليكم")]),
            ("به فرانسوی — Jean را صدا زد.", [("fr-FR", "Jean")]),
            ("به فرانسوی گفت. (Michael منتظر بود.)", [("en-US", "Michael")]),
            ("به فرانسوی (Élodie) را صدا زد و بعد Michael را دید.",
             [("fr-FR", "Élodie"), ("en-US", "Michael")]),
        )
        for text, expected in examples:
            with self.subTest(text=text):
                self.assertEqual(self.switches(text), expected)

    def test_brackets_at_a_language_switch_are_not_sent_to_the_persian_frontend(self):
        for text, expected in (
            ("بعد (Robert) را صدا زد.", ["بعد", "Robert", "را صدا زد."]),
            ("دیروز [(Michael)] را دیدم.", ["دیروز", "Michael", "را دیدم."]),
            ("او (دیروز) رسید.", ["او (دیروز) رسید."]),
            ("او گفت ( [[en-GB:Z]] ).", ["او گفت", "Z", "."]),
        ):
            with self.subTest(text=text):
                planned = self.router.plan(text)
                self.assertEqual([written for _, written in spoken_spans(planned)], expected)

    def test_english_letter_and_selected_regional_voice(self):
        self.assertEqual(self.switches("حرف A را گفت. بعد [[en-GB:Z]] را گفت."),
                         [("en-US", "A"), ("en-GB", "Z")])
        with patch("multilingual.subprocess.Popen") as popen:
            worker = popen.return_value
            worker.stdout.readline.return_value = '{"error": "test voice"}'
            with ForeignSpeech(self.manifest, "python") as speech:
                for locale, voiced in (("en-US", "zee?"), ("en-GB", "zed?")):
                    with self.assertRaisesRegex(ValueError, "test voice"):
                        speech.render(locale, "Z?", .8)
                    self.assertEqual(json.loads(worker.stdin.write.call_args.args[0])["text"], voiced)

    def test_foreign_worker_is_terminated_when_the_response_times_out(self):
        with patch("multilingual.subprocess.Popen") as popen, patch("multilingual.FOREIGN_RESPONSE_TIMEOUT", 0):
            with ForeignSpeech(self.manifest, "python") as speech, patch.object(speech.reader, "submit", return_value=Future()):
                with self.assertRaisesRegex(ValueError, "timed out"):
                    speech.render("en-US", "Hello", 1.0)
            popen.return_value.kill.assert_called_once()

    def test_foreign_cache_spills_exact_samples_without_rendering_again(self):
        first = np.linspace(-0.2, 0.2, 100, dtype=np.float32)
        second = first[::-1].copy()
        render = Mock(side_effect=[first, second])
        with patch("multilingual.subprocess.Popen"), patch.object(ForeignSpeech, "_render", render):
            with ForeignSpeech(self.manifest, "python", cache_bytes=first.nbytes,
                               cache_directory=self.root) as speech:
                speech.render("fr-FR", "Bonjour", 1.0)
                speech.render("fr-FR", "Bonsoir", 1.0)
                self.assertEqual(speech._retained_bytes, first.nbytes)
                spill = list(self.root.glob(".foreign-segments-*/*.npy"))
                self.assertEqual(len(spill), 1)
                recovered = speech.render("fr-FR", "Bonsoir", 1.0)
                np.testing.assert_array_equal(recovered, second)
                self.assertEqual(recovered.dtype, second.dtype)
                self.assertEqual(render.call_count, 2)
        self.assertFalse(list(self.root.glob(".foreign-segments-*")))

    def test_foreign_cache_keeps_the_existing_least_recently_used_policy_on_disk(self):
        signal = np.linspace(-0.2, 0.2, 100, dtype=np.float32)
        with patch("multilingual.subprocess.Popen"), patch("multilingual.FOREIGN_CACHE_ENTRY_LIMIT", 2), \
                patch.object(ForeignSpeech, "_render", return_value=signal) as render:
            with ForeignSpeech(self.manifest, "python", cache_bytes=0, cache_directory=self.root) as speech:
                speech.render("fr-FR", "Bonjour", 1.0)
                speech.render("fr-FR", "Bonjour", 0.9)
                speech.render("fr-FR", "Bonjour", 1.0)
                speech.render("en-US", "Bonjour", 1.0)
                self.assertEqual(speech._retained_bytes, 0)
                self.assertEqual(len(list(self.root.glob(".foreign-segments-*/*.npy"))), 2)
                speech.render("fr-FR", "Bonjour", 1.0)
                self.assertEqual(render.call_count, 3)
                speech.render("fr-FR", "Bonjour", 0.9)
                self.assertEqual(render.call_count, 4)

    def test_foreign_cache_rejects_a_negative_budget_before_launching_the_worker(self):
        with patch("multilingual.subprocess.Popen") as popen:
            with self.assertRaisesRegex(ValueError, "budget cannot be negative"):
                ForeignSpeech(self.manifest, "python", cache_bytes=-1)
        popen.assert_not_called()

    def test_code_and_urls_keep_literal_inline_tags(self):
        text = "کد `[[fr-FR:Bonjour]]` و آدرس https://example.com/[[fr-FR:bonjour]] را ثبت کن. بعد بگو hola."
        self.assertEqual(self.switches(text), [("es-ES", "hola")])
        self.assertEqual(language_parts(text, "fa"), [(text, "fa")])

    def test_numbers_between_latin_words_stay_with_the_phrase(self):
        self.assertEqual(self.switches("گفت I have 2 apples and 3 bananas و برگشت."),
                         [("en-US", "I have 2 apples and 3 bananas")])
        self.assertEqual(self.switches("کد 0xFF را ثبت کن."), [])
        self.assertEqual(self.switches("جلسه ساعت ۷:۳۰ است."), [])
        self.assertEqual(self.switches("2 apples and 3 bananas."), [("en-US", "2 apples and 3 bananas")])
        self.assertEqual(self.switches("The result is 5."), [("en-US", "The result is 5")])
        self.assertEqual(self.switches("The U.S. is in North America."), [("en-US", "The U.S. is in North America")])
        self.assertEqual(self.switches("I have ۲ apples and ۳ bananas."), [("en-US", "I have ۲ apples and ۳ bananas")])
        self.assertEqual(self.switches("The result is ۱۲٫۵ meters."), [("en-US", "The result is ۱۲٫۵ meters")])
        self.assertEqual(spoken_letter("en-US", "۱۲٫۵"), "12.5")

    def test_script_boundary_exists_without_a_space(self):
        self.assertEqual(self.switches("گفتbonjourو خوشحال شد."), [("fr-FR", "bonjour")])
        self.assertEqual(self.switches("گفت你好و سوار شد."), [("zh-CN", "你好")])

    def test_speech_level_excludes_silence_and_limits_peaks(self):
        rate = 24000
        wave = np.zeros(rate, dtype=np.float32)
        wave[rate//2:3*rate//4] = .045
        wave[3*rate//4] = .95
        self.assertAlmostEqual(speech_level(wave, rate), .045)
        balanced = match_speech_level(wave * .3, rate, .052)
        self.assertAlmostEqual(speech_level(balanced, rate), .045 * .97 / .95, places=5)
        self.assertAlmostEqual(float(np.max(match_speech_level(wave, rate, .14))), .97, places=5)

    def test_long_text_and_file_keep_explicit_punctuation_inside_the_span(self):
        phrase = "[[fr-FR:Bonjour ! Comment allez-vous ?]]"
        source = self.root / "message.txt"
        source.write_text(f"او گفت {phrase} و ادامه داد. این پایان گزارش است.", encoding="utf-8-sig")
        options = SimpleNamespace(text=None, text_file=source, dialogue=None, foreign_voices=self.manifest,
                                  style="auto", intensity=.8)
        chunks = utterances(options)
        self.assertIn(phrase, chunks[0][0])
        self.assertEqual(self.switches(chunks[0][0]), [("fr-FR", "Bonjour ! Comment allez-vous ?")])
        self.assertTrue(any(phrase in p for p in split_long_piece(chunks[0][0], 45, foreign_tags=True)))

    def test_invalid_and_unavailable_locale_are_reported(self):
        for text, error in (("[[fr-fr:bonjour]]", "invalid inline locale"),
                            ("[[de-DE:Guten Tag]]", "foreign voice is unavailable"),
                            ("[[fr-FR:...]]", "needs readable text")):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, error):
                self.router.plan(text)

    def test_shared_speaker_combines_both_languages_before_synthesis(self):
        options = SimpleNamespace(preserve_pauses=True, register="verbatim", text_file=None)
        phones = dict.fromkeys("u goftzˈɛd?")
        planned = [("او گفت [[en-GB:Z]]؟", "neutral", .8)]
        row = dict(normalized="او گفت", ipa="u goft")
        with patch("synthesize.phonemize_plan", return_value=[(None, row)]):
            delivered = list(shared_speaker_plan(options, self.router, planned, None, phones))
        self.assertEqual(len(delivered), 1)
        self.assertEqual(delivered[0][1]["normalized"], "او گفت Z؟")
        self.assertRegex(delivered[0][1]["ipa"], r"^u goft zˈ?ɛd\?$")

    def test_shared_speaker_keeps_comma_on_a_language_boundary(self):
        options = SimpleNamespace(preserve_pauses=True, register="verbatim", text_file=None)
        for comma in (",", "،"):
            with self.subTest(comma=comma):
                plan = [(f"Hello{comma} بعد صبر کن.", "neutral", .8)]
                english = dict(normalized="Hello", ipa="həlˈO")
                persian = dict(normalized="بعد صبر کن.", ipa="bæʔd sæbɾ kon.")
                with patch("synthesize.english_rows", return_value=[english]), \
                        patch("synthesize.phonemize_plan", return_value=[(None, persian)]) as phonemize:
                    (_, delivered), = shared_speaker_plan(options, self.router, plan, None, {})
                self.assertEqual(phonemize.call_args.args[1][0][0], "بعد صبر کن.")
                self.assertEqual(delivered["normalized"], f"Hello{comma} بعد صبر کن.")
                self.assertEqual(delivered["ipa"], "həlˈO, bæʔd sæbɾ kon.")

    def test_foreign_complement_keeps_the_ezafe_at_the_language_boundary(self):
        for text, expected in (
            ("سارا گفت روی Save بزن.", "سارا گفت رویِ"),
            ("زیر [[en-US:Settings]] نوشته شده.", "زیرِ"),
            ("سارا گفت رویِ Save بزن.", "سارا گفت رویِ"),
            ("سارا گفت روی، بعد گفت Save.", "سارا گفت روی، بعد گفت"),
            ("فایل رو Open کن.", "فایل رو"),
        ):
            with self.subTest(text=text):
                parts = list(spoken_spans(self.router.plan(text)))
                self.assertEqual(parts[0][1], expected)

    def test_shared_speaker_preserves_quote_boundaries_after_normalization(self):
        options = SimpleNamespace(preserve_pauses=True, register="verbatim", text_file=None)
        for original in ("«آمدی؟»", "“آمدی؟”", '"آمدی؟"'):
            plan = [(original, "question", .8)]
            row = dict(normalized="آمدی؟", ipa="ɒmædi?")
            with patch("synthesize.phonemize_plan", return_value=[(None, row)]):
                (turn, delivered), = shared_speaker_plan(options, self.router, plan, None, {})
            self.assertEqual(delivered["normalized"], "آمدی؟")
            self.assertEqual(delivered["ipa"], row["ipa"])
            self.assertEqual(utterance_gaps(["پرسید", turn[0], "و رفت."]), [.105, .15])

    def test_shared_quote_does_not_add_gaps_inside_acoustic_chunks(self):
        options = SimpleNamespace(preserve_pauses=True, register="verbatim", text_file=None)
        rows = [(None, dict(normalized=text, ipa="a"*300)) for text in ("یک", "دو", "سه؟")]
        with patch("synthesize.phonemize_plan", return_value=rows):
            delivered = list(shared_speaker_plan(options, self.router, [("«یک دو سه؟»", "question", .8)], None, {}))
        self.assertEqual([turn[0] for turn, _ in delivered], ["«یک", "دو", "سه؟»"])
        self.assertEqual(utterance_gaps([turn[0] for turn, _ in delivered]), [None, None])

    def test_shared_speaker_rejects_an_unsupported_language(self):
        planned = [("[[fr-FR:bonjour]]", "neutral", .8)]
        with self.assertRaisesRegex(ValueError, "does not support fr-FR"):
            list(shared_speaker_plan(None, self.router, planned, None, {}))

    def test_bare_domain_comma_and_uppercase_prose(self):
        self.assertEqual(self.switches("به example.com برو."), [])
        self.assertEqual(self.switches("Ciao, come stai?"), [("it-IT", "Ciao, come stai")])
        self.assertEqual(self.switches("HELLO WORLD"), [("en-US", "HELLO WORLD")])

    def test_language_fallback_applies_to_the_affected_turn_only(self):
        turns = [("او گفت [[en-US:Hello]].", "neutral", .8), ("[[fr-FR:Bonjour]]!", "neutral", .8)]
        self.assertEqual([shared for _, _, shared in routed_turns(self.router, turns, True)], [True, False])
        with self.assertRaisesRegex(ValueError, "does not support fr-FR"):
            list(routed_turns(self.router, turns, True, require_shared=True))

    def test_document_splits_english_inside_language_tags(self):
        text = " ".join(["sun"] * 120)
        tag = f"[[en-US:{text}]]"
        chunks = list(split_long_piece(tag, 350, foreign_tags=True))
        self.assertEqual(" ".join(self.router.plan(chunk)[0].text for chunk in chunks), text)
        options = SimpleNamespace(preserve_pauses=True, register="verbatim", text_file=self.root / "document")
        plans = [(chunk, "neutral", .8) for chunk in chunks]
        with patch("synthesize.english_phonemizer", return_value=lambda token: ("a" * (7 * len(token.text)), None)):
            rows = list(shared_speaker_plan(options, self.router, plans, None, {"a": 1}))
        self.assertGreater(len(rows), len(chunks))
        self.assertTrue(all(len(row["ipa"]) <= 510 for _, row in rows))
        self.assertEqual(" ".join(row["normalized"] for _, row in rows), text)


if __name__ == "__main__":
    unittest.main()
