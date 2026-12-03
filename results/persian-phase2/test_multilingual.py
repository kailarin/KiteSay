import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from audio_io import match_speech_level, speech_level
from multilingual import ForeignSpeech, VoiceRouter
from synthesize import shared_speaker_plan, split_long_piece, utterances


class MultilingualChecks(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.manifest = self.root / "voices.json"
        locales = "ar-JO el-GR en-US en-GB es-ES fr-FR hi-IN ja-JP ko-KR ur-PK ru-RU uk-UA zh-CN".split()
        self.manifest.write_text(json.dumps({locale: {} for locale in locales}), encoding="utf-8")
        self.router = VoiceRouter(self.manifest)

    def switches(self, text):
        return [(span.locale, span.text) for span in self.router.plan(text) if span.locale != "fa"]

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

    def test_code_and_urls_keep_literal_inline_tags(self):
        text = "کد `[[fr-FR:Bonjour]]` و آدرس https://example.com/hello را ثبت کن. بعد بگو hola."
        self.assertEqual(self.switches(text), [("es-ES", "hola")])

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

    def test_shared_speaker_rejects_an_unsupported_language(self):
        planned = [("[[fr-FR:bonjour]]", "neutral", .8)]
        with self.assertRaisesRegex(ValueError, "does not support fr-FR"):
            list(shared_speaker_plan(None, self.router, planned, None, {}))


if __name__ == "__main__":
    unittest.main()
