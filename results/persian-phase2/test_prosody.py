import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from audio_io import playback_gain, read_audio, write_sequence, write_wav
from learned_delivery import apply_accent, natural_targets, phrase_positions
from learned_timing import WordTimingPredictor, apply_timing, redistribute
from prepare import SR
from prosody import (
    CLAUSE_MARKS, PROFILES, am_word_breaks, change_pitch, delivery_profile, extend_clause_pauses, infer_style,
    join_utterances, kardam_endings, minimum_pauses, protect_short_vowels,
    split_sentences, stabilize_letter_timing, utterance_blocks, utterance_gaps,
)
from synthesize import (
    colloquial_pronunciation, colloquial_text, combine_shared_rows, count_vowel_boundaries,
    main, split_long_piece, utterances,
)


class ProsodyChecks(unittest.TestCase):
    def test_count_boundaries_follow_written_and_spoken_context(self):
        self.assertEqual(count_vowel_boundaries("سه خط", "se xæt"), [2])
        self.assertEqual(count_vowel_boundaries("سه شکل", "se ʃekl"), [2])
        self.assertEqual(count_vowel_boundaries("سه فصل", "se fæsl"), [2])
        for text, ipa in (("سخت", "sæxt"), ("سه، خط", "se, xæt"), ("سه نفر", "se næfæɾ"),
                          ("سه خط", "se xæt se xæt"), ("مدرسه خوب", "mædɾese xub")):
            self.assertEqual(count_vowel_boundaries(text, ipa), [])
        _, row = combine_shared_rows([dict(normalized="او", ipa="ʔu"),
                                      dict(normalized="سه خط", ipa="se xæt", count_breaks=[2])],
                                     "neutral", 0)
        self.assertEqual(row["count_breaks"], [4])

    def test_short_vowels_receive_at_most_one_frame(self):
        for dtype in (torch.int64, torch.float32):
            x = torch.tensor([8, 1, 2, 5, 3, 1], dtype=dtype)
            y = protect_short_vowels(x, [2, 3])
            self.assertEqual(y.tolist(), [8, 1, 3, 5, 3, 1])
            self.assertEqual(y.dtype, dtype)
            self.assertEqual(x[2], 2)
        self.assertEqual(protect_short_vowels(torch.tensor([3.75]), [0]).item(), 4)

    def test_letter_timing_preserves_length_and_outer_context(self):
        for dtype in (torch.float32, torch.int64):
            x = torch.tensor([11, 3, 4, 5, 2, 1, 9], dtype=dtype)
            y = stabilize_letter_timing(x, [2, 5])
            self.assertEqual(y.dtype, x.dtype)
            self.assertEqual(y[2], 1)
            self.assertEqual(y.sum(), x.sum())
            self.assertEqual(x[2], 4)
            self.assertEqual(y[0], x[0])
            self.assertTrue(torch.equal(y[4:], x[4:]))
            self.assertEqual(y[1], 4.5 if x.is_floating_point() else 4)
        x = torch.tensor([4., 3., .6, 3., 9.])
        torch.testing.assert_close(stabilize_letter_timing(x, [2]), x)

    def test_sentence_edges_preserve_gap_and_match_streamed_output(self):
        rng = np.random.default_rng(6)
        edge = np.tile(.001 * rng.normal(size=600), 8)
        voice = .07 * rng.normal(size=7200)
        audio = np.r_[edge, voice, edge].astype(np.float32)
        for count in (1, 2):
            items = [(audio, "neutral", "")] * count
            phrases = [(wave, style) for wave, style, _ in items]
            for delivery in ("dialogue", "narration"):
                original = join_utterances(phrases, delivery=delivery, quiet_tones=True)
                options = dict(delivery=delivery, quiet_tones=True, quiet_edges=True)
                cleaned = join_utterances(phrases, **options)
                blocks = list(utterance_blocks(iter(items), **options))
                np.testing.assert_array_equal(cleaned, np.concatenate(blocks))
                self.assertEqual(len(cleaned), len(original))
                self.assertLess(np.linalg.norm(cleaned[:600]), np.linalg.norm(original[:600]))
                if count > 1:
                    np.testing.assert_array_equal(blocks[1], 0.)
                    np.testing.assert_array_equal(original[len(blocks[0]):len(blocks[0])+len(blocks[1])], blocks[1])

    def test_quiet_treatment_runs_after_trimming_in_both_output_paths(self):
        time = np.arange(36000) / 24000
        wave = (.006 * np.sin(2 * np.pi * 6800 * time)).astype(np.float32)
        wave[:6000] = wave[-6000:] = 0
        for count in (1, 2):
            phrases = [(wave, "neutral")] * count
            original = join_utterances(phrases, delivery="dialogue")
            result = join_utterances(phrases, delivery="dialogue", quiet_tones=True)
            streamed = np.concatenate(list(utterance_blocks(
                [(audio, style, "") for audio, style in phrases], delivery="dialogue", quiet_tones=True)))
            np.testing.assert_array_equal(streamed, result)
            self.assertEqual(len(original), len(result))
            self.assertLess(np.linalg.norm(result), np.linalg.norm(original) * .3)

    def test_wav_sequence_matches_joined_pcm_and_keeps_output_after_error(self):
        with TemporaryDirectory() as folder:
            out = Path(folder) / "sequence.wav"
            reference = Path(folder) / "reference.wav"
            a = np.sin(np.arange(10000, dtype=np.float32) * .1)
            b = 1.2 * np.cos(np.arange(7000, dtype=np.float32) * .1)
            texts = ("پرسید", "«خوبی؟»")
            items = ((a, "neutral", texts[0]), (b, "question", texts[1]))
            combined = join_utterances([(audio, style) for audio, style, _ in items],
                                       delivery="narration", gaps=utterance_gaps(texts))
            expected = write_wav(reference, combined * playback_gain(combined), SR)
            size, peak, gain = write_sequence(out, utterance_blocks(iter(items), delivery="narration"), SR)
            self.assertEqual(size, len(combined))
            self.assertAlmostEqual(peak, float(np.max(np.abs(combined))))
            self.assertEqual(gain, playback_gain(combined))
            np.testing.assert_array_equal(read_audio(out, SR), expected)
            self.assertEqual(out.read_bytes(), reference.read_bytes())
            with self.assertRaisesRegex(ValueError, "finite"):
                write_sequence(out, iter((a, np.array([float("nan")]))), SR)
            self.assertEqual(out.read_bytes(), reference.read_bytes())

    def test_dotted_abbreviation_stays_in_the_sentence(self):
        self.assertEqual(split_sentences("The U.S. is in North America. بعد برگشت."),
                         ["The U.S. is in North America.", "بعد برگشت."])

    def test_am_word_breaks_only_mark_spaces_between_words(self):
        phones = "xodæm ʔin kæɾdæm, næɾæftæm ɾu ʔæm."
        self.assertEqual(am_word_breaks(phones), [6, 27])
        self.assertEqual(am_word_breaks("didæmeʃ væ kæɾdæm."), [])

    def test_kardam_endings_mark_the_vowel_before_the_person_suffix(self):
        phones = "kæɾdæm, nækæɾdæm væ mikæɾdæm."
        positions = kardam_endings(phones)
        self.assertEqual(positions, [5, 15, 27])
        self.assertTrue(all(phones[position - 1:position + 1] == "æm" for position in positions))
        self.assertEqual(kardam_endings("kæɾde ʔæm væ kæɾdæmeʃ"), [])

    def test_document_split_preserves_implicit_and_explicit_ezafe(self):
        prefix = "شرح مختصر " * 5
        for phrase in ("زنگ تلفن", "کتابِ من", "برگهٔ تمرین", "خانه‌ی همسایه"):
            with self.subTest(phrase=phrase):
                text = prefix + phrase + " در ادامهٔ متن آمده بود."
                limit = len(prefix) + phrase.index(" ")
                chunks = list(split_long_piece(text, limit))
                self.assertEqual(" ".join(chunks), text)
                self.assertEqual(sum(phrase in chunk for chunk in chunks), 1)

    def test_dots_in_clock_notation_do_not_split_the_sentence(self):
        source = "زمان تحویل ۷:۳۰ p.m. درج شد. جلسه پایان یافت."
        self.assertEqual(split_sentences(source), ["زمان تحویل ۷:۳۰ p.m. درج شد.", "جلسه پایان یافت."])
        self.assertEqual(split_sentences("زمان تحویل 7:30 p.m."), ["زمان تحویل 7:30 p.m."])
        pieces = list(split_long_piece(source, 20))
        self.assertEqual(sum("۷:۳۰ p.m. درج" in part for part in pieces), 1)

    def test_document_cut_does_not_separate_a_value_from_its_context(self):
        for pair in ("کد پیگیری: 123456", "در بخش رادیولوژی CT", "CT را در بخش رادیولوژی",
                     "رادیولوژی CT برق", "دقیقه و ثانیه 01:30", "نسبت: 2:40",
                     "نرخ بهره 25bp", "25bp در نرخ بهره", "چین ¥500", "¥500 در چین"):
            lead = "برای خواندن متن گزارش " * 14
            source = f"{lead}{pair} را بخوان."
            limit = len(lead) + pair.index(" ") + 4
            with self.subTest(pair=pair):
                pieces = list(split_long_piece(source, limit))
                self.assertEqual(" ".join(pieces), source)
                self.assertEqual(sum(pair in part for part in pieces), 1)

    def test_synthesis_does_not_overwrite_an_input_path(self):
        with TemporaryDirectory() as folder:
            source = Path(folder) / "dialogue.json"
            value = '[{"text":"سلام."}]'
            source.write_text(value, encoding="utf-8")
            symlink = Path(folder) / "symlink.wav"
            symlink.symlink_to(source)
            hardlink = Path(folder) / "hardlink.wav"
            hardlink.hardlink_to(source)
            for option, output in (("--dialogue", source), ("--text-file", source), ("--voice-file", source),
                                   ("--dialogue", symlink), ("--dialogue", hardlink)):
                args = ["synthesize", "--assets", folder, "--checkpoint", str(Path(folder) / "weights.pth"),
                        option, str(source), "--out", str(output)]
                if option == "--voice-file":
                    args.extend(("--text", "سلام."))
                stderr = StringIO()
                with self.subTest(option=option, output=output.name), patch("sys.argv", args), redirect_stderr(stderr):
                    with self.assertRaises(SystemExit) as error:
                        main()
                self.assertEqual(error.exception.code, 2)
                self.assertIn("input files and WAV output must use different paths", stderr.getvalue())
                self.assertEqual(source.read_text(encoding="utf-8"), value)

    def test_document_preserves_structured_spans_at_split_boundaries(self):
        phrases = ("€1 250.05", r"$x = \sqrt{25}$", "`x != 4`", "https://example.org/a?q=12",
                   "12 kg·m/s²", "IR12 0000 0000 0000 0000 0012 34")
        for phrase in phrases:
            text = f"مقدار {phrase} را در گزارش بخوان و سپس آن را با نسخهٔ دیگری مقایسه کن"
            with self.subTest(phrase=phrase):
                parts = list(split_long_piece(text, 37))
                self.assertEqual(" ".join(parts), text)
                self.assertEqual(sum(phrase in part for part in parts), 1)
                self.assertTrue(all(len(part) <= 37 for part in parts))

    def test_document_accepts_more_than_the_short_text_limit(self):
        sentence = "توضیح این گزارش از بخش قبلی به این قسمت منتقل شده است. "
        with TemporaryDirectory() as folder:
            source = Path(folder) / "document.txt"
            source.write_text(sentence * 90, encoding="utf-8-sig")
            pieces = utterances(SimpleNamespace(dialogue=None, text_file=source, text=None,
                                                style="neutral", intensity=.8))
        self.assertEqual(len(pieces), 90)
        self.assertEqual([text for text, _, _ in pieces], [sentence.strip()] * 90)

    def test_document_layout_rules_do_not_become_utterances(self):
        with TemporaryDirectory() as folder:
            source = Path(folder) / "memo.txt"
            source.write_text("مبلغ ثبت شد.\n---\n* * *\n…\n🙂\nآیا گزارش آماده است؟", encoding="utf-8")
            pieces = utterances(SimpleNamespace(dialogue=None, text_file=source, text=None,
                                                style="auto", intensity=.8))
        self.assertEqual([piece for piece, _, _ in pieces], ["مبلغ ثبت شد.", "آیا گزارش آماده است؟"])

    def test_route_question_types_and_interjections(self):
        self.assertEqual(infer_style("بسته رسید؟"), "question")
        self.assertEqual(infer_style("آیا می‌دانی چرا بسته نرسید؟"), "question")
        self.assertEqual(infer_style("چرا؟"), "wh-question")
        self.assertEqual(infer_style("واقعاً؟!"), "surprise")
        self.assertEqual(infer_style("چه عالی، قبول شدی!"), "joy")
        self.assertEqual(infer_style("همین‌جا بمان!"), "emphasis")

    def test_split_keeps_decimal_and_combined_punctuation(self):
        self.assertEqual(split_sentences("ساعت ۴.۵ است. واقعاً؟!وای!\nتمام شد."),
                         ["ساعت ۴.۵ است.", "واقعاً؟!", "وای!", "تمام شد."])

    def test_delimited_questions_are_delivered_as_their_own_clause(self):
        text = "او گفت: «میای؟ پس کِی می‌رسی؟» و خندید."
        pieces = split_sentences(text)
        self.assertEqual(pieces, ["او گفت:", "«میای؟", "پس کِی می‌رسی؟»", "و خندید."])
        self.assertEqual([infer_style(piece) for piece in pieces],
                         ["conversational", "question", "wh-question", "conversational"])
        self.assertEqual(utterance_gaps(pieces), [.105, None, .15])
        self.assertEqual(split_sentences('پروژهٔ «بهار» آماده است.'), ['پروژهٔ «بهار» آماده است.'])
        self.assertEqual(split_sentences('پرسید "کجا؟" من جواب دادم.'), ['پرسید', '"کجا؟"', 'من جواب دادم.'])
        self.assertEqual(split_sentences('گفت «کتاب «بوف کور» را خواندی؟» و خندید.'),
                         ['گفت', '«کتاب «بوف کور» را خواندی؟»', 'و خندید.'])
        self.assertEqual(split_sentences('به example.com/find?q=12 بروید. سپس صبر کنید.'),
                         ['به example.com/find?q=12 بروید.', 'سپس صبر کنید.'])

    def test_sentence_boundaries_preserve_operators_and_code(self):
        self.assertEqual(split_sentences("عبارت 5! + 2 را بخوان. شرط `x != 2` برقرار است؟"),
                         ["عبارت 5! + 2 را بخوان.", "شرط `x != 2` برقرار است؟"])
        self.assertEqual(split_sentences(r"عبارت \(3!+2\) چند است؟ جواب بده."),
                         [r"عبارت \(3!+2\) چند است؟", "جواب بده."])
        self.assertEqual(split_sentences("گزارش چند صفحه است؟ –"), ["گزارش چند صفحه است؟"])
        self.assertEqual(split_sentences("در کد x??fallback استفاده می‌شود. بعد بررسی کن."),
                         ["در کد x??fallback استفاده می‌شود.", "بعد بررسی کن."])
        self.assertEqual(split_sentences("عبارت $۲!$ را بخوان. نرخ $5 و $7 ثبت شد."),
                         ["عبارت $۲!$ را بخوان.", "نرخ $5 و $7 ثبت شد."])

    def test_pause_floors_only_lengthen_short_punctuation(self):
        frames = torch.tensor([2, 3, 1, 4, 1, 3, 8, 2])
        actual = minimum_pauses(frames, "a,b;c…")
        self.assertEqual(actual.tolist(), [2, 3, 3, 4, 5, 3, 8, 2])

    def test_clause_pause_adds_silence_without_cutting_speech(self):
        hop = SR // 40
        alignment = np.repeat([0, 1, 2, 3, 4], [1, 2, 3, 2, 1])
        audio = np.full(len(alignment) * hop, .1, dtype=np.float32)
        for mark, seconds in ((",", .08), (";", .125)):
            with self.subTest(mark=mark):
                padded = extend_clause_pauses(audio, alignment, CLAUSE_MARKS.finditer(f"a{mark}b"))
                self.assertEqual(len(padded) - len(audio), round(SR * seconds))
                np.testing.assert_array_equal(padded[:3 * hop], audio[:3 * hop])
                np.testing.assert_array_equal(padded[-3 * hop:], audio[-3 * hop:])
                self.assertGreaterEqual(np.count_nonzero(padded == 0), round(SR * seconds))

    def test_clause_pause_keeps_an_existing_quiet_interval(self):
        hop = SR // 40
        alignment = np.repeat([0, 1, 2, 3, 4], [1, 2, 5, 2, 1])
        audio = np.full(len(alignment) * hop, .1, dtype=np.float32)
        audio[3 * hop:8 * hop] = 0
        padded = extend_clause_pauses(audio, alignment, CLAUSE_MARKS.finditer("a,b"))
        np.testing.assert_array_equal(padded, audio)

    def test_clause_pause_counts_quiet_samples_on_both_sides(self):
        hop = SR // 40
        alignment = np.repeat([0, 1, 2, 3, 4], [1, 2, 3, 2, 1])
        audio = np.full(len(alignment) * hop, .1, dtype=np.float32)
        audio[2 * hop:7 * hop] = 0
        padded = extend_clause_pauses(audio, alignment, CLAUSE_MARKS.finditer("a,b"))
        np.testing.assert_array_equal(padded, audio)

    def test_short_but_audible_comma_is_left_in_place(self):
        hop = SR // 40
        alignment = np.repeat([0, 1, 2, 3, 4], [1, 2, 3, 2, 1])
        audio = np.full(len(alignment) * hop, .1, dtype=np.float32)
        audio[3 * hop:5 * hop] = 0
        padded = extend_clause_pauses(audio, alignment, CLAUSE_MARKS.finditer("a,b"))
        np.testing.assert_array_equal(padded, audio)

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

    def test_stray_punctuation_does_not_make_an_empty_utterance(self):
        args = SimpleNamespace(dialogue=None, text="گرد بودن زمین را باور ندارند! . بعد رفتند. (",
                               style="auto", intensity=.65)
        self.assertEqual([text for text, _, _ in utterances(args)],
                         ["گرد بودن زمین را باور ندارند!", "بعد رفتند."])
        args.text = "+"
        self.assertEqual([text for text, _, _ in utterances(args)], ["+"])

    def test_join_provides_silence_between_turns(self):
        sample = np.ones(SR, dtype=np.float32) * .08
        joined = join_utterances([(sample, "question"), (sample, "joy")])
        self.assertGreater(len(joined), 2 * SR)
        self.assertTrue(np.all(joined[SR:SR+round(.35*SR)] == 0))

    def test_narration_connects_short_sentences_with_a_smaller_gap(self):
        sample = np.ones(SR, dtype=np.float32) * .08
        utterances_audio = [(sample, "conversational"), (sample, "question")]
        narration = join_utterances(utterances_audio, delivery="narration")
        dialogue = join_utterances(utterances_audio, delivery="dialogue")
        self.assertEqual(len(narration), 2 * SR + round(.14 * SR))
        self.assertLess(len(narration), len(dialogue))

    def test_accent_positions_restart_at_punctuation(self):
        positions = phrase_positions("ab,cd?", "cpu")[0]
        self.assertEqual(positions[1:7, 1].tolist(), [0., 1., 0., 0., 1., 0.])
        self.assertEqual(positions[1:7, 3].tolist(), [0., 0., 0., 1., 1., 1.])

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

    def test_word_timing_keeps_pauses_edges_and_short_phonemes(self):
        phones = "ab, de!"
        hidden = torch.zeros(1, len(phones)+2, 4)
        durations = torch.tensor([2, 1, 15, 5, 2, 8, 8, 6, 3])
        model = WordTimingPredictor(4)
        with patch.object(model, "forward", return_value=torch.tensor([.36, -.36])):
            adjusted = apply_timing(model, hidden, durations, phones, 1)
            self.assertTrue(torch.equal(apply_timing(model, hidden, durations, phones, 0), durations))
        fixed = [0, 1, 3, 4, 7, 8]
        self.assertTrue(torch.equal(adjusted[fixed], durations[fixed]))
        self.assertGreater(int(adjusted[2]), int(durations[2]))
        self.assertEqual(int(adjusted.sum()), int(durations.sum()))
        self.assertTrue(bool((adjusted >= 1).all()))


if __name__ == "__main__":
    unittest.main()
