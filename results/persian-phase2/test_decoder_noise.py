import unittest

import numpy as np
from scipy.signal import sosfiltfilt

from decoder_noise import (
    HIGH_BAND, PERIOD, _reduce_local_repetition, decorrelate_frames, quiet_sentence_edges, reduce_quiet_tones,
    soften_initial_h, suppress_frame_noise,
)


class DecoderNoiseTests(unittest.TestCase):
    def test_quiet_edges_leave_active_speech_and_internal_pauses_intact(self):
        rng = np.random.default_rng(43)
        residual = np.tile(.001 * rng.normal(size=PERIOD), 6)
        voice = .05 * rng.normal(size=10 * PERIOD)
        source = np.r_[residual, voice, residual, voice, residual].astype(np.float32)
        original = source.copy()
        cleaned = quiet_sentence_edges(source)
        np.testing.assert_array_equal(source, original)
        self.assertEqual(cleaned.dtype, source.dtype)
        self.assertEqual(cleaned.shape, source.shape)
        hold = len(residual) - 240
        np.testing.assert_array_equal(cleaned[hold:-hold], source[hold:-hold])
        for edge in (cleaned, cleaned[::-1]):
            self.assertLess(np.linalg.norm(edge[:hold - PERIOD]), .05 * np.linalg.norm(residual))

    def test_brief_match_in_room_tone_is_not_a_repeating_tail(self):
        rng = np.random.default_rng(137)
        audio = np.r_[.04 * rng.normal(size=4800), .001 * rng.normal(size=4800)].astype(np.float32)
        # Two matching fragments shorter than 7 ms, one decoder frame apart.
        audio[7200:7360] = audio[7200 - PERIOD:7360 - PERIOD]
        np.testing.assert_array_equal(quiet_sentence_edges(audio), audio)

    def test_quiet_edges_skip_unrelated_breath_voicing_and_incomplete_active_frame(self):
        rng = np.random.default_rng(28)
        voice = rng.normal(size=4800) * .04
        breath = rng.normal(size=4800) * .001
        vowel = .002 * np.sin(2 * np.pi * 200 * np.arange(4800) / 24000)
        repeated = np.tile(breath[:PERIOD], 8)
        for audio in (np.zeros(1800), voice[:300], repeated, np.r_[breath, voice, vowel],
                      np.r_[voice, repeated, voice[:73]]):
            np.testing.assert_array_equal(quiet_sentence_edges(audio), audio)

    def test_quiet_tones_reduce_coherent_hiss_without_muting_the_breath(self):
        time = np.arange(24000) / 24000
        pitch = .004 * np.sin(2 * np.pi * 221 * time)
        tone = .0018 * np.sin(2 * np.pi * 6800 * time)
        breath = .0008 * np.random.default_rng(4).normal(size=len(time))
        audio = (pitch + tone + breath).astype(np.float32)
        audio[:4800] *= 18
        audio[18000:] = 0
        original = audio.copy()
        result = reduce_quiet_tones(audio)
        np.testing.assert_array_equal(original, audio)
        np.testing.assert_array_equal(result, reduce_quiet_tones(audio))
        np.testing.assert_array_equal(result[:4800], audio[:4800])
        np.testing.assert_array_equal(result[18000:], audio[18000:])
        self.assertEqual(result.dtype, audio.dtype)
        self.assertEqual(result.shape, audio.shape)
        span = slice(6000, 16000)
        for target, lo, hi in ((pitch, .99, 1.01), (tone, -.2, .2), (breath, .95, 1.05)):
            ratio = (result[span] @ target[span]) / (audio[span] @ target[span])
            self.assertTrue(lo < ratio < hi, ratio)

    def test_quiet_tones_bypass_unrelated_noise_and_low_frequencies(self):
        time = np.arange(24301) / 24000
        for audio in (np.zeros(24000), np.ones(1200), .004 * np.sin(2 * np.pi * 221 * time),
                      np.random.default_rng(4).normal(scale=.001, size=time.size)):
            np.testing.assert_array_equal(reduce_quiet_tones(audio), audio)

    def test_initial_h_reduces_resonances_but_keeps_the_vowel_and_trim_point(self):
        time = np.arange(24000) / 24000
        breath = (time >= .3) & (time < .4)
        vowel = time >= .4
        high = np.sin(2 * np.pi * 4200 * time)
        low = np.sin(2 * np.pi * 500 * time)
        audio = (.012 * (high + low) * breath + .15 * low * vowel).astype(np.float32)
        original = audio.copy()
        result = soften_initial_h(audio, "hæɾ bæhɒɾ")
        np.testing.assert_array_equal(audio, original)
        np.testing.assert_array_equal(result[:7440], audio[:7440])
        np.testing.assert_array_equal(result[vowel], audio[vowel])
        self.assertEqual(result.dtype, audio.dtype)
        self.assertTrue(np.isfinite(result).all())
        center = (time >= .35) & (time < .38)
        for tone, lower, upper in ((high, .35, .55), (low, .95, 1.05)):
            ratio = (result[center] @ tone[center]) / (audio[center] @ tone[center])
            self.assertTrue(lower < ratio < upper, ratio)
        for phones in ("mæn hæɾ ɾuz", "xɒne", "ʃæb", "hɒl", "dæɾ"):
            np.testing.assert_array_equal(soften_initial_h(audio, phones), audio)

    def test_initial_h_skips_weak_hiss_silence_and_missing_vowels(self):
        time = np.arange(24000) / 24000
        vowel = .15 * np.sin(2 * np.pi * 220 * time) * (time >= .4)
        hiss = np.sin(2 * np.pi * 4200 * time) * (time >= .3) * (time < .4)
        for signal in (vowel + .0001 * hiss, .03 * hiss, np.zeros(48000), np.ones(1200)):
            np.testing.assert_array_equal(soften_initial_h(signal, "hæɾ"), signal)

    def test_initial_h_scales_both_bands_relative_to_vowel_level(self):
        time = np.arange(24000) / 24000
        breath = (time >= .3) & (time < .4)
        vowel = .15 * np.sin(2 * np.pi * 220 * time) * (time >= .4)
        tones = np.sin(2 * np.pi * np.outer([3000, 4200], time))
        center = slice(8400, 9120)  # 350–380 ms, within the steady part of the breath
        ratios = []
        for level in (-44, -37.5, -31):
            audio = vowel + breath * (.012 * np.sin(2 * np.pi * 500 * time)
                                     + .15 * 10 ** (level / 20) * tones.sum(axis=0))
            result = soften_initial_h(audio, "hæɾ")
            basis = tones[:, center]
            ratios.append((basis @ result[center]) / (basis @ audio[center]))
            np.testing.assert_array_equal(result[9600:], audio[9600:])
        weak, medium, strong = ratios
        np.testing.assert_allclose(weak, 1)
        np.testing.assert_allclose(medium, (weak + strong) / 2, atol=.02)
        self.assertTrue(np.all((.3 < strong) & (strong < .55)), strong)

    def test_enhanced_har_keeps_voicing_and_other_words_intact(self):
        time = np.arange(24000) / 24000
        breath = (time >= .3) & (time < .4)
        tones = np.sin(2 * np.pi * np.outer([500, 1800, 4200, 6200], time))
        audio = (.012 * tones.sum(axis=0) * breath + .15 * tones[0] * (time >= .4)).astype(np.float32)
        original = audio.copy()
        standard = soften_initial_h(audio, "hæɾ ɾuz")
        enhanced = soften_initial_h(audio, "hæɾ ɾuz", enhanced=True)
        np.testing.assert_array_equal(original, audio)
        np.testing.assert_array_equal(enhanced[:7440], standard[:7440])
        np.testing.assert_array_equal(enhanced[9600:], standard[9600:])
        self.assertEqual(enhanced.dtype, audio.dtype)
        center = slice(8400, 9120)
        basis = tones[:, center]
        ratios = (basis @ enhanced[center]) / (basis @ standard[center])
        np.testing.assert_allclose(ratios, [1, .63, .79, .50], atol=.04)
        for phones in ("hæɾ", "hæɾ.", "hæɾ?"):
            np.testing.assert_array_equal(soften_initial_h(audio, phones, enhanced=True), enhanced)
        for phones in ("hæɾf", "hæɾekæt", "hænuz", "hæme", "mæn hæɾ ɾuz"):
            np.testing.assert_array_equal(soften_initial_h(audio, phones, enhanced=True),
                                          soften_initial_h(audio, phones))

    def test_enhanced_har_skips_breath_already_quiet_after_first_pass(self):
        time = np.arange(24000) / 24000
        breath = (time >= .3) & (time < .4)
        audio = (.006 * np.sin(2 * np.pi * 4200 * time) * breath
                 + .15 * np.sin(2 * np.pi * 500 * time) * (time >= .4))
        standard = soften_initial_h(audio, "hæɾ")
        self.assertFalse(np.array_equal(audio, standard))
        np.testing.assert_array_equal(soften_initial_h(audio, "hæɾ", enhanced=True), standard)

    def test_bypass_silence_short_audio_and_unrelated_noise(self):
        for audio in (np.zeros(24000), np.ones(1200), np.random.default_rng(11).normal(size=48000)):
            np.testing.assert_array_equal(decorrelate_frames(audio), audio)
            np.testing.assert_array_equal(suppress_frame_noise(audio), audio)
            np.testing.assert_array_equal(suppress_frame_noise(audio, adaptive=True), audio)

    def test_adaptive_suppression_keeps_the_consonant_but_reduces_local_repetition(self):
        rng = np.random.default_rng(51)
        time = np.arange(100 * PERIOD) / 24000
        pitch = .12 * np.sin(2 * np.pi * 182 * time)
        background = sosfiltfilt(HIGH_BAND, rng.normal(size=PERIOD))
        audio = pitch + .004 * np.tile(background, 100) + .006 * rng.normal(size=len(time))
        span = slice(30 * PERIOD, 36 * PERIOD)
        local = sosfiltfilt(HIGH_BAND, rng.normal(size=PERIOD))
        audio[span] += (.036 * np.tile(local, 6) * np.hanning(6 * PERIOD)
                        + .01 * rng.normal(size=6 * PERIOD))
        original = audio.copy()
        standard = suppress_frame_noise(audio)
        adaptive = suppress_frame_noise(audio, adaptive=True)
        np.testing.assert_array_equal(audio, original)
        np.testing.assert_array_equal(adaptive, suppress_frame_noise(audio, adaptive=True))
        np.testing.assert_array_equal(adaptive[:20 * PERIOD], standard[:20 * PERIOD])
        self.assertAlmostEqual(adaptive @ pitch / (standard @ pitch), 1., places=5)
        before, after = [sosfiltfilt(HIGH_BAND, x)[span] for x in (standard, adaptive)]
        self.assertGreater(np.corrcoef(before[PERIOD:], before[:-PERIOD])[0, 1], .2)
        self.assertLess(abs(np.corrcoef(after[PERIOD:], after[:-PERIOD])[0, 1]), .12)
        self.assertTrue(.9 < np.linalg.norm(after) / np.linalg.norm(before) < 1.05)

    def test_marginal_transition_does_not_disable_a_distant_correction(self):
        rng = np.random.default_rng(131)
        # A near-threshold section whose 10 ms guard moves a 5 ms window,
        # then a separate run of repeated noise beyond a 100 ms pause.
        first = .004 * (np.tile(rng.normal(size=PERIOD), 32) + .5 * rng.normal(size=32 * PERIOD))
        last = .025 * (np.tile(rng.normal(size=PERIOD), 15) + .45 * rng.normal(size=15 * PERIOD))
        audio = np.r_[first, np.zeros(2400), last].astype(np.float32)
        result = _reduce_local_repetition(audio)
        np.testing.assert_array_equal(result[len(first):len(first) + 2400], 0)
        tail = slice(-10 * PERIOD, None)
        self.assertLess(np.linalg.norm(result[tail]), .9 * np.linalg.norm(audio[tail]))
        for hop in (120, 240):
            def active(x):
                end = len(x) // hop * hop
                return np.mean(x[:end].reshape(-1, hop) ** 2, axis=1) >= 10 ** (-48 / 10)
            np.testing.assert_array_equal(active(audio), active(result))

    def test_adaptive_ramps_keep_both_window_thresholds(self):
        rng = np.random.default_rng(17)
        for _ in range(25):
            audio = .004 * (np.tile(rng.normal(size=PERIOD), 32) + .5 * rng.normal(size=32 * PERIOD))
            audio = audio.astype(np.float32)
            standard = suppress_frame_noise(audio)
            adaptive = suppress_frame_noise(audio, adaptive=True)
            for hop in (120, 240):
                def active(x):
                    return np.mean(x.reshape(-1, hop) ** 2, axis=1) >= 10 ** (-48 / 10)
                np.testing.assert_array_equal(active(standard), active(adaptive))

    def test_suppression_targets_both_frame_rates_and_keeps_unrelated_tones(self):
        # Include a partial final frame and a tone between grid lines.
        time = np.arange(80 * PERIOD + 175) / 24000
        pitch, odd, even, neighbor = [np.sin(2 * np.pi * f * time) for f in (193, 6760, 6800, 6819)]
        audio = (.1 * pitch + .02 * (odd + even) + .01 * neighbor).astype(np.float32)
        original = audio.copy()
        result = suppress_frame_noise(audio)
        np.testing.assert_array_equal(audio, original)
        np.testing.assert_array_equal(result, suppress_frame_noise(audio))
        self.assertEqual(result.dtype, audio.dtype)
        self.assertEqual(result.shape, audio.shape)
        self.assertTrue(np.isfinite(result).all())
        for line in (odd, even):
            self.assertLess(abs(result @ line / (audio @ line)), .2)
        self.assertAlmostEqual(result @ pitch / (audio @ pitch), 1., places=4)
        self.assertGreater(result @ neighbor / (audio @ neighbor), .8)
        np.testing.assert_array_equal(suppress_frame_noise(neighbor), neighbor)

    def test_suppression_keeps_quiet_boundaries_and_isolated_transients(self):
        time = np.arange(60 * PERIOD) / 24000
        voiced = .1 * np.sin(2 * np.pi * 193 * time)
        audio = voiced + .04 * np.sin(2 * np.pi * 6800 * time)
        audio[12000:24000] = 0
        # A marginal 10 ms event must still trigger the -48 dB edge detector.
        audio[14400:14640] = .0057 * np.sin(2 * np.pi * 6800 * time[14400:14640])
        audio[18000] = .55
        result = suppress_frame_noise(audio)
        self.assertLess(np.std(result[:10000] - voiced[:10000]), .007)
        np.testing.assert_array_equal(result[12400:23600], audio[12400:23600])
        for hop in (120, 240):
            def active(signal):
                return np.mean(signal.reshape(-1, hop) ** 2, axis=1) >= 10 ** (-48 / 10)
            np.testing.assert_array_equal(active(result), active(audio))

    def test_frame_synchronous_noise_loses_coherence_without_pitch_change(self):
        samples = np.arange(80*PERIOD)
        low = .12*np.sin(2*np.pi*213*samples/24000)
        high = .01*np.sin(2*np.pi*6800*samples/24000)
        audio = (low + high).astype(np.float32)
        result = decorrelate_frames(audio)
        self.assertEqual(result.shape, audio.shape)
        self.assertEqual(result.dtype, audio.dtype)
        np.testing.assert_array_equal(result, decorrelate_frames(audio))
        self.assertLess(abs(result @ high), .3*(high @ high))
        self.assertAlmostEqual(result @ low / (low @ low), 1., places=4)
        self.assertTrue(np.isfinite(result).all())
