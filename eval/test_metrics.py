import json
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

from metrics import measure, SR


class MeasurementTests(unittest.TestCase):
    def test_default_narrator_applies_the_approved_sentence_cleanup(self):
        from run_eval import PROFILE, render
        from prosody import join_utterances

        profile = json.loads(PROFILE.read_text())
        self.assertEqual(profile["suppress_frame_tones"], "adaptive")
        self.assertEqual(profile["soften_h_onsets"], "enhanced")
        self.assertTrue(profile["reduce_quiet_tones"] and profile["quiet_edges"])
        engine = SimpleNamespace(model=None, voice=None, options={"delivery": profile["delivery"]},
                                 reduce_quiet_tones=profile["reduce_quiet_tones"],
                                 quiet_edges=profile["quiet_edges"])
        rng = np.random.default_rng(6)
        tail = np.tile(.001 * rng.normal(size=600), 8)
        wave = np.r_[tail, .05 * rng.normal(size=7200), tail].astype(np.float32)
        expected = join_utterances([(wave, "neutral")], quiet_tones=True, quiet_edges=True)
        self.assertFalse(np.array_equal(expected, wave))
        with TemporaryDirectory() as folder, patch("run_eval.render_expressive", return_value=(wave, {})):
            out = Path(folder) / "out.wav"
            render(engine, [(("سلام.", "neutral", 1.), {"normalized": "سلام."})], 27, out, "baseline")
            reference = Path(folder) / "reference.wav"
            sf.write(reference, expected, SR, subtype="PCM_16")
            self.assertEqual(out.read_bytes(), reference.read_bytes())

    def test_frequency_pause_edge_and_clipping(self):
        tone = .2*np.sin(2*np.pi*220*np.arange(SR)/SR)
        audio = np.r_[np.zeros(2400), tone, np.zeros(4800), tone, np.zeros(3600)]
        audio[SR] = 1
        with TemporaryDirectory() as folder:
            path = Path(folder)/"tone.wav"
            sf.write(path, audio, SR)
            result = measure(path, 2, [SR])
        self.assertAlmostEqual(result["f0_mean"], 220, delta=2)
        self.assertEqual(result["pauses_ms"], [200])
        self.assertEqual((result['lead_ms'], result['tail_ms']), (100, 150))
        self.assertEqual(result["clipped"], 1)
        self.assertGreater(result["join_steps"][0], .75)
        self.assertAlmostEqual(result['rolloff99_hz'], 220, delta=60)

    def test_invalid_waveform_rejected(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/"bad.wav"
            for rate in (16000, SR):
                sf.write(path, np.zeros(rate), rate)
                with self.assertRaises(ValueError):
                    measure(path, 1, [])

    def test_corpus(self):
        rows = json.loads(Path(__file__).with_name("cases.json").read_text())
        self.assertGreaterEqual(len(rows), 40)
        for key in ('id', 'text'):
            self.assertEqual(len(rows), len({row[key] for row in rows}))
        self.assertEqual(sum(row['split']=='test' for row in rows), 12)
        self.assertFalse(any('human_sha256' in row for row in rows if row['split']=='test'))

    def test_preference_counts_ties_and_refuses_missing_votes(self):
        from score_votes import pack_id, score
        key = [{"number": i, "candidate": side} for i, side in enumerate("ABAB", 1)]
        votes = [{"number": i, "choice": side} for i, side in enumerate(("A","A","tie","unsure"), 1)]
        ballot = {"pack_id": pack_id(key), "votes": votes}
        self.assertEqual(score(key, ballot), dict(candidate=1, baseline=1, tie=1, unsure=1, share=.25))
        with self.assertRaises(ValueError):
            score(key, dict(ballot, votes=votes[:-1]))
        with self.assertRaises(ValueError):
            score(key, dict(ballot, votes=[votes[0], *votes[:-1]]))
        with self.assertRaisesRegex(ValueError, "does not identify"):
            score([dict(row, candidate="B" if row["candidate"] == "A" else "A") for row in key], ballot)
        with self.assertRaisesRegex(ValueError, "does not identify"):
            score(key, votes)

    def test_blind_page_registers_each_pair_with_the_listening_server(self):
        from blind import write_listener
        from score_votes import pack_id

        script = Path(__file__).resolve().parents[1] / "scripts/serve-listening.py"
        load_page = run_path(str(script))["load_page"]
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            names = ["01-A.wav", "01-B.wav", "02-A.wav", "02-B.wav"]
            for name in names:
                sf.write(directory / name, [.1, -.1], SR, subtype="PCM_16")
            key = [{"number": 1, "candidate": "A"}, {"number": 2, "candidate": "B"}]
            write_listener(directory, key)
            page, samples = load_page(directory / "index.html")

        self.assertEqual(list(samples), names)
        self.assertIn(b'<script src="/listening-player.js" defer>', page)
        self.assertIn(pack_id(key).encode("ascii"), page)

    def test_blind_pack_rejects_duplicate_evaluation_rows(self):
        from blind import build

        with TemporaryDirectory() as folder:
            root = Path(folder)
            baseline = root / "test" / "baseline"
            baseline.mkdir(parents=True)
            duplicate = {"id": "one", "seed": 27}
            (baseline / "scores.json").write_text(json.dumps([duplicate, duplicate]), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate scored samples"):
                build(root, root / "pack")
            self.assertFalse((root / "pack").exists())

    def test_quality_scoring_rejects_a_sidecar_from_another_render(self):
        from run_eval import CASES, SEEDS, digest, render_identity, score

        cases = [{"id": "sample", "text": "سلام.", "kind": "example"}]
        with TemporaryDirectory() as folder:
            path = Path(folder)
            profile = dict(variant="baseline", cases_sha256=digest(CASES), case_ids=["sample"],
                           seeds=SEEDS, render_id="first")
            (path / "profile.json").write_text(json.dumps(profile), encoding="utf-8")
            self.assertEqual(render_identity(path, "baseline", cases), "first")
            with self.assertRaisesRegex(ValueError, "does not match"):
                render_identity(path, "combined", cases)
            wav = path / f"sample-{SEEDS[0]}.wav"
            wav.write_bytes(b"matches its own sidecar")
            sidecar = dict(id="sample", seed=SEEDS[0], sha256=digest(wav), render_id="second")
            wav.with_suffix(".json").write_text(json.dumps(sidecar), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "another render"):
                score(None, cases, None, path, "baseline", None, None, None, "first")
            self.assertFalse((path / "scores.json").exists())

            audio = .1 * np.sin(2 * np.pi * 220 * np.arange(SR) / SR)
            for seed in SEEDS:
                wav = path / f"sample-{seed}.wav"
                sf.write(wav, audio, SR, subtype="PCM_16")
                sidecar = dict(id="sample", seed=seed, sha256=digest(wav), render_id="first", joins=[], elapsed=.1)
                wav.with_suffix(".json").write_text(json.dumps(sidecar), encoding="utf-8")
            score(None, cases, SimpleNamespace(cardinal=None), path, "baseline",
                  lambda *args, **kwargs: "سلام.", lambda _pcm: dict(utmos=1, signal=1, overall=1, p808=1),
                  None, "first")
            summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["all"]["n"], len(SEEDS))
            self.assertEqual(summary["all"]["wer"], 0)
