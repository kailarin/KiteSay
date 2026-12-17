from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import tarfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import run_bench


class BenchmarkTests(unittest.TestCase):
    def test_cpu_wheel_cannot_report_cuda(self):
        with patch.object(run_bench.so, "__version__", "1.13.8"):
            with self.assertRaisesRegex(RuntimeError, "CUDA-enabled"):
                run_bench.require_cuda()

    def test_shorter_successful_run_removes_stale_generated_wavs(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = SimpleNamespace(models=root, out=root, provider="cpu", threads=2, repeats=1)
            digest = root / "fingerprints.json"
            digest.write_text(json.dumps({"kitten-en": "sample"}), encoding="utf-8")
            tts = SimpleNamespace(generate=lambda **_: SimpleNamespace(samples=[-.1, .1], sample_rate=24000))
            with (patch.object(run_bench, "MODEL_DIGESTS", digest),
                  patch.object(run_bench, "model_fingerprint", return_value="sample"),
                  patch.object(run_bench, "build", return_value=tts)):
                run_bench.bench_one("kitten-en", args, {"en": ["one", "two", "three"]})
                result = run_bench.bench_one("kitten-en", args, {"en": ["one"]})
            self.assertEqual(len(result["runs"]), 1)
            self.assertEqual([p.name for p in root.rglob("*.wav")], ["p0.wav"])

    def test_verified_archive_repairs_incomplete_model_and_preserves_previous_copy(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            family, relative, model, _, _ = run_bench.CANDIDATES["kitten-en"]
            folder = root / relative
            folder.mkdir(parents=True)
            (folder / model).write_bytes(b"damaged")
            package = root / "verified" / folder.name
            (package / "espeak-ng-data").mkdir(parents=True)
            for name in (model, "tokens.txt", "voices.bin", "espeak-ng-data/phontab"):
                (package / name).write_text(name, encoding="utf-8")
            expected = run_bench.model_fingerprint(package, family, model)
            digests = root / "digests.json"
            digests.write_text(json.dumps({"kitten-en": expected}), encoding="utf-8")
            archive = BytesIO()
            with tarfile.open(fileobj=archive, mode="w:bz2") as tar:
                tar.add(package, arcname=package.name)
            archive.seek(0)
            with patch.object(run_bench, "MODEL_DIGESTS", digests), patch.object(run_bench, "urlopen", return_value=archive):
                run_bench.fetch_model(root, "kitten-en")
            self.assertEqual(run_bench.model_fingerprint(folder, family, model), expected)
            backup, = folder.parent.glob(f".{folder.name}.previous-*")
            self.assertEqual((backup / model).read_bytes(), b"damaged")

    def test_direct_run_publishes_audio_and_report_only_if_all_models_succeed(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = SimpleNamespace(out=root, provider="cpu", threads=2, no_report=False)
            group = root / "cpu-t2"
            old_audio = group / "kitten-en/p0.wav"
            old_audio.parent.mkdir(parents=True)
            old_audio.write_bytes(b"previous")
            previous_report = root / "bench-cpu-t2.json"
            previous_report.write_text("previous", encoding="utf-8")
            names = ("kitten-en", "piper-fa-amir")

            def isolated(name, args):
                path = args.out / "cpu-t2" / name / "p0.wav"
                path.parent.mkdir(parents=True)
                path.write_bytes(name.encode())
                return {"model": name}

            def fails_on_second(name, args):
                if name == names[1]:
                    return {"model": name, "error": "failed"}
                return isolated(name, args)

            with patch.object(run_bench, "isolated_result", side_effect=fails_on_second):
                self.assertEqual(run_bench.benchmark(args, names, {}), 1)
            self.assertEqual(old_audio.read_bytes(), b"previous")
            self.assertEqual(previous_report.read_text(encoding="utf-8"), "previous")
            self.assertFalse((group / names[1]).exists())
            with patch.object(run_bench, "isolated_result", side_effect=isolated):
                self.assertEqual(run_bench.benchmark(args, names, {}), 0)
            self.assertEqual(old_audio.read_bytes(), b"kitten-en")
            self.assertEqual(previous_report.resolve(), group.resolve() / "benchmark.json")
            self.assertEqual(json.loads(previous_report.read_text(encoding="utf-8")), [{"model": name} for name in names])
