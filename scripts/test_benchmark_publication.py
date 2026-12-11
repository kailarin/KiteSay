import os
from pathlib import Path
from shutil import copyfile
import subprocess
from tempfile import TemporaryDirectory
import unittest


RUNNER = Path(__file__).with_name("run_all.sh")
MODEL = """#!/bin/bash
while (( $# )); do
  case "$1" in
    --out) out=$2; shift ;;
    --only) model=$2; shift ;;
    --provider) provider=$2; shift ;;
    --threads) threads=$2; shift ;;
  esac
  shift
done
dir="$out/$provider-t$threads/$model"
mkdir -p "$dir"
printf '%s\n' "$model" > "$dir/p0.wav"
if [[ "$model" == "${FAIL_MODEL:-}" ]]; then
  printf '{"error":"failed"}\n'
  exit 1
fi
printf '{"model":"%s"}\n' "$model"
"""


class BenchmarkPublicationTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        (self.root / "scripts").mkdir()
        copyfile(RUNNER, self.root / "scripts/run_all.sh")
        interpreter = self.root / ".venv/bin/python"
        interpreter.parent.mkdir(parents=True)
        interpreter.write_text(MODEL, encoding="utf-8")
        interpreter.chmod(0o755)
        self.legacy = self.root / "results/summary/cpu-t1-kokoro-en.jsonl"
        self.legacy.parent.mkdir(parents=True)
        self.legacy.write_text("old report\n", encoding="utf-8")

    def benchmark(self, **settings):
        return subprocess.run(["bash", "scripts/run_all.sh", "cpu"], cwd=self.root,
                              env={**os.environ, **settings}, capture_output=True, text=True)

    def test_later_failure_preserves_the_earlier_published_pair(self):
        result = self.benchmark(FAIL_MODEL="kitten-en")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.legacy.read_text(encoding="utf-8"), "old report\n")
        self.assertFalse((self.root / "results/benchmark").exists())

    def test_success_keeps_audio_and_report_in_one_switchable_generation(self):
        result = self.benchmark()
        self.assertEqual(result.returncode, 0, result.stderr)
        current = self.root / "results/benchmark"
        self.assertTrue(current.is_symlink())
        snapshot = current.resolve()
        audio = snapshot / "audio/cpu-t1/kokoro-en/p0.wav"
        report = snapshot / "summary/cpu-t1-kokoro-en.jsonl"
        self.assertEqual(audio.read_text(encoding="utf-8"), "kokoro-en\n")
        self.assertIn("kokoro-en", report.read_text(encoding="utf-8"))
        failure = self.benchmark(FAIL_MODEL="kitten-en")
        self.assertNotEqual(failure.returncode, 0)
        self.assertEqual(current.resolve(), snapshot)
        self.assertEqual(audio.read_text(encoding="utf-8"), "kokoro-en\n")
