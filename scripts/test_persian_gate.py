from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class PersianGateTests(unittest.TestCase):
    def test_standard_check_runs_audio_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            assets = root / "assets"
            (assets / "ava/package").mkdir(parents=True)
            (assets / "ava/cache").mkdir()
            (assets / "base").mkdir()
            (assets / "base/config.json").touch()
            log = root / "commands.txt"
            interpreter = root / "python"
            interpreter.write_text('#!/bin/bash\nprintf "%s " "$@" >> "$COMMAND_LOG"\nprintf "\\n" >> "$COMMAND_LOG"\n')
            interpreter.chmod(0o755)
            subprocess.run(
                ["bash", str(ROOT / "scripts/check_persian.sh"), str(root / "report")],
                env={"TTS_PERSIAN_PYTHON": str(interpreter), "PERSIAN_TTS_ASSETS": str(assets),
                     "COMMAND_LOG": str(log)},
                check=True,
            )
            self.assertTrue(
                any("check_synthesis_baseline.py" in line and "--smoke" in line
                    for line in log.read_text().splitlines()),
                log.read_text(),
            )

    def test_project_check_calls_each_suite_and_the_persian_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            assets = root / "assets"
            (assets / "ava/package").mkdir(parents=True)
            (assets / "ava/cache").mkdir()
            (assets / "base").mkdir()
            (assets / "base/config.json").touch()
            log = root / "commands.txt"
            interpreter = root / "python"
            interpreter.write_text('#!/bin/bash\nprintf "%s\\n" "$*" >> "$COMMAND_LOG"\n')
            interpreter.chmod(0o755)
            subprocess.run(
                ["bash", str(ROOT / "scripts/check_all.sh"), str(root / "report")],
                env={"TTS_BENCH_PYTHON": str(interpreter), "TTS_DATA_PYTHON": str(interpreter),
                     "TTS_PERSIAN_PYTHON": str(interpreter), "PERSIAN_TTS_ASSETS": str(assets),
                     "COMMAND_LOG": str(log)},
                check=True,
            )
            commands = log.read_text().splitlines()
            for folder in ("bench", "prep", "scripts", "eval", "results/persian-phase2"):
                self.assertIn(f"-B -m unittest discover -s {ROOT / folder}", commands)
            self.assertTrue(any("--text-only --strict" in line for line in commands))
            self.assertTrue(any("--smoke" in line for line in commands))
