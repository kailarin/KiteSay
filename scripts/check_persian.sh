#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python="${TTS_PERSIAN_PYTHON:-$root/.venv-persian/bin/python}"
assets="${PERSIAN_TTS_ASSETS:?set PERSIAN_TTS_ASSETS to the installed narrator assets}"
if [[ ! -d "$assets/ava/package" || ! -d "$assets/ava/cache" || ! -f "$assets/base/config.json" ]]; then
  echo "Persian model tests require the Ava package, pronunciation cache and base configuration." >&2
  exit 2
fi
report="${1:-$root/results/persian-phase2/evaluation-regression}"
export PERSIAN_TTS_ASSETS="$assets"
"$python" -B -m unittest discover -s "$root/results/persian-phase2"
"$python" -B "$root/results/persian-phase2/assess_spoken_regression.py" \
  --assets "$assets" --profile "$root/results/persian-phase2/evaluation-selected-voice-confirmation/voice-one.json" \
  --out "$report" --device cpu --text-only --strict
"$python" -B "$root/bench/check_synthesis_baseline.py" \
  --assets "$assets" --out "$report/audio-smoke" --smoke
