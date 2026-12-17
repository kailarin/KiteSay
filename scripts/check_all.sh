#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if (( $# > 1 )); then
  echo "Usage: $0 [REPORT_DIR]" >&2
  exit 2
fi
benchmark_python="${TTS_BENCH_PYTHON:-$root/.venv/bin/python}"
data_python="${TTS_DATA_PYTHON:-$root/.venv-tools/bin/python}"
eval_python="${TTS_EVAL_PYTHON:-${TTS_PERSIAN_PYTHON:-$root/.venv-persian/bin/python}}"
"$benchmark_python" -B -m unittest discover -s "$root/bench"
"$data_python" -B -m unittest discover -s "$root/prep"
"$benchmark_python" -B -m unittest discover -s "$root/scripts"
"$eval_python" -B -m unittest discover -s "$root/eval"
bash "$root/scripts/check_persian.sh" "$@"
