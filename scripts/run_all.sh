#!/usr/bin/env bash
# Full benchmark: every candidate in its own process, CPU (1 and 4 threads) and GPU.
set -uo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
models=(kokoro-en kitten-en kitten-en-v02-fp16 piper-en-lessac piper-fa-amir piper-fa-ganji piper-fa-ganji-adabi piper-fa-reza)
mkdir -p results/summary
status=0
for m in "${models[@]}"; do
  for t in 1 4; do
    .venv/bin/python -I bench/run_bench.py --provider cpu --threads "$t" --repeats 3 --only "$m" --out results/audio 2>&1 \
      | grep '^{' > "results/summary/cpu-t$t-$m.jsonl" || status=1
  done
  scripts/gpu-python.sh -I bench/run_bench.py --provider cuda --repeats 3 --only "$m" --out results/audio 2>&1 \
    | grep '^{' > "results/summary/cuda-$m.jsonl" || status=1
done
rm -f results/audio/bench-*.json
exit "$status"
