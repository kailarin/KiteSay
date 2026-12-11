#!/usr/bin/env bash
# Full benchmark: every candidate in its own process, CPU (1 and 4 threads) and GPU.
set -uo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root" || exit 1
models=(kokoro-en kitten-en kitten-en-v02-fp16 piper-en-lessac piper-fa-amir piper-fa-ganji piper-fa-ganji-adabi piper-fa-reza)
device="${1:-all}"
if (( $# > 1 )) || [[ "$device" != all && "$device" != cpu && "$device" != cuda ]]; then
  echo "Usage: $0 [all|cpu|cuda]" >&2
  exit 2
fi
for provider in cpu cuda; do
  if [[ "$device" != all && "$device" != "$provider" ]]; then
    continue
  fi
  python=.venv/bin/python
  [[ "$provider" != cuda ]] || python=.venv-gpu/bin/python
  if [[ ! -x "$python" ]]; then
    echo "Missing $python; install the $provider benchmark environment first." >&2
    exit 1
  fi
done
mkdir -p results || exit 1
exec {publish_lock}>results/.benchmark.lock || exit 1
flock -x "$publish_lock" || exit 1
stage=$(mktemp -d results/.benchmark-XXXXXX) || exit 1
link="$stage.link"
trap 'rm -f -- "$link"; if [[ ! -L results/benchmark || $(readlink results/benchmark) != "${stage##*/}" ]]; then rm -rf -- "$stage"; fi' EXIT
previous=results
if [[ -d results/benchmark ]]; then
  previous=results/benchmark
fi
for kind in audio summary; do
  mkdir -p "$stage/$kind" || exit 1
  if [[ -d "$previous/$kind" ]]; then
    cp -al -- "$previous/$kind/." "$stage/$kind/" || exit 1
  fi
done

run_model() {
  local report=$1
  shift
  if "$@" > "$stage/$report" && [[ -s "$stage/$report" ]]; then
    mv -f -- "$stage/$report" "$stage/summary/$report"
  else
    cat -- "$stage/$report" >&2
    return 1
  fi
}

status=0
for m in "${models[@]}"; do
  if [[ "$device" != cuda ]]; then
    for t in 1 4; do
      run_model "cpu-t$t-$m.jsonl" .venv/bin/python -I bench/run_bench.py --provider cpu \
        --threads "$t" --repeats 3 --only "$m" --out "$stage/audio" --no-report || status=1
    done
  fi
  if [[ "$device" != cpu ]]; then
    run_model "cuda-$m.jsonl" scripts/gpu-python.sh -I bench/run_bench.py --provider cuda \
      --repeats 3 --only "$m" --out "$stage/audio" --no-report || status=1
  fi
done
(( status == 0 )) || exit "$status"
ln -s -- "${stage##*/}" "$link" && mv -fT -- "$link" results/benchmark
