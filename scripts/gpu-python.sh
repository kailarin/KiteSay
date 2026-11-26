#!/usr/bin/env bash
# Run Python from the GPU environment with the bundled NVIDIA libraries on the loader path.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
site="$root/.venv-gpu/lib/python3.14/site-packages/nvidia"
paths=""
for dir in "$site"/*/lib; do
  paths="${paths:+$paths:}$dir"
done
export LD_LIBRARY_PATH="$paths${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "$root/.venv-gpu/bin/python" "$@"
