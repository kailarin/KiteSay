#!/usr/bin/env bash
# Run Python from the GPU environment with the bundled NVIDIA libraries on the loader path.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python="$root/.venv-gpu/bin/python"
site="$("$python" -I -c 'import sysconfig; print(sysconfig.get_path("platlib"))')/nvidia"
paths=""
shopt -s nullglob
for dir in "$site"/*/lib; do
  paths="${paths:+$paths:}$dir"
done
export LD_LIBRARY_PATH="$paths${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "$python" "$@"
