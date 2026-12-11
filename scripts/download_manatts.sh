#!/usr/bin/env bash
# Download and verify a fixed revision of ManaTTS.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
unset ALL_PROXY all_proxy   # a socks:// value here breaks the download client
hf="$root/.venv-tools/bin/hf"
python="$root/.venv-tools/bin/python"
dest="$root/data/persian/manatts"
revision="$("$python" -B -c 'import sys; sys.path.insert(0, sys.argv[1]); from verify_manatts import REVISION; print(REVISION)' "$root/scripts")"
repair_list=$(mktemp)
trap 'rm -f -- "$repair_list"' EXIT
targets=()
for attempt in $(seq 1 50); do
  echo "=== attempt $attempt ==="
  if "$hf" download MahtaFetrat/Mana-TTS --repo-type dataset --revision "$revision" --local-dir "$dest" "${targets[@]}" &&
    "$python" -IB "$root/scripts/verify_manatts.py" --data "$dest" --revision "$revision" --links --repair-list "$repair_list"; then
    echo "DOWNLOAD VERIFIED"
    exit 0
  fi
  if [[ -s "$repair_list" ]]; then
    mapfile -t damaged < "$repair_list"
    targets=(--force-download "${damaged[@]}")
    : > "$repair_list"
  fi
  echo "Interrupted, retrying in 30 seconds (Ctrl+C to stop)..."
  sleep 30
done
echo "Gave up after 50 attempts."
exit 1
