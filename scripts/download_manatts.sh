#!/usr/bin/env bash
# Download the full ManaTTS dataset, resuming and retrying until every file is present and verified.
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
unset ALL_PROXY all_proxy   # a socks:// value here breaks the download client
hf="$root/.venv-tools/bin/hf"
dest="$root/data/persian/manatts"
for attempt in $(seq 1 50); do
  echo "=== attempt $attempt ==="
  if "$hf" download MahtaFetrat/Mana-TTS --repo-type dataset --local-dir "$dest"; then
    echo "DOWNLOAD FINISHED"
    "$root/.venv-tools/bin/python" -I "$root/scripts/verify_manatts.py"
    exit $?
  fi
  echo "Interrupted, retrying in 30 seconds (Ctrl+C to stop)..."
  sleep 30
done
echo "Gave up after 50 attempts."
exit 1
