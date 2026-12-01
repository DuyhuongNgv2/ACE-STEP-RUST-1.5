#!/bin/sh
# ACE-Step Rust Native launcher (Linux).
# First run: visible setup (checkpoint download + build).
# Later runs: Rust binary in the background, Step 1 page opens in browser.
set -e
ROOT="$(cd "$(dirname "$0")" && pwd)"
MODEL_DIR="${1:-$ROOT/models}"
OUTPUT_DIR="${2:-$ROOT/outputs}"
ADDR="${ACE_ADDR:-127.0.0.1:7860}"
URL="http://$ADDR/"
EXE="$ROOT/target/release/studio"

healthy() { curl -fsS --max-time 2 "http://$ADDR/health" >/dev/null 2>&1; }

if healthy; then
  xdg-open "$URL" >/dev/null 2>&1 || echo "$URL"
  exit 0
fi

if [ ! -x "$EXE" ] || ! "$EXE" setup --model-dir "$MODEL_DIR" >/dev/null 2>&1; then
  sh "$ROOT/scripts/setup.sh" --model-dir "$MODEL_DIR" --output-dir "$OUTPUT_DIR" --no-serve
fi

mkdir -p "$OUTPUT_DIR"
nohup "$EXE" serve --addr "$ADDR" --model-dir "$MODEL_DIR" --output-dir "$OUTPUT_DIR" \
  >"$OUTPUT_DIR/studio.log" 2>&1 &

i=0
while [ $i -lt 60 ]; do
  healthy && break
  i=$((i + 1))
  sleep 0.5
done
xdg-open "$URL" >/dev/null 2>&1 || echo "Mở giao diện Bước 1 tại: $URL"
