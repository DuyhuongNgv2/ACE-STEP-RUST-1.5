#!/bin/sh
exec "$(dirname "$0")/../target/release/studio" serve --model-dir "${1:-models}" --output-dir "${2:-outputs}"
