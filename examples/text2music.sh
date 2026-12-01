#!/bin/sh
cargo run --release --bin studio -- generate --model-dir models \
  --task text2music --caption "a calm piano melody" --lyrics "la la la" \
  --duration 10 --seed 42
