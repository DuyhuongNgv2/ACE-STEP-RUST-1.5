#!/bin/sh
set -e
cargo build --release
echo "Binary: target/release/studio"
