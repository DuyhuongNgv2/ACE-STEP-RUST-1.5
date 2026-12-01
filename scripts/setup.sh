#!/bin/sh
# ACE-Step Rust Native setup (Linux/macOS).
# First run: downloads the locked Turbo checkpoint into the model dir you
# choose, verifies SHA256, reuses files that already match, builds the Rust
# binary if needed, then opens Studio UI. Weights are never bundled.
set -eu

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODEL_DIR="${ACE_MODEL_DIR:-$ROOT/models}"
OUTPUT_DIR="${ACE_OUTPUT_DIR:-$ROOT/outputs}"
ONLY=""
SERVE=1
while [ $# -gt 0 ]; do
  case "$1" in
    --model-dir) MODEL_DIR="$2"; shift 2 ;;
    --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
    --only) ONLY="$2"; shift 2 ;;
    --no-serve) SERVE=0; shift ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

REV_MAIN="19671f406d603126926c1b7e2adc169acbcade22"
REV_LM="148d8ea0225bdab342ee1ae3a354275ccd60ca80"

# local_rel|url|bytes|sha256  (locked in CHECKPOINT_LOCK_MANIFEST.md)
ENTRIES="
acestep-v15-turbo/config.json|https://huggingface.co/ACE-Step/Ace-Step1.5/resolve/$REV_MAIN/acestep-v15-turbo/config.json|1968|74745ff704ea49164c3d2d1c99fc0670f3fc635a869f0aec2d1311e6a52d400a
acestep-v15-turbo/model.safetensors|https://huggingface.co/ACE-Step/Ace-Step1.5/resolve/$REV_MAIN/acestep-v15-turbo/model.safetensors|4787825604|3f6e0797fad420a39bd33979eb6e840e30989e34a3794e843d23b60ec6e422d7
acestep-v15-turbo/silence_latent.pt|https://huggingface.co/ACE-Step/Ace-Step1.5/resolve/$REV_MAIN/acestep-v15-turbo/silence_latent.pt|3841215|a778e9dd942f5e8b2c09c55370782d318834432b03dabbcdf70e6ed49ad6358b
vae/config.json|https://huggingface.co/ACE-Step/Ace-Step1.5/resolve/$REV_MAIN/vae/config.json|425|14e019904df567f26df750317a70e2bd08f9f8f3c40ff4a24c97d1cd3f20ccd2
vae/diffusion_pytorch_model.safetensors|https://huggingface.co/ACE-Step/Ace-Step1.5/resolve/$REV_MAIN/vae/diffusion_pytorch_model.safetensors|337431388|da17edb604c40deaf09e9b24974e590d1ca83a374070e5d0884cfa4bed9a99b0
Qwen3-Embedding-0.6B/config.json|https://huggingface.co/ACE-Step/Ace-Step1.5/resolve/$REV_MAIN/Qwen3-Embedding-0.6B/config.json|1359|bb23c1607cfe059a58d8f0196cf1cebb52082b1056b8e358a579da80a5759420
Qwen3-Embedding-0.6B/model.safetensors|https://huggingface.co/ACE-Step/Ace-Step1.5/resolve/$REV_MAIN/Qwen3-Embedding-0.6B/model.safetensors|1191586416|0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd
Qwen3-Embedding-0.6B/tokenizer.json|https://huggingface.co/ACE-Step/Ace-Step1.5/resolve/$REV_MAIN/Qwen3-Embedding-0.6B/tokenizer.json|11423705|def76fb086971c7867b829c23a26261e38d9d74e02139253b38aeb9df8b4b50a
Qwen3-Embedding-0.6B/tokenizer_config.json|https://huggingface.co/ACE-Step/Ace-Step1.5/resolve/$REV_MAIN/Qwen3-Embedding-0.6B/tokenizer_config.json|5404|443bfa629eb16387a12edbf92a76f6a6f10b2af3b53d87ba1550adfcf45f7fa0
acestep-5Hz-lm-0.6B/config.json|https://huggingface.co/ACE-Step/acestep-5Hz-lm-0.6B/resolve/$REV_LM/config.json|1386|873ca63808b74e1e008ab950114765553b898b489b9e077e80db83348a118384
acestep-5Hz-lm-0.6B/model.safetensors|https://huggingface.co/ACE-Step/acestep-5Hz-lm-0.6B/resolve/$REV_LM/model.safetensors|1325804024|5d92a60806e2e88c04de58ddc6dde93f2bc8f1336162b3ad5853886c9bcc6b82
acestep-5Hz-lm-0.6B/tokenizer.json|https://huggingface.co/ACE-Step/acestep-5Hz-lm-0.6B/resolve/$REV_LM/tokenizer.json|24321939|35af56c3f5cb3ea2cc578aa28a8937770981d504f183ac5c8c38baf4bbd4af4d
acestep-5Hz-lm-0.6B/tokenizer_config.json|https://huggingface.co/ACE-Step/acestep-5Hz-lm-0.6B/resolve/$REV_LM/tokenizer_config.json|14072925|6cd70cdd89425971794f5235562edcc608b0629a6c4686ae51a8b8c8b8ba5e95
"

sha_of() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1;
  else shasum -a 256 "$1" | cut -d' ' -f1; fi
}
size_of() { wc -c < "$1" | tr -d ' '; }

fetch() {
  url="$1"; dest="$2"; want_bytes="$3"; want_sha="$4"
  if [ -f "$dest" ] && [ "$(size_of "$dest")" = "$want_bytes" ] && [ "$(sha_of "$dest")" = "$want_sha" ]; then
    echo "reuse  $dest"
    return 0
  fi
  mkdir -p "$(dirname "$dest")"
  part="$dest.part"
  echo "fetch  $dest"
  if command -v curl >/dev/null 2>&1; then
    curl -L --fail --retry 3 -C - -o "$part" "$url"
  elif command -v wget >/dev/null 2>&1; then
    wget -c -O "$part" "$url"
  else
    echo "need curl or wget" >&2; exit 1
  fi
  got_bytes="$(size_of "$part")"; got_sha="$(sha_of "$part")"
  if [ "$got_bytes" != "$want_bytes" ] || [ "$got_sha" != "$want_sha" ]; then
    echo "SHA256 mismatch for $dest (bytes $got_bytes, sha $got_sha)" >&2
    exit 1
  fi
  mv "$part" "$dest"
}

mkdir -p "$MODEL_DIR" "$OUTPUT_DIR"
echo "$ENTRIES" | while IFS='|' read -r rel url bytes sha; do
  [ -n "$rel" ] || continue
  if [ -n "$ONLY" ] && [ "$rel" != "$ONLY" ]; then continue; fi
  fetch "$url" "$MODEL_DIR/$rel" "$bytes" "$sha"
done

BIN="$ROOT/target/release/studio"
if [ ! -x "$BIN" ]; then
  echo "building Rust binary (cargo build --release)..."
  (cd "$ROOT" && cargo build --release)
fi

if [ -z "$ONLY" ]; then
  "$BIN" setup --model-dir "$MODEL_DIR"
  "$BIN" verify --model-dir "$MODEL_DIR"
fi

if [ "$SERVE" = "1" ] && [ -z "$ONLY" ]; then
  echo "Studio UI: http://127.0.0.1:7860"
  exec "$BIN" serve --model-dir "$MODEL_DIR" --output-dir "$OUTPUT_DIR"
fi
echo "setup done: model dir $MODEL_DIR"
