# Final Test Report — ACE-Step Rust Native 1.0.0

Ngày: 2026-12-01. Máy build: Linux CPU-only, không GPU/Windows.

## Build thật

`cargo build --release --offline --locked --bin studio --bin final_test`
hoàn thành (6m21s), tạo binary Rust `studio` và `final_test`. Không Python
runtime/subprocess trong sản phẩm.

## Test nội bộ (final_test, checkpoint Turbo đã khóa)

```
[PASS] catalog 6 DiT + 3 LM
[PASS] resolve turbo turbo
[PASS] registry sha256 13 entries
[PASS] tokenizer roundtrip Hello world, this is a test!<|endoftext|>
[PASS] sampler sde+cfg finite
[PASS] vae roundtrip rms=0.3452 shape=[2, 1920]
[PASS] lora train+load loss 1.9969 -> 0.1976
TOTAL 7/7
```

`cargo test --test smoke`: 3 passed.

## Smoke binary Studio

Binary `studio serve` tự phục vụ Local Web UI: `GET /` HTTP 200,
`/api/health` ok, `/api/models` liệt kê checkpoint hiện diện. Pipeline
Text2Music CPU đã xuất WAV 48kHz stereo ở Phase 2 (2 giây, RMS 0.1708).

## Parity (Phase 2, CPU)

Tokenizer 10/10; Qwen hidden 1.917e-4; LM logits 1.984e-4; condition
7.439e-5; FSQ indices khớp tuyệt đối; DiT velocity 3.635e-3; VAE 7.093e-6;
E2E ngắn latent 3.173e-3, audio 1.812e-3.

## Not verified

CUDA BF16 runtime, VRAM peak, tốc độ RTX 3060, Windows build/run, parity
độ dài đầy đủ, parity huấn luyện DiT đầy đủ so với Python, revision đầy đủ
một số checkpoint XL/LM (xem MODEL_CATALOG_REPORT.md). Gói test PC:
`run_final_pc_test.ps1`.
