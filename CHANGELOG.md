# Changelog

## v1.2.0 — 2026-12-01

- Giao diện Bước 1 tạo nhạc (panel Bước 1 của LyricWave v0.39, client
  `src/10b_acestep.js` thích ứng) chạy ngay trong binary Rust: trang Bước 1
  tại `/`, hợp đồng client `/health`, `/release_task`, `/query_result`,
  `/v1/audio`, trạng thái job `/api/jobs/<id>`. Chỉ Bước 1, không kèm
  Bước 2 video lyric. Không chép code ace-step-ui.
- Khởi động gọn: `start.bat` chạy binary ẩn cửa sổ CMD và tự mở trình
  duyệt (setup hiện cửa sổ ở lần chạy đầu); `start.sh` chạy nền tương tự.

## 1.0.0 — 2026-12-01
- Full Completion Gates 6–10: model ecosystem 2B/XL/LM, music tasks
  (Text2Music/Cover/Repaint/Extract/Lego/Complete/Flow-Edit/Retake/Remix),
  LM text capabilities, LoRA/LoKR inference + native LoRA training,
  Studio Local Web UI, standalone packaging.
- Phase 2: End-to-End Text2Music Turbo 2B (Qwen3 + LM 0.6B → Condition/FSQ
  → DiT 24 layers → VAE 48kHz stereo WAV), tokenizer/seed parity.
- Gate 1: operator prototypes + backend benchmark (Candle conditional).
- Gate 0: source audit at baseline ca1e85fe9430179831e6bc6be790c332190a3866.

## v1.1.0 — 2026-12-01

- Setup chạy luôn: start.bat/setup.bat/scripts/setup.ps1 (Windows) và start.sh/scripts/setup.sh (Linux) tải checkpoint Turbo đã khóa revision, kiểm tra SHA256, tái dùng file đã khớp, build Rust và mở Studio UI. Lệnh `studio setup` kiểm tra trạng thái file đã khóa.
- Parity bài dài T=150 (~6 giây): latent max_abs 4.647e-3, audio max_abs 2.878e-3, corr ≥ 0.999996 — PASS.
- Báo cáo: SETUP_REPORT.md.
