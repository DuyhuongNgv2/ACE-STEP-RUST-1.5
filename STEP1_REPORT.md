# ACE-Step Rust Native v1.2.0 — Giao diện Bước 1

Ngày: 2026-12-01. Máy kiểm chứng: Linux CPU-only, không GPU/Windows.

## Giao diện Bước 1 trong hệ Rust

- Trang Bước 1 tạo nhạc tại `GET /` do binary Rust phục vụ: mô tả nhạc,
  lời bài hát, thời lượng, số bản, ngôn ngữ hát, seed, tùy chọn nâng cao
  (DiT/LM/steps), nút Tạo nhạc, trạng thái job, trình phát và nút tải WAV.
- Nền giao diện: panel Bước 1 của LyricWave v0.39 (client
  `src/10b_acestep.js` thích ứng). Chỉ Bước 1, không kèm Bước 2 video
  lyric. Không chép code ace-step-ui.
- Hợp đồng client chạy thẳng vào Rust cùng máy, thay dịch vụ Python cổng
  8001: `GET /health`, `POST /release_task`, `POST /query_result`,
  `GET /v1/audio?path=...`, thêm `GET /api/jobs/<id>`. Job được theo dõi
  thật (running/succeeded/failed), file kết quả là `<job_id>.wav` trong
  thư mục đầu ra, tải qua `/v1/audio` chỉ nhận tên file WAV trong thư mục
  đầu ra.

## Khởi động gọn

- Windows: bấm đúp `start.bat` — binary Rust chạy ẩn cửa sổ CMD, tự mở
  trình duyệt vào giao diện Bước 1. Lần chạy đầu setup hiện cửa sổ để tải
  checkpoint và build.
- Linux: `./start.sh` — binary chạy nền, tự mở trình duyệt.

## Kiểm chứng

- `cargo build --release`: PASS.
- `cargo test`: PASS (gồm test hợp đồng Bước 1: health alias, release
  không pipeline trả 503, query task lạ báo running, audio chặn path xấu).
- `final_test`: 7/7 PASS.
- HTTP thật: `GET /health` trả ok; `GET /` chứa trang "Bước 1 — Tạo nhạc";
  `POST /release_task` trả `task_id` job-000001.
- Tạo bài đầu-cuối trên CPU (Turbo 2B, LM none, steps 1, 2 giây):
  query_result báo succeeded sau 423 giây; tải qua `/v1/audio` được WAV
  376 KB, 2 kênh, 48000 Hz, 96000 frames, đúng 2.0 giây.

## Chưa verified

- Chạy đầu-cuối trên Windows thật (script ẩn CMD đã viết và test nội dung
  trên Linux, chưa chạy trên Windows).
- CUDA/GPU thật: chưa đo.
