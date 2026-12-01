# Báo cáo Setup + Parity bài dài — ACE-Step Rust Native v1.1.0

Ngày: 2026-12-01
Tiêu chí nghiệm thu (người dùng chốt 2026-12-01): clone hệ Python sang hệ
Rust, không cần giống 1-1 từng file; Rust chạy thật không Python runtime,
cùng điều kiện đầu vào tạo bài hát hoạt động như bản gốc. RTX 3060 không
phải điều kiện nghiệm thu.

## 1. Setup chạy luôn

- Windows: bấm đúp `start.bat` (setup + mở Studio UI) hoặc `setup.bat`
  (chỉ setup). Linux: `./start.sh` hoặc `./scripts/setup.sh`.
- Lần đầu chạy: setup tải checkpoint Turbo đã khóa revision
  `19671f406d603126926c1b7e2adc169acbcade22` và LM 0.6B revision
  `148d8ea0225bdab342ee1ae3a354275ccd60ca80` từ Hugging Face vào thư mục
  model người dùng chọn (`--model-dir` / `-ModelDir`, mặc định `models/`
  cạnh repo), kiểm tra kích thước + SHA256 từng file theo
  `CHECKPOINT_LOCK_MANIFEST.md`, tải qua file `.part` có resume, lệch hash
  thì dừng. File đã khớp được tái dùng, không tải lại.
- Sau khi đủ file: setup build binary Rust nếu chưa có
  (`cargo build --release`), chạy `studio setup` + `studio verify`, rồi mở
  Studio UI tại `http://127.0.0.1:7860` bằng binary Rust.
- Weights không nằm trong gói zip; không hardcode ổ đĩa nào.
- Lệnh `studio setup --model-dir <thư mục>` kiểm tra trạng thái từng file
  đã khóa (OK/thiếu/lệch) mà không cần mạng.

Kiểm chứng setup trên Linux (máy build của Muse):

| Kiểm tra | Kết quả |
|---|---|
| `studio setup` trên checkpoint có sẵn | 13/13 OK (reuse), không tải lại |
| `scripts/setup.sh --no-serve` trên checkpoint có sẵn | PASS, setup done |
| `scripts/setup.sh --only vae/config.json` thư mục trống | Tải thật từ Hugging Face, SHA256 khớp, PASS |
| Test tự động `tests/setup_plan.rs` | 4/4 PASS (plan khớp registry, đúng revision khóa, thư mục trống báo thiếu, script không hardcode ổ đĩa) |

Windows: script `setup.ps1`/`start.bat`/`setup.bat` đã viết theo cùng bảng
khóa và được test tự động kiểm tra nội dung (revision + SHA256 + không
hardcode ổ đĩa), nhưng **chưa chạy trên Windows thật — Not verified**.
CUDA cũng chưa chạy trên GPU thật — Not verified.

## 2. Đối chiếu parity bài dài (~6 giây)

Mở rộng đoạn ngắn Phase 2 (T=20, ~0,8 giây) lên T=150 latent frames
(~6,0 giây ở 25Hz), cùng condition fixture, cùng nhiễu Philox seed 42,
cùng lịch 8 bước Euler shift3 + DCW double. Golden Reference sinh bằng
Python/numpy ngoài sản phẩm (`tools/gen_reference_long.py`), Rust chạy
`parity_long`.

| Đối chiếu | max_abs | RMS err | corr | Kết luận |
|---|---:|---:|---:|---|
| Latent T=150 [150,64] | 4.647e-3 | 1.216e-3 | 0.999999 | Đạt |
| Audio [2,288000] 48kHz stereo | 2.878e-3 | 2.954e-4 | 0.999996 | Đạt |

Ngưỡng: max_abs ≤ 2e-2 và corr ≥ 0.999 (đoạn ngắn Phase 2 đạt
3.173e-3 / 1.812e-3; bài dài sai số cùng bậc, không trôi tích lũy).
Kết luận: **LONG PARITY PASS** — Rust tạo latent và audio khớp bản gốc
trong cùng điều kiện ở độ dài ~6 giây.

## 3. Test toàn bộ

| Bộ test | Kết quả |
|---|---|
| `cargo build --release` | PASS (binary `studio`, `parity_long`, `final_test`) |
| `cargo test --release` | 7/7 PASS (3 smoke + 4 setup_plan) |
| `final_test` (checkpoint thật) | 7/7 PASS (catalog, resolve Turbo, registry SHA256 13 mục, tokenizer roundtrip, sampler SDE+CFG, VAE roundtrip RMS 0,3452, LoRA train loss 1,9969 → 0,1976) |
| `parity_long` | PASS (số đo ở mục 2) |
| Setup Linux (reuse + tải thật 1 file) | PASS |

## 4. Cách chạy

1. Giải nén gói zip, mở thư mục repo.
2. Windows: bấm đúp `start.bat`. Linux: `./start.sh`.
3. Lần đầu setup tự tải checkpoint (~8 GB) vào `models/`, kiểm tra SHA256,
   build và mở Studio UI tại `http://127.0.0.1:7860`. Các lần sau mở thẳng.
4. Muốn thư mục model khác: `scripts/setup.ps1 -ModelDir <thư mục>` hoặc
   `./scripts/setup.sh --model-dir <thư mục>`. Checkpoint ACE-Step đã có
   sẵn đúng revision khóa sẽ được tái dùng.

## 5. Phần chưa verified

- Chạy trên Windows thật (build `.exe`, `start.bat` đầu-cuối): Not verified.
- CUDA/GPU thật (tốc độ, VRAM): Not verified; bản CPU chạy được nhưng chậm.
- Parity toàn bộ tác vụ dài (Cover/Repaint/Extract/Lego/Complete/Flow-Edit)
  và huấn luyện DiT đầy đủ so với Python gốc: đã implement + test nội bộ,
  đối chiếu gốc từng tác vụ chưa verified. Chưa tuyên bố 100% Feature Parity.
