# ACE-Step Rust Native

Bản viết lại ACE-Step 1.5 bằng Rust: runtime và pipeline suy luận chạy hoàn toàn
bằng Rust, không Python runtime, không PyTorch, không ONNX Runtime, không
subprocess ẩn. Model weights gốc ACE-Step 1.5 được giữ nguyên và nạp trực tiếp
từ safetensors.

## Tính năng

- Model: DiT 2B (turbo/base/sft), XL 4B (xl-turbo/xl-base/xl-sft), LM 5Hz
  (0.6B/1.7B/4B), Qwen3-Embedding-0.6B, Oobleck VAE.
- Tác vụ: Text2Music, Cover, Repaint, Extract, Lego, Complete, Flow-Edit,
  Retake, Remix (Extract/Lego/Complete cần checkpoint Base/XL Base).
- Sampler: ODE/SDE, custom timesteps, APG/CFG/ADG, DCW 4 mode
  (low/high/double/pix), Philox RNG theo seed, resampler Sinc/Kaiser 48kHz.
- Độ chính xác: DiT BF16; sampler/APG/DCW và VAE decoder FP32; VAE decode
  chia đoạn gối đầu.
- LM: sinh audio code, audio understanding, create/format sample, sinh
  lời/metadata tự động.
- LoRA/LoKR: nạp adapter khi suy luận; huấn luyện LoRA native bằng Rust
  (dataset WAV, Adam, mixed precision, lưu/tiếp tục checkpoint).
- Studio: Local Web UI phục vụ trực tiếp từ binary Rust tại
  `http://127.0.0.1:7860`, chọn thư mục model/output tùy ý, chạy offline.

## Cài đặt và chạy luôn (setup)

Yêu cầu: Rust stable (rustup), Windows hoặc Linux. GPU NVIDIA + CUDA
toolkit cho đường CUDA (tùy chọn, feature `cuda`); không bắt buộc một mẫu
GPU cụ thể.

Lần đầu chạy, setup tự tải checkpoint Turbo đã khóa revision
`19671f406d603126926c1b7e2adc169acbcade22` (và LM 0.6B revision
`148d8ea0225bdab342ee1ae3a354275ccd60ca80`) vào thư mục model bạn chọn,
kiểm tra SHA256 từng file, tái dùng file đã khớp không tải lại, build binary
Rust nếu chưa có, rồi mở Studio UI:

- Windows: bấm đúp `start.bat` (hoặc `setup.bat` để chỉ setup;
  `scripts/setup.ps1 -ModelDir <thư mục>` để chọn thư mục model).
- Linux: `./start.sh` (hoặc `./scripts/setup.sh --model-dir <thư mục>`).

Weights không nằm trong gói zip. Lệnh `studio setup --model-dir <thư mục>`
chỉ kiểm tra trạng thái file đã khóa (OK/thiếu/lệch hash) mà không tải.
Revision và SHA256 nằm trong `CHECKPOINT_LOCK_MANIFEST.md`; lệch hash thì
setup dừng.

## Chạy

```bash
cargo run --release --bin studio -- serve --model-dir models --output-dir outputs
cargo run --release --bin studio -- generate --model-dir models \
  --task text2music --caption "a calm piano melody" --lyrics "la la la" \
  --duration 10 --seed 42
cargo run --release --bin studio -- train-lora --model-dir models \
  --dataset dataset --out outputs/adapter.safetensors
```

Windows: `scripts/build_windows.ps1`, `scripts/run_studio.ps1`.
Linux: `scripts/build_linux.sh`, `scripts/run_studio.sh`.

## Giới hạn phần cứng

- Không yêu cầu một mẫu GPU cụ thể; cấu hình theo VRAM như repo gốc
  (DiT-only ở VRAM thấp, thêm LM khi VRAM cao hơn). XL 4B cần CPU offload +
  nạp/xả tuần tự LM → DiT → VAE và VAE chunked.
- Số đo CUDA/VRAM/Windows phải lấy từ máy Windows thật; bản CPU chạy được
  nhưng chậm. Phần chưa chạy trên Windows thật ghi Not verified.
- Trạng thái parity từng tính năng: `docs/PARITY.md`,
  `FEATURE_PARITY_FINAL.md`. Mục chưa có bằng chứng ghi Not verified.

## Giấy phép

MIT (xem `LICENSE`). Model weights theo giấy phép từng checkpoint
(ACE-Step MIT, Qwen3-Embedding Apache-2.0), không phân phối kèm repo.
