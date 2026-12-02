# Shadow Test Report — ACE-STEP-RUST-1.5 (cách Anthropic)

Ngày: 2026-12-02. Máy kiểm chứng: Linux CPU-only (1.5 CPU), không GPU/Windows.
Phương pháp theo Anthropic "Migrating our Messages API to Rust" (2026-11-25):
hệ Python gốc làm oracle, chạy song song hai hệ, so từng bước
(checkpointing), gom lệch theo fingerprint, sửa trong Rust, test lại.

Baseline Python: `ca1e85fe9430179831e6bc6be790c332190a3866`.
Checkpoint Turbo revision: `19671f406d603126926c1b7e2adc169acbcade22`.

## Oracle và harness

- Oracle: `tools/shadow_oracle.py` — bản tham chiếu numpy của các module
  ACE-Step chính thức chạy trên đúng weights đã khóa, chạy ngoài sản phẩm.
  Giới hạn: đây không phải runtime PyTorch gốc; số đo là so với bản tham
  chiếu số học f32 của cùng kiến trúc/weights.
- Harness Rust: `src/bin/shadow.rs` — chạy từng bước và so với fixture oracle:
  Token IDs (khớp tuyệt đối), text hidden, lyric embedding, condition,
  FSQ indices (khớp tuyệt đối), FSQ quantized, DiT velocity từng bước
  sampler (8 bước), latent cuối, audio. Ngưỡng: hidden/condition ≤ 2e-3,
  velocity/latent/audio ≤ 1e-2 (max_abs).
- 7 trường hợp: base_en, vi_song (tiếng Việt), instrumental,
  special_chars (emoji/ký tự đặc biệt/số), long_lyrics (lời dài, T=40),
  empty_lyrics (lời rỗng), whitespace (khoảng trắng/tab). Seed và T khác nhau.

## Kết quả trước sửa: 6/7 khớp

| Trường hợp | Bước lệch đầu tiên | velocity max | latent max | audio max | Kết luận |
|---|---|---|---|---|---|
| base_en | — | 8.454e-3 | 3.416e-3 | 3.074e-3 | MATCH |
| vi_song | dit_velocity bước 5 | 1.309e-2 | 3.716e-3 | 3.777e-3 | DIVERGE |
| instrumental | — | ≤1e-2 | ≤1e-2 | ≤1e-2 | MATCH |
| special_chars | — | 5.301e-3 | 3.023e-3 | 5.429e-3 | MATCH |
| long_lyrics | — | 6.504e-3 | 1.964e-3 | 3.014e-4 | MATCH |
| empty_lyrics | — | 3.951e-3 | 1.685e-3 | 2.098e-3 | MATCH |
| whitespace | — | 4.109e-3 | 2.137e-3 | 1.696e-4 | MATCH |

Token IDs khớp tuyệt đối 7/7 (kể cả emoji, tiếng Việt, lời rỗng).
FSQ indices khớp tuyệt đối 7/7.

## Fingerprint và phân tích

Một fingerprint duy nhất: `dit_velocity:<=1e-1` (1/7 trường hợp, vi_song).
Đặc điểm: các bước trước khớp sát (condition 3.281e-4), velocity chỉ vượt
ngưỡng ở bước sampler 5, còn latent và audio cuối vẫn đạt (corr 0.999998 /
0.999992). Đây là trôi số học tích lũy giữa hai cách cộng f32 (tuần tự trong
Rust so với cộng theo khối của BLAS), không phải lỗi logic: lỗi logic sẽ lộ
ở bước đầu hoặc ở condition/velocity bước 0.

## Sửa trong Rust

- `src/ops.rs`: tích lũy f64 cho các phép cộng dài trong `rms_norm`
  (trung bình bình phương) và `attention` (tích vô hướng, tổng softmax,
  cộng đầu ra). Không sửa test/ngưỡng để cho qua.
- Thử thêm nhân ma trận tích lũy f64: không cải thiện thêm (1.208e-2) và
  chậm hơn rõ rệt nên không giữ.
- Test hồi quy mới: `tests/shadow_regression.rs` (2 test khóa độ chính xác
  tích lũy f64 so với tham chiếu f64 trên dữ liệu dải động rộng).

## Kết quả sau sửa: 6/7 khớp nghiêm ngặt, đầu ra cuối đạt 7/7

| Trường hợp | velocity max | latent max | audio max | Kết luận |
|---|---|---|---|---|
| base_en | ≤1e-2 | ≤1e-2 | ≤1e-2 | MATCH |
| vi_song | 1.198e-2 (bước 5) | 3.812e-3 | 3.444e-3 | DIVERGE nhẹ |
| instrumental | 4.073e-3 | 2.097e-3 | 1.834e-3 | MATCH |
| special_chars | 5.267e-3 | 3.025e-3 | 5.376e-3 | MATCH |
| long_lyrics | 6.524e-3 | 1.986e-3 | 3.046e-4 | MATCH |
| empty_lyrics | 3.937e-3 | 1.686e-3 | 2.079e-3 | MATCH |
| whitespace | 4.037e-3 | 2.102e-3 | 1.640e-4 | MATCH |

vi_song: velocity giảm 1.309e-2 → 1.198e-2 sau sửa, vẫn trên ngưỡng nghiêm
ngặt 1e-2 ở một bước trung gian; latent corr 0.999998 và audio corr
0.999992 vẫn đạt. Không tuyên bố khớp tuyệt đối: lệch trung gian còn lại là
khác biệt thứ tự cộng f32 giữa Candle và BLAS, bản PyTorch BF16 gốc trên GPU
cũng không khớp bit-wise với tham chiếu f32 này.

## Test hồi quy

- `cargo test --release`: toàn bộ PASS (gồm 2 test shadow_regression mới).
- `final_test`: 7/7 PASS.

## Phạm vi chưa test

- Oracle là bản tham chiếu numpy, chưa chạy runtime PyTorch gốc làm oracle.
- Chỉ Text2Music Turbo, T=20/40 (0.8–1.6 giây latent); chưa shadow bài dài
  đầy đủ, chưa shadow đường sinh mã LM (FSQ test bằng đầu vào tổng hợp),
  chưa shadow Cover/Repaint/Extract/Lego/Complete và LoRA training.
- Windows/CUDA/GPU thật: chưa verified.
