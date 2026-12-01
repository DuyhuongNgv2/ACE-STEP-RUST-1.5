# Parity

Golden Reference: Python/numpy ngoài sản phẩm, fixture seed 42, baseline
source ca1e85fe9430179831e6bc6be790c332190a3866, checkpoint revision
19671f406d603126926c1b7e2adc169acbcade22.

Số đo Phase 2 (CPU): tokenizer khớp 10/10 câu cả hai model; Qwen hidden
max_abs 1.917e-4; LM logits 1.984e-4; condition 7.439e-5; FSQ indices khớp
tuyệt đối; DiT velocity 3.635e-3; VAE 7.093e-6; end-to-end ngắn latent
3.173e-3, audio 1.812e-3. Không tuyên bố bit-exact hay parity độ dài đầy đủ.

Gate 6–10 bổ sung kiểm thử nội bộ: registry SHA256, tokenizer roundtrip,
sampler SDE+CFG hữu hạn, VAE encode/decode roundtrip, LoRA train loss giảm +
nạp adapter. Chi tiết: FINAL_TEST_REPORT.md, FEATURE_PARITY_FINAL.md.
CUDA/VRAM/Windows: Not verified tại máy build, xem gói test PC.
