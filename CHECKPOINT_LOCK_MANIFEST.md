# Checkpoint Lock Manifest — Turbo 2B

Ngày khóa: 2026-12-01
Baseline source: `ca1e85fe9430179831e6bc6be790c332190a3866`

## Repo và revision

| Hạng mục | Giá trị |
|---|---|
| Repo Hugging Face | `ACE-Step/Ace-Step1.5` (API trả id `ACE-Music/Ace-Step1.5`) |
| Revision khóa | `19671f406d603126926c1b7e2adc169acbcade22` |
| License repo (cardData) | MIT |
| Thành phần Qwen3-Embedding-0.6B | Apache-2.0 theo upstream Qwen |
| Phân phối weights | Không phân phối; weights không nằm trong gói Gate 1 |

## File đã tải và SHA256

| File | Bytes | SHA256 | Cách xác minh |
|---|---:|---|---|
| `config.json` | 1968 | `74745ff704ea49164c3d2d1c99fc0670f3fc635a869f0aec2d1311e6a52d400a` | Tải local, sha256sum |
| `acestep-v15-turbo/config.json` | 1968 | `74745ff704ea49164c3d2d1c99fc0670f3fc635a869f0aec2d1311e6a52d400a` | Tải local, sha256sum |
| `vae/config.json` | 425 | `14e019904df567f26df750317a70e2bd08f9f8f3c40ff4a24c97d1cd3f20ccd2` | Tải local, sha256sum |
| `Qwen3-Embedding-0.6B/config.json` | 1359 | `bb23c1607cfe059a58d8f0196cf1cebb52082b1056b8e358a579da80a5759420` | Tải local, sha256sum |
| `Qwen3-Embedding-0.6B/tokenizer_config.json` | 5404 | `443bfa629eb16387a12edbf92a76f6a6f10b2af3b53d87ba1550adfcf45f7fa0` | Tải local, sha256sum |
| `acestep-v15-turbo/silence_latent.pt` | 3841215 | `a778e9dd942f5e8b2c09c55370782d318834432b03dabbcdf70e6ed49ad6358b` | Tải local, khớp LFS hash |
| `vae/diffusion_pytorch_model.safetensors` | 337431388 | `da17edb604c40deaf09e9b24974e590d1ca83a374070e5d0884cfa4bed9a99b0` | Tải local, khớp LFS hash |
| `acestep-v15-turbo/model.safetensors` | 4787825604 | `3f6e0797fad420a39bd33979eb6e840e30989e34a3794e843d23b60ec6e422d7` | Phase 2: tải local, sha256sum khớp |
| `Qwen3-Embedding-0.6B/model.safetensors` | 1191586416 | `0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd` | Phase 2: tải local, sha256sum khớp |
| `Qwen3-Embedding-0.6B/tokenizer.json` | 11423705 | `def76fb086971c7867b829c23a26261e38d9d74e02139253b38aeb9df8b4b50a` | Phase 2: tải local, sha256sum khớp |

## LM 0.6B (repo riêng, khóa ở Phase 2)

Repo `ACE-Step/acestep-5Hz-lm-0.6B`, revision `148d8ea0225bdab342ee1ae3a354275ccd60ca80`, license MIT.

| File | Bytes | SHA256 | Cách xác minh |
|---|---:|---|---|
| `acestep-5Hz-lm-0.6B/config.json` | 1386 | `873ca63808b74e1e008ab950114765553b898b489b9e077e80db83348a118384` | Tải local, sha256sum |
| `acestep-5Hz-lm-0.6B/model.safetensors` | 1325804024 | `5d92a60806e2e88c04de58ddc6dde93f2bc8f1336162b3ad5853886c9bcc6b82` | Tải local, sha256sum khớp LFS |
| `acestep-5Hz-lm-0.6B/tokenizer.json` | 24321939 | `35af56c3f5cb3ea2cc578aa28a8937770981d504f183ac5c8c38baf4bbd4af4d` | Tải local, khớp LFS |
| `acestep-5Hz-lm-0.6B/tokenizer_config.json` | 14072925 | `6cd70cdd89425971794f5235562edcc608b0629a6c4686ae51a8b8c8b8ba5e95` | Tải local, khớp LFS |

Registry Phase 2 (`verify_registry`) kiểm tra tự động toàn bộ các file trên và trả OK cho 13/13 mục đã đăng ký.

Lưu ý silence latent: file `silence_latent.pt` được khóa hash ở trên. Bản export `.bin` thử nghiệm ở Phase 2 cho giá trị không hữu hạn nên đã bị loại bỏ; runtime chỉ dùng `silence_latent.bin` khi mọi giá trị hữu hạn, ngược lại dùng latent 0 an toàn cho timbre/src fallback.

## Keys và config đã xác minh từ checkpoint thật

- DiT `model.safetensors`: header 80.560 bytes, 677 tensor, dtype BF16. Ví dụ keys thật: `decoder.condition_embedder.weight [2048,2048]`, `decoder.layers.0.cross_attn.k_norm.weight [128]`, `decoder.layers.0.cross_attn.q_proj/k_proj/o_proj`.
- VAE `diffusion_pytorch_model.safetensors`: 365 tensor BF16; danh sách đầy đủ ở `checkpoint-lock/vae_keys.txt`.
- Turbo config thật: hidden_size 2048, 24 layers, 16 heads, 8 KV heads, head_dim 128, in_channels 192, patch_size 2, text_hidden_dim 1024, audio_acoustic_hidden_dim 64, FSQ levels [8,8,8,5,5,5], fsq_dim 2048, rms_norm_eps 1e-6, **rope_theta 1000000**, sliding_window 128, dtype bfloat16, is_turbo true.
- VAE config: AutoencoderOobleck, sampling_rate 48000, audio_channels 2, decoder_input_channels 64.
- Qwen3 config: hidden_size 1024, 28 layers, rope_theta 1000000, tie_word_embeddings true.

Lưu ý: fixture RoPE của Gate 1 dùng theta 10000 để kiểm operator độc lập; Gate 2 phải dùng rope_theta 1000000 của checkpoint thật.

## Fixture từ weights thật

- `ckpt_rms_*`: RMSNorm với `decoder.layers.0.cross_attn.k_norm.weight` thật.
- `ckpt_conv_*`: Conv1d với lát cắt `decoder.block.0.res_unit1.conv1.weight_v` của VAE thật.
- Cả hai đạt parity ≤ 2.384e-7 (xem `GATE1_TEST_RESULTS.md`).

## Quy tắc khóa

Mọi lần dùng checkpoint ở Gate sau phải đúng revision trên và SHA256 khớp bảng này; lệch hash thì dừng. Đổi revision phải tạo manifest version mới và phê duyệt lại.
