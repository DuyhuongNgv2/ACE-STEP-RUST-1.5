# ACE-Step 1.5 — Báo cáo catalog model (ACE-Step Rust Native)

Ngày lập: 2026-12-01. Phạm vi: tra cứu metadata trên trang Hugging Face chính thức và README chính thức của ACE-Step 1.5. **Không tải weights.**

File máy đọc kèm theo: `models_catalog.json` (11 mục).

## Quy ước verified

- `verified: true` = repo, revision, license, config và task support đều có bằng chứng trực tiếp (trang chính thức đã mở/đọc, hoặc dữ kiện đã được xác thực sẵn trong ngữ cảnh nhiệm vụ).
- `verified: false` = vẫn còn ít nhất một mục **Not verified** (nêu rõ trong `notes` của JSON và mục "Chưa xác thực" dưới đây). Các giá trị còn lại của mục đó vẫn có bằng chứng như ghi chú.

## Đã xác thực (verified: true)

### 1. acestep-v15-turbo (DiT 2B)
- Repo/folder: `ACE-Step/Ace-Step1.5` / `acestep-v15-turbo`, revision `19671f406d603126926c1b7e2adc169acbcade22`, MIT.
- Config: hidden 2048, layers 24, heads 16, kv_heads 8, head_dim 128, intermediate 6144, rope_theta 1000000, sliding_window 128 (đọc trực tiếp config.json chính thức).
- Tasks: text2music, cover, repaint. **Không** extract/lego/complete. Turbo 8 steps, không CFG.

### 2. acestep-5Hz-lm-1.7B (LM mặc định)
- Nằm trong repo chính `ACE-Step/Ace-Step1.5`, folder `acestep-5Hz-lm-1.7B`, cùng revision với repo chính, MIT (bản fine-tune của ACE; base Qwen3-1.7B là Apache-2.0).
- Config: hidden 2048, layers 28, heads 16, kv_heads 8, head_dim 128, intermediate 6144, rope_theta 1000000, sliding_window null, vocab_size 217204.
- Tasks: cot_metas, query_rewrite, audio_understanding (Medium), composition (Medium), copy_melody (Medium).

### 3. Qwen3-Embedding-0.6B (text encoder)
- Nằm trong repo chính, folder `Qwen3-Embedding-0.6B`, Apache-2.0 (Qwen).
- Config: hidden 1024, layers 28, heads 16, kv_heads 8, head_dim 128, intermediate 3072, rope_theta 1000000, sliding_window null, vocab_size 151669.
- Tasks: text_embedding, lyric_embedding.

## Đã xác thực một phần (verified: false — xem mục chưa xác thực)

| Model | Repo | Config chính | Tasks |
|---|---|---|---|
| acestep-v15-base | ACE-Step/acestep-v15-base | 2048 / 24 / 16 / kv 8 / 128 / 6144 / rope 1e6 / SW 128 | text2music, cover, repaint, **extract, lego, complete** |
| acestep-v15-sft | ACE-Step/acestep-v15-sft | như base | text2music, cover, repaint |
| acestep-v15-xl-turbo | ACE-Step/acestep-v15-xl-turbo | 2560 / 32 / 32 / kv 8 / 128 / 9728 / rope 1e6 / SW 128 | text2music, cover, repaint |
| acestep-v15-xl-base | ACE-Step/acestep-v15-xl-base | 2560 / 32 / 32 / kv 8 / 128 / 9728 (rope/SW: Not verified trực tiếp) | text2music, cover, repaint, **extract, lego, complete** |
| acestep-v15-xl-sft | ACE-Step/acestep-v15-xl-sft | 2560 / 32 / 32 / kv 8 / 128 / 9728 / rope 1e6 / SW 128 | text2music, cover, repaint |
| acestep-5Hz-lm-0.6B | ACE-Step/acestep-5Hz-lm-0.6B | 1024 / 28 / 16 / kv 8 / 128 / 3072 (kích thước Qwen3-0.6B; Not verified trực tiếp) | cot_metas, query_rewrite, audio_understanding, composition, copy_melody (Weak) |
| acestep-5Hz-lm-4B | ACE-Step/acestep-5Hz-lm-4B | 2560 / 36 / 32 / kv 8 / 128 / 9728 / rope 1e6 / SW null, vocab 217204 | như LM 1.7B nhưng mức Strong |
| vae (Oobleck) | ACE-Step/Ace-Step1.5 / vae | Không áp dụng trường transformer; 48 kHz stereo, latent 25 Hz, 64 kênh acoustic | audio_encode, audio_decode |

Điểm task quan trọng đã xác thực từ Model Zoo chính thức: **chỉ Base và XL Base có extract/lego/complete**; SFT/Turbo (cả 2B và XL) không có. DiT 2B: base/sft 50 steps có CFG, turbo 8 steps không CFG. XL: xl-base/xl-sft 50 steps có CFG, xl-turbo 8 steps không CFG. Encoder của XL: hidden 2048, 8 layers (khác decoder 2560/32).

## Chưa xác thực (Not verified)

1. **Revision đầy đủ (commit hash) của các repo độc lập** — base `e432212fec32b8965a14ffa57ae653438d6abd14`, sft `c410d249e71ea9385a7b586865e65b1473e1098d`, xl-turbo `d4a0b288b83ebb7e25a8c0b32c573c22e134e8ee`, xl-base `220c1166efbdd9583eafcb12eb160594bbfcb241`, xl-sft `d06de46b4622f781cf07f4a013a67d591ca52819`, LM 4B `0a3ec94b557aea7d508da38b31cfe7341f6ff737`: lấy từ danh sách pin của bên thứ ba (thepatch/acestep-1.5-mlx, einaux/acentaur-mlx-models, echomom bundle, mere.run), chưa đối chiếu trực tiếp với lịch sử commit chính thức trên HF trong lần tra cứu này. Riêng base có hash ngắn `e432212` xuất hiện trên file chính thức, khớp phần đầu hash đầy đủ.
2. **License MIT của acestep-v15-base và acestep-5Hz-lm-4B**: chưa đọc trực tiếp metadata `license: mit` trên README của hai repo này (dự án ACE-Step 1.5 là MIT; các repo sft/xl-* đã đọc được `license: mit` trực tiếp).
3. **Config của LM 0.6B**: mới thấy danh sách file (config.json 1.39 kB), chưa đọc nội dung; các số trong JSON là kích thước Qwen3-0.6B gốc. Cần mở config.json để chốt vocab_size và từng trường.
4. **rope_theta / sliding_window của xl-base**: đoạn config lấy được bị cắt ở phần cuối và lần mở trang trực tiếp bị timeout; giá trị 1000000 / 128 lấy từ xl-turbo và xl-sft cùng họ XL.
5. **vae/config.json**: chưa lấy được nội dung; các trường transformer để null, thông tin 48 kHz / 25 Hz / 64 kênh lấy từ tài liệu Diffusers chính thức và config DiT.
6. **Revision upstream của Qwen** (`97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`): chỉ có nguồn bên thứ ba; bản đóng gói trong ACE-Step được pin bởi revision repo chính.

## Bằng chứng (evidence URLs)

- Model Zoo, tasks, license dự án: https://raw.githubusercontent.com/ace-step/ACE-Step-1.5/main/README.md
- XL SFT (trang chính thức): https://huggingface.co/ACE-Step/acestep-v15-xl-sft
- XL Turbo (trang chính thức): https://huggingface.co/ACE-Step/acestep-v15-xl-turbo
- XL Base (trang chính thức): https://huggingface.co/ACE-Step/acestep-v15-xl-base
- Config Turbo 2B: https://huggingface.co/ACE-Step/Ace-Step1.5/blob/main/acestep-v15-turbo/config.json
- Config Base 2B: https://huggingface.co/ACE-Step/acestep-v15-base/blob/main/config.json
- Config SFT 2B: https://huggingface.co/ACE-Step/acestep-v15-sft/blob/main/config.json
- README SFT 2B (license mit): https://huggingface.co/ACE-Step/acestep-v15-sft/blob/main/README.md
- Config XL Turbo: https://huggingface.co/ACE-Step/acestep-v15-xl-turbo/blob/main/config.json
- Config XL SFT: https://huggingface.co/ACE-Step/acestep-v15-xl-sft/blob/main/config.json
- README XL SFT (license mit): https://huggingface.co/ACE-Step/acestep-v15-xl-sft/blob/main/README.md
- Config XL Base: https://huggingface.co/ACE-Step/acestep-v15-xl-base/blob/main/config.json
- README XL Base (license mit): https://huggingface.co/ACE-Step/acestep-v15-xl-base/blob/main/README.md
- README XL Turbo (license mit): https://huggingface.co/ACE-Step/acestep-v15-xl-turbo/blob/main/README.md
- Config LM 1.7B: https://huggingface.co/ACE-Step/Ace-Step1.5/blob/main/acestep-5Hz-lm-1.7B/config.json
- Config LM 4B: https://huggingface.co/ACE-Step/acestep-5Hz-lm-4B/blob/main/config.json
- LM 0.6B (danh sách file): https://huggingface.co/ACE-Step/acestep-5Hz-lm-0.6B/tree/main
- Config text encoder (Qwen3-Embedding-0.6B): https://huggingface.co/ACE-Step/acestep-v15-xl-turbo-diffusers/blob/main/text_encoder/config.json
- Tài liệu transformer Diffusers: https://huggingface.co/docs/diffusers/v0.42.0/en/api/models/ace_step_transformer
- Nguồn pin revision (bên thứ ba, dùng cho mục Not verified 1): https://huggingface.co/thepatch/acestep-1.5-mlx ; https://huggingface.co/einaux/acentaur-mlx-models ; https://huggingface.co/echomom/echomom-acestep-v15-xl-sft-4b ; https://docs.mere.run/runtime/acestep-validation

## Lưu ý cho bản Rust

- DiT 2B và XL dùng chung kiểu attention: xen kẽ sliding_attention/full_attention, sliding_window 128, GQA kv_heads 8, head_dim 128, rope_theta 1000000. XL khác ở hidden 2560, 32 layers, 32 heads, intermediate 9728, encoder riêng hidden 2048.
- LM 5Hz là Qwen3 causal với vocab mở rộng 217204 (đã xác thực ở 1.7B và 4B); LM 0.6B cần chốt vocab từ config thật trước khi hard-code.
- Trước khi pin revision vào code phát hành, nên đối chiếu các hash ở mục Not verified 1 với trang commits chính thức của từng repo.
