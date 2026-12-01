# Kiến trúc

Pipeline: Qwen3 Text Encoder + LM 5Hz → Condition (Lyric/Timbre/Text) +
FSQ tokenizer/detokenizer → DiT (24 layers 2B / 32 layers XL, sliding-window
attention 128, rope_theta 1000000) → Flow Matching sampler (ODE/SDE,
APG/CFG/ADG, DCW) → Oobleck VAE decoder FP32 chunked → WAV 48kHz stereo.

Module: `registry` (SHA256 lock), `models` (catalog 2B/XL/LM + memory plan),
`safetensors` (loader streaming + cache chặn), `tokenizer` (BPE byte-level),
`qwen3` (encoder/LM), `condition` (condition + FSQ), `dit`, `sampler`,
`vae` (encode/decode), `tasks` (9 tác vụ), `lm_tasks`, `lora`
(inference + training), `studio_ui` (Local Web UI từ binary), `rng`
(Philox), `resample` (Sinc/Kaiser), `cuda_kernels` (cudarc, feature cuda).

Bộ nhớ: nạp/xả tuần tự LM → DiT → VAE, CPU offload cho XL/12GB, VAE decode
chia đoạn gối đầu, cache tensor chặn 384 MiB.
