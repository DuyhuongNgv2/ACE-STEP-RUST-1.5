# Huấn luyện LoRA

`studio train-lora --model-dir models --dataset dataset --out outputs/adapter.safetensors`

- Dataset: thư mục WAV; loader resample 48kHz, VAE encode thành latent,
  cặp (frame, velocity proxy).
- Optimizer Adam, mixed precision (BF16 forward copy + FP32 master),
  chặn NaN/Inf loss/gradient, lưu adapter safetensors, resume từ adapter.
- Adapter nạp khi suy luận qua merge delta tại weight load (LoRA B@A,
  LoKR kronecker).
- Training Parity: cùng dataset/preprocessing/seed/config cho fixture;
  parity huấn luyện DiT đầy đủ so với Python gốc: Not verified (cần PC +
  torch reference). Nhãn phát hành tuân thủ Gate 9 trong báo cáo cuối.
