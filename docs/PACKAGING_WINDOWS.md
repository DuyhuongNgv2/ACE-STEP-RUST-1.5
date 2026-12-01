# Đóng gói Windows

```powershell
scripts\build_windows.ps1
scripts\run_studio.ps1
```

Gói test phần cứng: `run_final_pc_test.ps1` đo CUDA BF16, VRAM peak, thời
gian sinh nhạc và xuất WAV mẫu trên RTX 3060. Gửi lại console log, VRAM
peak, thời gian và file WAV để nghiệm thu. Ứng dụng chạy offline, không
Python runtime; chọn thư mục model/output bằng `--model-dir/--output-dir`.
