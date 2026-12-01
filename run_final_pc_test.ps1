$ErrorActionPreference = "Stop"
cargo build --release --features cuda
.\target\release\studio.exe verify --model-dir models
$sw = [Diagnostics.Stopwatch]::StartNew()
.\target\release\studio.exe generate --model-dir models --output-dir outputs --task text2music --caption "a calm piano melody" --lyrics "la la la" --duration 10 --seed 42
$sw.Stop()
nvidia-smi --query-gpu=memory.used --format=csv
Write-Host "Elapsed seconds: $($sw.Elapsed.TotalSeconds)"
Write-Host "Send back: console log, VRAM peak, elapsed time, outputs\output.wav"
