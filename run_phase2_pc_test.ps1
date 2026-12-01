# Phase 2 PC hardware test — RTX 3060 / Windows 11
# Prereqs: Rust toolchain, CUDA 12.8 toolkit, checkpoint dir with locked files.
$ErrorActionPreference = "Stop"
$Ckpt = if ($args[0]) { $args[0] } else { "checkpoint" }

Write-Host "== GPU =="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

Write-Host "== Build (CUDA feature) =="
cargo build --release --features cuda

Write-Host "== Registry verify (SHA256) =="
.\target\release\verify_registry.exe $Ckpt

Write-Host "== Parity (CPU fixtures) =="
.\target\release\parity.exe $Ckpt fixtures

Write-Host "== Text2Music sample (measure VRAM + time) =="
$sw = [System.Diagnostics.Stopwatch]::StartNew()
.\target\release\text2music.exe --ckpt $Ckpt --caption "a calm piano melody" --lyrics "la la la" --duration 10 --seed 42 --out phase2_sample.wav
$sw.Stop()
Write-Host "Elapsed: $($sw.Elapsed.TotalSeconds)s"
nvidia-smi --query-gpu=memory.used --format=csv
Write-Host "Done. Send phase2_sample.wav + console log for hardware acceptance."
