$ErrorActionPreference = "Stop"
cargo build --release --features cuda
Write-Host "Binary: target\release\studio.exe"
