# ACE-Step Rust Native setup (Windows).
# First run: downloads the locked Turbo checkpoint into the model dir you
# choose, verifies SHA256, reuses files that already match, builds the Rust
# binary if needed, then opens Studio UI. Weights are never bundled.
param(
  [string]$ModelDir = "",
  [string]$OutputDir = "",
  [string]$Only = "",
  [switch]$NoServe
)
$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
if (-not $ModelDir) { $ModelDir = Join-Path $Root "models" }
if (-not $OutputDir) { $OutputDir = Join-Path $Root "outputs" }

$RevMain = "19671f406d603126926c1b7e2adc169acbcade22"
$RevLm = "148d8ea0225bdab342ee1ae3a354275ccd60ca80"
$BaseMain = "https://huggingface.co/ACE-Step/Ace-Step1.5/resolve/$RevMain"
$BaseLm = "https://huggingface.co/ACE-Step/acestep-5Hz-lm-0.6B/resolve/$RevLm"

# local_rel, url, bytes, sha256 (locked in CHECKPOINT_LOCK_MANIFEST.md)
$Entries = @(
  @("acestep-v15-turbo/config.json", "$BaseMain/acestep-v15-turbo/config.json", 1968, "74745ff704ea49164c3d2d1c99fc0670f3fc635a869f0aec2d1311e6a52d400a"),
  @("acestep-v15-turbo/model.safetensors", "$BaseMain/acestep-v15-turbo/model.safetensors", 4787825604, "3f6e0797fad420a39bd33979eb6e840e30989e34a3794e843d23b60ec6e422d7"),
  @("acestep-v15-turbo/silence_latent.pt", "$BaseMain/acestep-v15-turbo/silence_latent.pt", 3841215, "a778e9dd942f5e8b2c09c55370782d318834432b03dabbcdf70e6ed49ad6358b"),
  @("vae/config.json", "$BaseMain/vae/config.json", 425, "14e019904df567f26df750317a70e2bd08f9f8f3c40ff4a24c97d1cd3f20ccd2"),
  @("vae/diffusion_pytorch_model.safetensors", "$BaseMain/vae/diffusion_pytorch_model.safetensors", 337431388, "da17edb604c40deaf09e9b24974e590d1ca83a374070e5d0884cfa4bed9a99b0"),
  @("Qwen3-Embedding-0.6B/config.json", "$BaseMain/Qwen3-Embedding-0.6B/config.json", 1359, "bb23c1607cfe059a58d8f0196cf1cebb52082b1056b8e358a579da80a5759420"),
  @("Qwen3-Embedding-0.6B/model.safetensors", "$BaseMain/Qwen3-Embedding-0.6B/model.safetensors", 1191586416, "0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd"),
  @("Qwen3-Embedding-0.6B/tokenizer.json", "$BaseMain/Qwen3-Embedding-0.6B/tokenizer.json", 11423705, "def76fb086971c7867b829c23a26261e38d9d74e02139253b38aeb9df8b4b50a"),
  @("Qwen3-Embedding-0.6B/tokenizer_config.json", "$BaseMain/Qwen3-Embedding-0.6B/tokenizer_config.json", 5404, "443bfa629eb16387a12edbf92a76f6a6f10b2af3b53d87ba1550adfcf45f7fa0"),
  @("acestep-5Hz-lm-0.6B/config.json", "$BaseLm/config.json", 1386, "873ca63808b74e1e008ab950114765553b898b489b9e077e80db83348a118384"),
  @("acestep-5Hz-lm-0.6B/model.safetensors", "$BaseLm/model.safetensors", 1325804024, "5d92a60806e2e88c04de58ddc6dde93f2bc8f1336162b3ad5853886c9bcc6b82"),
  @("acestep-5Hz-lm-0.6B/tokenizer.json", "$BaseLm/tokenizer.json", 24321939, "35af56c3f5cb3ea2cc578aa28a8937770981d504f183ac5c8c38baf4bbd4af4d"),
  @("acestep-5Hz-lm-0.6B/tokenizer_config.json", "$BaseLm/tokenizer_config.json", 14072925, "6cd70cdd89425971794f5235562edcc608b0629a6c4686ae51a8b8c8b8ba5e95")
)

function Test-LockedFile($Path, $Bytes, $Sha) {
  if (-not (Test-Path $Path)) { return $false }
  if ((Get-Item $Path).Length -ne $Bytes) { return $false }
  return ((Get-FileHash $Path -Algorithm SHA256).Hash.ToLower() -eq $Sha)
}

New-Item -ItemType Directory -Force $ModelDir | Out-Null
New-Item -ItemType Directory -Force $OutputDir | Out-Null

foreach ($e in $Entries) {
  $rel = $e[0]; $url = $e[1]; $bytes = $e[2]; $sha = $e[3]
  if ($Only -and $rel -ne $Only) { continue }
  $dest = Join-Path $ModelDir ($rel -replace "/", "\")
  if (Test-LockedFile $dest $bytes $sha) {
    Write-Host "reuse  $dest"
    continue
  }
  New-Item -ItemType Directory -Force (Split-Path $dest) | Out-Null
  $part = "$dest.part"
  Write-Host "fetch  $dest"
  if (Get-Command curl.exe -ErrorAction SilentlyContinue) {
    curl.exe -L --fail --retry 3 -C - -o $part $url
    if ($LASTEXITCODE -ne 0) { throw "download failed: $url" }
  } else {
    Invoke-WebRequest -Uri $url -OutFile $part
  }
  if (-not (Test-LockedFile $part $bytes $sha)) {
    throw "SHA256 mismatch for $dest"
  }
  Move-Item -Force $part $dest
}

$Bin = Join-Path $Root "target\release\studio.exe"
if (-not (Test-Path $Bin)) {
  Write-Host "building Rust binary (cargo build --release)..."
  Push-Location $Root
  cargo build --release
  Pop-Location
}

if (-not $Only) {
  & $Bin setup --model-dir $ModelDir
  if ($LASTEXITCODE -ne 0) { throw "setup check failed" }
  & $Bin verify --model-dir $ModelDir
  if ($LASTEXITCODE -ne 0) { throw "verify failed" }
}

if (-not $NoServe -and -not $Only) {
  Write-Host "Studio UI: http://127.0.0.1:7860"
  & $Bin serve --model-dir $ModelDir --output-dir $OutputDir
} else {
  Write-Host "setup done: model dir $ModelDir"
}
