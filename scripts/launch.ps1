# ACE-Step Rust Native launcher (Windows).
# First run: opens the visible setup once (checkpoint download + build).
# Later runs: starts the Rust binary hidden (no CMD windows) and opens
# the Step 1 page in the browser.
param(
  [string]$ModelDir = "",
  [string]$OutputDir = "",
  [string]$Addr = "127.0.0.1:7860"
)
$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
if (-not $ModelDir) { $ModelDir = Join-Path $Root "models" }
if (-not $OutputDir) { $OutputDir = Join-Path $Root "outputs" }
$Exe = Join-Path $Root "target\release\studio.exe"
$Url = "http://$Addr/"

function Test-Health {
  try {
    $r = Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 -Uri "http://$Addr/health"
    return $r.StatusCode -eq 200
  } catch { return $false }
}

if (Test-Health) {
  Start-Process $Url
  exit 0
}

# First run (binary or checkpoint missing): visible setup, then continue.
$ready = $false
if (Test-Path $Exe) {
  & $Exe setup --model-dir $ModelDir | Out-Null
  $ready = ($LASTEXITCODE -eq 0)
}
if (-not $ready) {
  $setup = Join-Path $PSScriptRoot "setup.ps1"
  $p = Start-Process powershell -ArgumentList @(
    "-ExecutionPolicy", "Bypass", "-File", $setup,
    "-ModelDir", $ModelDir, "-OutputDir", $OutputDir, "-NoServe"
  ) -Wait -PassThru
  if ($p.ExitCode -ne 0) { exit $p.ExitCode }
}

New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null
$log = Join-Path $OutputDir "studio.log"
Start-Process -FilePath $Exe -ArgumentList @(
  "serve", "--addr", $Addr, "--model-dir", $ModelDir, "--output-dir", $OutputDir
) -WindowStyle Hidden -RedirectStandardOutput $log -RedirectStandardError $log

for ($i = 0; $i -lt 60; $i++) {
  if (Test-Health) { break }
  Start-Sleep -Milliseconds 500
}
Start-Process $Url
