param([string]$ModelDir = "models", [string]$OutputDir = "outputs")
& "$PSScriptRoot\..\target\release\studio.exe" serve --model-dir $ModelDir --output-dir $OutputDir
