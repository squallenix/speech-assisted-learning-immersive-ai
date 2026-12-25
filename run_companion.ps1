# Local Study Companion — Portable Windows Launcher
# Keeps all caches, temp files, models, and data inside the workspace directory (never C:\).
param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$AppArgs
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

$env:PIP_CACHE_DIR = Join-Path $Root ".cache\pip"
$env:XDG_CACHE_HOME = Join-Path $Root ".cache\xdg"
$env:HF_HOME = Join-Path $Root "models\huggingface"
$env:HUGGINGFACE_HUB_CACHE = Join-Path $Root "models\huggingface\hub"
$env:FASTEMBED_CACHE_PATH = Join-Path $Root "models\fastembed"
$env:TORCH_HOME = Join-Path $Root "models\torch"
$env:TEMP = Join-Path $Root ".cache\tmp"
$env:TMP = Join-Path $Root ".cache\tmp"

foreach ($dir in @($env:PIP_CACHE_DIR, $env:XDG_CACHE_HOME, $env:HF_HOME, $env:HUGGINGFACE_HUB_CACHE, $env:FASTEMBED_CACHE_PATH, $env:TORCH_HOME, $env:TEMP)) {
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
}

$VenvPython = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    Write-Error "Virtual environment not found at $VenvPython. Create it with 'python -m venv .venv' first."
    exit 1
}

& $VenvPython (Join-Path $Root "app.py") @AppArgs
exit $LASTEXITCODE
