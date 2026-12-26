# Phase-1 setup: environment and data readiness (M0)
#
# Run from the repository root on the RTX 5060 machine:
#   powershell -ExecutionPolicy Bypass -File .\scripts\setup_env.ps1
#
# Parameters:
#   -SkipEnv      skip conda environment creation
#   -SkipTorch    skip PyTorch installation
#   -TorchIndex   custom PyTorch wheel index (default cu128)
#
# NOTE: this file is intentionally ASCII-only. Chinese text inside .ps1 files
# gets mangled when the console codepage is 936, which breaks quote parsing.
# All Chinese documentation lives in README.md instead.

param(
    [switch]$SkipEnv,
    [switch]$SkipTorch,
    [string]$TorchIndex = "https://download.pytorch.org/whl/cu128",
    [string]$EnvName = "mars"
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Write-Host "Project root: $Root" -ForegroundColor Cyan

# ---------- 1. directory tree ----------
$dirs = @(
    "code\e1", "code\e2", "code\e3", "code\e4", "code\utils",
    "data\raw", "data\processed",
    "figs", "literature", "notes\papers", "notes\weekly", "docs", "scripts"
)
foreach ($d in $dirs) {
    $p = Join-Path $Root $d
    if (-not (Test-Path $p)) { New-Item -ItemType Directory -Path $p -Force | Out-Null }
}
Write-Host "[1/5] directory tree ready" -ForegroundColor Green

# ---------- 2. conda ----------
if (-not (Get-Command conda -ErrorAction SilentlyContinue)) {
    Write-Host "[X] conda not found. Install Miniconda first:" -ForegroundColor Red
    Write-Host "    https://docs.conda.io/en/latest/miniconda.html" -ForegroundColor Red
    exit 1
}
Write-Host "[2/5] conda found" -ForegroundColor Green

# ---------- 3. environment ----------
$pat1 = '^\s*{0}\s' -f [regex]::Escape($EnvName)
$pat2 = '\\{0}\s*$' -f [regex]::Escape($EnvName)
if (-not $SkipEnv) {
    $envs = (conda env list) -join "`n"
    if ($envs -match $pat1 -or $envs -match $pat2) {
        Write-Host "[3/5] env '$EnvName' already exists, skipping creation" -ForegroundColor Yellow
    } else {
        Write-Host "[3/5] creating env '$EnvName' (Python 3.11) ..." -ForegroundColor Green
        conda create -n $EnvName python=3.11 -y
        if ($LASTEXITCODE -ne 0) { throw "conda create failed" }
    }
} else {
    Write-Host "[3/5] skipped env creation" -ForegroundColor Yellow
}

# ---------- 4. PyTorch + scientific stack ----------
if (-not $SkipTorch) {
    Write-Host "[4/5] installing PyTorch from $TorchIndex ..." -ForegroundColor Green
    Write-Host "      about 2.5-3 GB, make sure there is enough disk space" -ForegroundColor DarkGray
    conda run -n $EnvName python -m pip install --upgrade pip
    conda run -n $EnvName python -m pip install torch --index-url $TorchIndex
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[warn] $TorchIndex failed, falling back to default PyPI" -ForegroundColor Yellow
        conda run -n $EnvName python -m pip install torch
    }
    conda run -n $EnvName python -m pip install -r (Join-Path $Root "requirements.txt")
} else {
    Write-Host "[4/5] skipped PyTorch installation" -ForegroundColor Yellow
    conda run -n $EnvName python -m pip install -r (Join-Path $Root "requirements.txt")
}

# ---------- 5. verify ----------
Write-Host "[5/5] running environment self-check ..." -ForegroundColor Green
conda run -n $EnvName python (Join-Path $Root "scripts\verify_env.py")

Write-Host ""
Write-Host "==== done ====" -ForegroundColor Cyan
Write-Host "next steps:" -ForegroundColor Cyan
Write-Host "  conda activate $EnvName"
Write-Host "  python scripts\download_insight.py --days 3"
Write-Host "  python scripts\download_papers.py"
Write-Host ""
Write-Host "If the self-check shows capability != (12, 0), or matmul fails with" -ForegroundColor Yellow
Write-Host "'no kernel image', reinstall with a newer CUDA index:" -ForegroundColor Yellow
Write-Host "  powershell -ExecutionPolicy Bypass -File .\scripts\setup_env.ps1 -SkipEnv -TorchIndex https://download.pytorch.org/whl/cu129" -ForegroundColor Yellow
