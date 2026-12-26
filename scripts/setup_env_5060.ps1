# 在 RTX 5060（Blackwell / sm_120）机器上配置本项目环境
#
# 用法（在仓库根目录，PowerShell）：
#   powershell -ExecutionPolicy Bypass -File .\scripts\setup_env_5060.ps1
#   powershell -ExecutionPolicy Bypass -File .\scripts\setup_env_5060.ps1 -SkipData
#
# 为什么单独写一份：
#   RTX 5060 是 Blackwell 架构，算力 sm_120。CUDA 12.6 及以下的 PyTorch 轮子
#   不含 sm_120 内核，装上去会表现为 cuda.is_available() 为 False，或者一跑就报
#   "no kernel image is available for execution on the device"。
#   所以本脚本不是"装完就算"，而是装完立刻用 gpu_probe.py 实测，不通过就自动
#   换下一个 CUDA 源重装。
#
# 本文件为纯 ASCII：Windows 代码页 936 下中文会被错误解码并吞掉引号。
#
# 前置条件：
#   1) 已安装 Miniconda / Anaconda
#   2) 已安装 NVIDIA 显卡驱动（命令行能跑 nvidia-smi）
#   3) 磁盘至少 8 GB 可用（PyTorch cu128 轮子约 3 GB，装完约 5-6 GB）

param(
    [string]$EnvName = "mars",
    [string[]]$TorchIndexes = @(
        "https://download.pytorch.org/whl/cu128",
        "https://download.pytorch.org/whl/cu129"
    ),
    [switch]$SkipEnv,
    [switch]$SkipData
)

$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$LogDir = Join-Path $Root "logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$Log = Join-Path $LogDir ("setup5060_" + (Get-Date -Format "yyyyMMdd_HHmmss") + ".log")
Start-Transcript -Path $Log -Force | Out-Null

function Step($n, $t) { Write-Host ""; Write-Host "==== [$n] $t ====" -ForegroundColor Cyan }
function Ok($m)   { Write-Host "  [OK] $m" -ForegroundColor Green }
function Warn($m) { Write-Host "  [warn]  $m" -ForegroundColor Yellow }
function Bad($m)  { Write-Host "  [X]  $m" -ForegroundColor Red }

Write-Host "Project root : $Root"
Write-Host "Log file     : $Log"
Write-Host "Env name     : $EnvName"

# ---------------------------------------------------------------
Step 1 "preflight: conda, driver, GPU, disk"

$conda = Get-Command conda -ErrorAction SilentlyContinue
if (-not $conda) {
    Bad "conda not found. Install Miniconda first:"
    Bad "  https://docs.conda.io/en/latest/miniconda.html"
    Stop-Transcript; exit 1
}
Ok "conda: $($conda.Source)"

$smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if (-not $smi) {
    Bad "nvidia-smi not found -> NVIDIA driver is probably NOT installed."
    Bad "This script cannot install the driver. Do this first:"
    Bad "  1) download the RTX 5060 driver from nvidia.com"
    Bad "  2) install it and REBOOT"
    Bad "  3) run: nvidia-smi   (must print a table with the GPU name)"
    Bad "  4) then run this script again"
    Stop-Transcript; exit 1
}

Write-Host "  --- nvidia-smi summary ---"
& nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader | ForEach-Object {
    Write-Host ("    " + $_)
}

$freeGB = [math]::Round((Get-PSDrive -Name ($env:SystemDrive.TrimEnd(':'))).Free / 1GB, 1)
Write-Host ("  free space on $($env:SystemDrive) : $freeGB GB")
if ($freeGB -lt 8) {
    Bad "Free space too low (< 8 GB). PyTorch install will fail."
    Stop-Transcript; exit 1
}
Ok "preflight passed"

# ---------------------------------------------------------------
Step 2 "configure pip mirror (TUNA, for obspy/seisbench)"

$basePy = "python"
& conda run -n base python -m pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple | Out-Null
& conda run -n base python -m pip config set global.trusted-host pypi.tuna.tsinghua.edu.cn | Out-Null
& conda run -n base python -m pip config set global.timeout 60 | Out-Null
Ok "pip mirror set (user-level)"
Warn "PyTorch will still download from download.pytorch.org, NOT from the mirror"

# ---------------------------------------------------------------
Step 3 "prepare conda env '$EnvName'"

if (-not $SkipEnv) {
    $envList = (conda env list) -join "`n"
    $pattern = '(?m)^\s*' + [regex]::Escape($EnvName) + '\s'
    if ($envList -match $pattern) {
        Warn "env '$EnvName' already exists, skip creation"
    } else {
        Write-Host "  creating $EnvName (python 3.11)"
        & conda create -n $EnvName python=3.11 -y
        if ($LASTEXITCODE -ne 0) { Bad "conda create failed"; Stop-Transcript; exit 1 }
    }
} else {
    Warn "skipped env creation"
}
Ok "env ready"

# ---------------------------------------------------------------
Step 4 "install PyTorch with a CUDA wheel that supports sm_120"

$gpuOk = $false
$usedIndex = ""
$attempt = 0

foreach ($idx in $TorchIndexes) {
    $attempt++
    Write-Host ""
    Write-Host "  --- attempt $attempt : $idx ---" -ForegroundColor Cyan
    Write-Host "      wheel is about 2.5-3 GB, expect 10-30 minutes"

    if ($attempt -eq 1) {
        & conda run -n $EnvName python -m pip install torch --index-url $idx
    } else {
        & conda run -n $EnvName python -m pip install --force-reinstall torch --index-url $idx
    }
    if ($LASTEXITCODE -ne 0) {
        Warn "pip install from $idx failed, try next source"
        continue
    }

    Write-Host "  --- probe GPU with this wheel ---"
    $probe = & conda run -n $EnvName python (Join-Path $Root "scripts\gpu_probe.py") 2>&1
    $probe | ForEach-Object { Write-Host ("      " + $_) }

    if ($probe -match "GPU_PROBE_RESULT: OK") {
        $gpuOk = $true
        $usedIndex = $idx
        Ok "PyTorch works on this GPU (source: $idx)"
        break
    }
    if ($probe -match "GPU_PROBE_RESULT: NO_CUDA") {
        Bad "torch sees no CUDA device. This is a DRIVER problem, not a wheel problem."
        Bad "Run nvidia-smi. If it fails, install/repair the NVIDIA driver and reboot."
        Stop-Transcript; exit 1
    }
    if ($probe -match "GPU_PROBE_RESULT: NO_KERNEL") {
        Warn "wheel has no kernel for sm_120, trying next CUDA source"
        continue
    }
    Warn "probe failed for an unknown reason, trying next source"
}

if (-not $gpuOk) {
    Bad "All CUDA sources failed."
    Bad "Options:"
    Bad "  1) check driver: nvidia-smi"
    Bad "  2) try the newest index manually:"
    Bad "     conda run -n $EnvName python -m pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu130"
    Stop-Transcript; exit 1
}

# ---------------------------------------------------------------
Step 5 "install obspy and seisbench (from mirror)"

& conda run -n $EnvName python -m pip install obspy seisbench
if ($LASTEXITCODE -ne 0) {
    Bad "pip install obspy/seisbench failed"
    Warn "Retry: conda run -n $EnvName python -m pip install obspy seisbench"
    Stop-Transcript; exit 1
}
Ok "obspy and seisbench installed"

# ---------------------------------------------------------------
Step 6 "environment self-check (GPU required)"

& conda run -n $EnvName python (Join-Path $Root "scripts\verify_env.py") --require-gpu
$verifyExit = $LASTEXITCODE
if ($verifyExit -ne 0) {
    Bad "self-check failed (exit $verifyExit)"
} else {
    Ok "self-check passed with GPU"
}

# ---------------------------------------------------------------
if ($SkipData) {
    Step 7 "download InSight data (skipped)"
    $dataOk = "skipped"
} else {
    Step 7 "download 3 days of InSight SEIS from EarthScope"
    & conda run -n $EnvName python (Join-Path $Root "scripts\download_insight.py") --days 3
    if ($LASTEXITCODE -eq 0) {
        $dataOk = "ok"
        Ok "InSight data downloaded"
    } else {
        $dataOk = "failed"
        Warn "download failed; retry later with: python scripts\download_insight.py --days 3"
    }
}

# ---------------------------------------------------------------
Write-Host ""
Write-Host "==== SUMMARY ====" -ForegroundColor Cyan
Write-Host ("  env           : " + $EnvName)
Write-Host ("  torch source  : " + $usedIndex)
Write-Host ("  gpu probe     : OK")
Write-Host ("  self-check    : " + $(if ($verifyExit -eq 0) { "PASSED (GPU)" } else { "FAILED" }))
Write-Host ("  data          : " + $dataOk)
Write-Host ("  log           : " + $Log)
Write-Host ""
Write-Host "Next steps:" -ForegroundColor Cyan
Write-Host "  conda activate $EnvName"
Write-Host "  python scripts\gpu_probe.py"
Write-Host "  python scripts\download_insight.py --days 3"
Write-Host ""
Write-Host "Only E3 (fine-tuning) runs on this machine. E1/E2/E4 stay on the CPU laptop." -ForegroundColor DarkGray

Stop-Transcript | Out-Null
exit $(if ($verifyExit -eq 0) { 0 } else { 1 })
