# 本机（无 NVIDIA 显卡）阶段一环境搭建，一条命令跑完
#
# 用法（在项目根目录）：
#   powershell -ExecutionPolicy Bypass -File .\scripts\setup_env_local.ps1
#   powershell -ExecutionPolicy Bypass -File .\scripts\setup_env_local.ps1 -SkipData
#
# 做五件事：
#   1) pip 换成清华镜像（国内直连，不依赖国际链路）
#   2) 克隆现有 cnn 环境为 mars（本地复制，不走网络；torch 已在其中）
#   3) 用镜像安装 obspy 与 seisbench
#   4) 跑 verify_env.py 自检（纯 CPU 视为通过）
#   5) 拉 3 天 InSight 波形并出预览图
#
# 全程输出写入 logs\setup_<时间>.log，出问题把这文件发出来即可。
# 本文件为纯 ASCII，避免代码页 936 下的乱码与引号解析问题。

param(
    [switch]$SkipData,
    [string]$EnvName = "mars",
    [string]$CloneFrom = "cnn"
)

$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$LogDir = Join-Path $Root "logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$Log = Join-Path $LogDir ("setup_" + (Get-Date -Format "yyyyMMdd_HHmmss") + ".log")
Start-Transcript -Path $Log -Force | Out-Null

function Step($n, $t) { Write-Host ""; Write-Host "==== [$n] $t ====" -ForegroundColor Cyan }
function Ok($m)   { Write-Host "  [OK] $m" -ForegroundColor Green }
function Warn($m) { Write-Host "  [warn]  $m" -ForegroundColor Yellow }
function Bad($m)  { Write-Host "  [X]  $m" -ForegroundColor Red }

Write-Host "Project root : $Root"
Write-Host "Log file     : $Log"

# ---------- 1. conda ----------
Step 1 "check conda"
$conda = Get-Command conda -ErrorAction SilentlyContinue
if (-not $conda) { Bad "conda not found. Install Miniconda first."; Stop-Transcript; exit 1 }
Ok ("conda: " + $conda.Source)

# ---------- 2. pip mirror ----------
Step 2 "configure pip mirror (TUNA)"
& conda run -n base python -m pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple | Out-Null
& conda run -n base python -m pip config set global.trusted-host pypi.tuna.tsinghua.edu.cn | Out-Null
& conda run -n base python -m pip config set global.timeout 60 | Out-Null
Ok "pip mirror set (user-level, applies to all envs)"

# ---------- 3. env ----------
Step 3 "prepare conda env '$EnvName'"
$envList = (conda env list) -join "`n"
$exists = $envList -match ("(?m)^\s*" + [regex]::Escape($EnvName) + "\s")
if ($exists) {
    Warn "env '$EnvName' already exists, skip creation"
} else {
    $cloneable = $envList -match ("(?m)^\s*" + [regex]::Escape($CloneFrom) + "\s")
    if ($cloneable) {
        Write-Host "  cloning '$CloneFrom' -> '$EnvName' (local copy, no network)"
        & conda create -n $EnvName --clone $CloneFrom -y
        if ($LASTEXITCODE -ne 0) { Bad "clone failed, falling back to fresh env"; & conda create -n $EnvName python=3.11 -y }
    } else {
        Warn "'$CloneFrom' not found, creating fresh python 3.11 env"
        & conda create -n $EnvName python=3.11 -y
    }
    if ($LASTEXITCODE -ne 0) { Bad "env creation failed"; Stop-Transcript; exit 1 }
    Ok "env '$EnvName' ready"
}

# ---------- 4. packages ----------
Step 4 "install obspy and seisbench"
& conda run -n $EnvName python -m pip install --upgrade pip
& conda run -n $EnvName python -m pip install obspy seisbench
if ($LASTEXITCODE -ne 0) {
    Bad "pip install failed"
    Warn "Check network, or try: conda run -n $EnvName python -m pip install obspy seisbench -v"
    Stop-Transcript; exit 1
}
Ok "obspy and seisbench installed"

# ---------- 5. self check ----------
Step 5 "environment self-check"
& conda run -n $EnvName python (Join-Path $Root "scripts\verify_env.py")
$verifyExit = $LASTEXITCODE
if ($verifyExit -ne 0) { Bad "self-check failed (exit $verifyExit)" } else { Ok "self-check passed" }

# ---------- 6. data ----------
if ($SkipData) {
    Step 6 "download InSight data (skipped)"
} else {
    Step 6 "download 3 days of InSight SEIS from EarthScope"
    & conda run -n $EnvName python (Join-Path $Root "scripts\download_insight.py") --days 3
    if ($LASTEXITCODE -eq 0) {
        Ok "InSight data downloaded"
        $fig = Join-Path $Root "figs\insight_preview.png"
        if (Test-Path $fig) { Ok ("preview: " + $fig) }
    } else {
        Bad "InSight download failed"
        Warn "EarthScope may be unreachable right now; retry later or use a VPN/edu network."
    }
}

Write-Host ""
Write-Host "==== SUMMARY ====" -ForegroundColor Cyan
Write-Host ("  env      : " + $EnvName)
Write-Host ("  selfcheck: " + $(if ($verifyExit -eq 0) { "PASSED" } else { "FAILED" }))
Write-Host ("  log      : " + $Log)
Write-Host ""
Write-Host "Next: conda activate $EnvName" -ForegroundColor Cyan
Stop-Transcript | Out-Null
exit $(if ($verifyExit -eq 0) { 0 } else { 1 })
