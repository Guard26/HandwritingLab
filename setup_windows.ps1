# HandwritingLab Windows 全硬件零配置一键部署脚本（支持 NVIDIA CUDA / Intel 核显 XPU / AMD 核显与纯 CPU）
# 用法：powershell -ExecutionPolicy Bypass -File .\setup_windows.ps1
# 可选：-CpuOnly | -WheelTag auto/cu124/xpu/cpu | -ApplyHost（自动写入全局AI宿主配置）| -SkipModels | -CkptUrl <url> | -LinkCkpt <dir>
param(
    [switch]$CpuOnly,
    [string]$WheelTag = "auto",
    [switch]$ApplyHost,
    [switch]$SkipModels,
    [string]$CkptUrl = "",
    [string]$LinkCkpt = ""
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.Path
if (-not $Root) { $Root = Split-Path -Parent $MyInvocation.MyCommand.Path }
Set-Location $Root

Write-Host "=== HandwritingLab v0.3.2 全机型安全一键部署 ($Root) ===" -ForegroundColor Cyan

function Resolve-TorchWheelTag {
    param([switch]$ForceCpu, [string]$OverrideTag)
    if ($ForceCpu) { return @{ Tag = "cpu"; Gpu = $null; DriverCuda = $null; Kind = "cpu" } }
    if ($OverrideTag -and $OverrideTag -ne "auto") {
        $t = $OverrideTag.ToLower()
        $k = if ($t -eq "xpu") { "xpu" } elseif ($t -eq "cpu") { "cpu" } else { "cuda" }
        return @{ Tag = $t; Gpu = "手动指定"; DriverCuda = $t; Kind = $k }
    }

    $smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if ($smi) {
        $gpuName = $null
        $driverCuda = $null
        try {
            $q = & nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>$null
            if ($LASTEXITCODE -eq 0 -and $q) { $gpuName = ($q | Select-Object -First 1).Trim() }
            $fullOut = (& nvidia-smi 2>$null) -join "`n"
            if ($fullOut -match 'CUDA\s+Version:\s*([0-9]+)\.([0-9]+)') {
                $maj = [int]$Matches[1]; $min = [int]$Matches[2]
                $driverCuda = "$maj.$min"
                $verNum = $maj * 100 + $min
                if ($verNum -ge 1208) { return @{ Tag = "cu128"; Gpu = $gpuName; DriverCuda = $driverCuda; Kind = "cuda" } }
                if ($verNum -ge 1204) { return @{ Tag = "cu124"; Gpu = $gpuName; DriverCuda = $driverCuda; Kind = "cuda" } }
                if ($verNum -ge 1201) { return @{ Tag = "cu121"; Gpu = $gpuName; DriverCuda = $driverCuda; Kind = "cuda" } }
                if ($verNum -ge 1108) { return @{ Tag = "cu118"; Gpu = $gpuName; DriverCuda = $driverCuda; Kind = "cuda" } }
                return @{ Tag = "cpu"; Gpu = $gpuName; DriverCuda = $driverCuda; Kind = "cpu" }
            }
        } catch {}
        return @{ Tag = "cu124"; Gpu = $gpuName; DriverCuda = "unknown"; Kind = "cuda" }
    }

    try {
        $gpus = (Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue).Name
        foreach ($g in $gpus) {
            if ($g -and $g -match '(?i)intel' -and $g -match '(?i)(arc|b580|b570|a770|a750|a380)') {
                return @{ Tag = "xpu"; Gpu = $g.Trim(); DriverCuda = "XPU"; Kind = "xpu" }
            }
        }
    } catch {}

    return @{ Tag = "cpu"; Gpu = $null; DriverCuda = $null; Kind = "cpu" }
}

$hwDetect = Resolve-TorchWheelTag -ForceCpu:$CpuOnly -OverrideTag $WheelTag
$wheelTag = $hwDetect.Tag
if ($hwDetect.Kind -eq "cuda") {
    Write-Host "[硬件探测] NVIDIA GPU: $($hwDetect.Gpu) | 驱动支持 CUDA $($hwDetect.DriverCuda) -> 自动匹配 PyTorch [$wheelTag]" -ForegroundColor Green
} elseif ($hwDetect.Kind -eq "xpu") {
    Write-Host "[硬件探测] Intel 核显/显卡: $($hwDetect.Gpu) -> 自动匹配原生 PyTorch [xpu] 核显加速" -ForegroundColor Green
} else {
    Write-Host "[硬件探测] 核显/轻薄本 CPU 模式 -> 安装轻量化 PyTorch（自动开启后台礼让 + oneDNN bf16 + 零微调秒开箱）" -ForegroundColor Yellow
}

$hasUv = $null -ne (Get-Command uv -ErrorAction SilentlyContinue)
if ($hasUv) {
    Write-Host "[1/4] 检测到 uv，正在准备 Python 3.12 独立环境 .venv ..."
    if (-not (Test-Path (Join-Path $Root ".venv\Scripts\python.exe"))) {
        uv venv .venv --python 3.12
    }
} else {
    Write-Host "[1/4] 使用系统 python 准备 .venv ..."
    if (-not (Test-Path (Join-Path $Root ".venv\Scripts\python.exe"))) {
        python -m venv .venv
    }
}

$Py = Join-Path $Root ".venv\Scripts\python.exe"
$Hwlab = Join-Path $Root ".venv\Scripts\hwlab.exe"
$LockFile = Join-Path $Root "requirements.lock.txt"

Write-Host "[2/4] 正在按锁文件安装版本受控依赖（PyTorch [$wheelTag] + requirements.lock.txt）..."
if ($hasUv) {
    if ($wheelTag -eq "cpu") {
        uv pip install --python $Py torch torchvision
    } else {
        uv pip install --python $Py torch torchvision --index-url "https://download.pytorch.org/whl/$wheelTag"
    }
    uv pip install --python $Py -r $LockFile
    uv pip install --python $Py --no-deps -e $Root
} else {
    if ($wheelTag -eq "cpu") {
        & $Py -m pip install torch torchvision
    } else {
        & $Py -m pip install torch torchvision --index-url "https://download.pytorch.org/whl/$wheelTag"
    }
    & $Py -m pip install -r $LockFile
    & $Py -m pip install --no-deps -e $Root
}

if ($hwDetect.Kind -eq "cuda") {
    $chk = & $Py -c "import torch; print('OK:' + torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO_CUDA')" 2>$null
    if ($chk -and $chk.StartsWith("OK:")) {
        Write-Host "      ✅ CUDA 加速激活成功：$($chk.Substring(3))" -ForegroundColor Green
    } else {
        Write-Host "      ⚠️ CUDA 未激活，请更新显卡驱动或用 -WheelTag cu124 重试" -ForegroundColor Yellow
    }
} elseif ($hwDetect.Kind -eq "xpu") {
    $chk = & $Py -c "import torch; print('OK:' + torch.xpu.get_device_name(0) if hasattr(torch,'xpu') and torch.xpu.is_available() else 'NO_XPU')" 2>$null
    if ($chk -and $chk.StartsWith("OK:")) {
        Write-Host "      ✅ Intel XPU 核显加速激活成功：$($chk.Substring(3))" -ForegroundColor Green
    } else {
        Write-Host "      ℹ️ XPU 未激活，已自动回退 CPU 轻量化模式" -ForegroundColor Yellow
    }
}

# 默认只生成现成配置到 local/mcp_ready/ 与 local/dsh_plugin_ready/，不未经确认改动用户全局配置；传 -ApplyHost 才会写入
Write-Host "[3/4] 正在运行 hwlab bootstrap（校验固定 commit 底模 SHA256 并生成宿主模板）..."
$bsArgs = @("bootstrap")
if ($ApplyHost) { $bsArgs += "--apply-host" }
if ($SkipModels) { $bsArgs += "--skip-models" }
if ($CkptUrl) { $bsArgs += @("--ckpt-url", $CkptUrl) }
if ($LinkCkpt) { $bsArgs += @("--link-ckpt", $LinkCkpt) }
& $Hwlab @bsArgs

Write-Host "[4/4] 正在运行 hwlab doctor 全硬件体检..." -ForegroundColor Green
& $Hwlab doctor

Write-Host "`n部署完成！（默认仅本机回环访问 + 随机会话 Token 鉴权）" -ForegroundColor Cyan
Write-Host "  • [写入宿主配置]   .\.venv\Scripts\hwlab.exe bootstrap --apply-host" -ForegroundColor Yellow
Write-Host "  • [本机启动画布]   .\.venv\Scripts\hwlab.exe studio --port 8767" -ForegroundColor Yellow
Write-Host "  • [平板跨网采字]   .\.venv\Scripts\hwlab.exe studio --lan --port 8767" -ForegroundColor Yellow
