# HandwritingLab Windows 全硬件零配置一键部署脚本（支持 NVIDIA CUDA / Intel 核显 XPU / AMD 核显与纯 CPU）
# 用法：powershell -ExecutionPolicy Bypass -File .\setup_windows.ps1
# 可选：-CpuOnly | -WheelTag auto/cu124/xpu/cpu | -NoAutoHost | -SkipModels | -CkptUrl <url> | -LinkCkpt <dir>
param(
    [switch]$CpuOnly,
    [string]$WheelTag = "auto",
    [switch]$NoAutoHost,
    [switch]$SkipModels,
    [string]$CkptUrl = "",
    [string]$LinkCkpt = ""
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.Path
if (-not $Root) { $Root = Split-Path -Parent $MyInvocation.MyCommand.Path }
Set-Location $Root

Write-Host "=== HandwritingLab 全机型零配置一键部署 ($Root) ===" -ForegroundColor Cyan

# 0. 三路智能硬件探测：NVIDIA CUDA -> Intel Arc/Core Ultra 核显 XPU -> AMD/旧核显/纯 CPU
function Resolve-TorchWheelTag {
    param([switch]$ForceCpu, [string]$OverrideTag)
    if ($ForceCpu) { return @{ Tag = "cpu"; Gpu = $null; DriverCuda = $null; Kind = "cpu" } }
    if ($OverrideTag -and $OverrideTag -ne "auto") {
        $t = $OverrideTag.ToLower()
        $k = if ($t -eq "xpu") { "xpu" } elseif ($t -eq "cpu") { "cpu" } else { "cuda" }
        return @{ Tag = $t; Gpu = "手动指定"; DriverCuda = $t; Kind = $k }
    }

    # 路线 1: NVIDIA 独显（自动匹配驱动最高支持的 CUDA 版本，杜绝装错 cu128 导致回退 CPU）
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

    # 路线 2: Intel Arc 独显 / Intel Core Ultra (Arc Graphics) 核显 -> 原生 PyTorch XPU 加速
    try {
        $gpus = (Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue).Name
        foreach ($g in $gpus) {
            if ($g -and $g -match '(?i)intel' -and $g -match '(?i)(arc|b580|b570|a770|a750|a380)') {
                return @{ Tag = "xpu"; Gpu = $g.Trim(); DriverCuda = "XPU"; Kind = "xpu" }
            }
        }
    } catch {}

    # 路线 3: AMD 核显 / 旧 Intel 核显 / 无独显轻薄本 -> 轻量化 CPU 版（自动启用 oneDNN bf16 + hybrid 亲笔直出 + 零微调开箱）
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

# 1. 创建独立 Python 3.12 虚拟环境 .venv（优先 uv，回退系统 python）
$hasUv = $null -ne (Get-Command uv -ErrorAction SilentlyContinue)
if ($hasUv) {
    Write-Host "[1/4] 检测到 uv，正在准备 Python 3.12 独立环境 .venv ..."
    if (-not (Test-Path (Join-Path $Root ".venv\Scripts\python.exe"))) {
        uv venv .venv --python 3.12
    }
} else {
    Write-Host "[1/4] 使用系统 python 准备 .venv（建议安装 uv 获得 10× 装包速度）..."
    if (-not (Test-Path (Join-Path $Root ".venv\Scripts\python.exe"))) {
        python -m venv .venv
    }
}

$Py = Join-Path $Root ".venv\Scripts\python.exe"
$Hwlab = Join-Path $Root ".venv\Scripts\hwlab.exe"

# 2. 安装全套核心依赖（零 TeX Live、零 Node.js 运行依赖）
Write-Host "[2/4] 正在安装依赖（PyTorch [$wheelTag] / FontDiffuser / Studio 画布 / 实验书 / 300 DPI 绘图）..."
$deps = @(
    "diffusers==0.22.0", "accelerate>=1.0", "huggingface-hub==0.23.5", "transformers>=4.44",
    "pyyaml", "opencv-python", "pillow", "scipy", "kornia", "info-nce-pytorch", "safetensors",
    "matplotlib", "pandas", "openpyxl", "pypdf", "python-pptx",
    "pymupdf", "fastapi", "uvicorn", "python-multipart"
)

if ($hasUv) {
    if ($wheelTag -eq "cpu") {
        uv pip install --python $Py torch torchvision
    } else {
        uv pip install --python $Py torch torchvision --index-url "https://download.pytorch.org/whl/$wheelTag"
    }
    uv pip install --python $Py @deps
    uv pip install --python $Py --no-deps -e $Root
} else {
    if ($wheelTag -eq "cpu") {
        & $Py -m pip install torch torchvision
    } else {
        & $Py -m pip install torch torchvision --index-url "https://download.pytorch.org/whl/$wheelTag"
    }
    & $Py -m pip install @deps
    & $Py -m pip install --no-deps -e $Root
}

# 装完立即核验硬件加速是否激活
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
        Write-Host "      ℹ️ XPU 未激活（可能需更新 Intel 显卡驱动），已自动回退 CPU 轻量化模式" -ForegroundColor Yellow
    }
}

# 3. 执行零配置一键开箱引导（初始化 local/ + 自动校验/补齐底模 + 自动接入本机 AI Agent 宿主）
Write-Host "[3/4] 正在运行 hwlab bootstrap 零配置开箱引导..."
$bsArgs = @("bootstrap")
if (-not $NoAutoHost) { $bsArgs += "--apply-host" }
if ($SkipModels) { $bsArgs += "--skip-models" }
if ($CkptUrl) { $bsArgs += @("--ckpt-url", $CkptUrl) }
if ($LinkCkpt) { $bsArgs += @("--link-ckpt", $LinkCkpt) }
& $Hwlab @bsArgs

# 4. 最终环境体检
Write-Host "[4/4] 正在运行 hwlab doctor 全硬件体检..." -ForegroundColor Green
& $Hwlab doctor

Write-Host "`n部署完成！（零 TeX Live · 全硬件自适应 · 默认后台礼让不卡日常使用）" -ForegroundColor Cyan
Write-Host "  • [查实时进度]   .\.venv\Scripts\hwlab.exe status" -ForegroundColor Yellow
Write-Host "  • [启动画布]     .\.venv\Scripts\hwlab.exe studio --host 0.0.0.0 --port 8767" -ForegroundColor Yellow
