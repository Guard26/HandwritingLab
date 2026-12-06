# HandwritingLab v0.3.0-beta.1 Windows 一键环境部署脚本（零 TeX Live 依赖，全链路自包含）
# 用法：在项目根目录运行 `powershell -ExecutionPolicy Bypass -File .\setup_windows.ps1`
param(
    [switch]$CpuOnly
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.Path
if (-not $Root) { $Root = Split-Path -Parent $MyInvocation.MyCommand.Path }
Set-Location $Root

Write-Host "=== HandwritingLab v0.3.0-beta.1 全链路一键部署 ($Root) ===" -ForegroundColor Cyan

# 1. 创建独立 Python 3.12 虚拟环境 .venv（优先 uv，回退系统 python）
$hasUv = $null -ne (Get-Command uv -ErrorAction SilentlyContinue)
if ($hasUv) {
    Write-Host "[1/5] 检测到 uv，正在创建 Python 3.12 独立环境 .venv ..."
    uv venv .venv --python 3.12
} else {
    Write-Host "[1/5] 未检测到 uv，使用系统 python 创建 .venv（建议安装 uv 以获得 10x 安装速度）..."
    python -m venv .venv
}

$Py = Join-Path $Root ".venv\Scripts\python.exe"
$Hwlab = Join-Path $Root ".venv\Scripts\hwlab.exe"

# 2. 安装 PyTorch + 扩散模型 + 画布服务 + 实验书(PDF/PPTX) + 300 DPI 中文绘图全套库（零 TeX Live！）
Write-Host "[2/5] 正在安装全部依赖（PyTorch / FontDiffuser / Studio 画布 / 实验书切图 / 300 DPI 绘图）..."
$deps = @(
    "diffusers==0.22.0", "accelerate>=1.0", "huggingface-hub==0.23.5", "transformers>=4.44",
    "pyyaml", "opencv-python", "pillow", "scipy", "kornia", "info-nce-pytorch", "safetensors",
    "matplotlib", "pandas", "openpyxl", "pypdf", "python-pptx",
    "pymupdf", "fastapi", "uvicorn", "python-multipart"
)

if ($hasUv) {
    if ($CpuOnly) {
        uv pip install --python $Py torch torchvision
    } else {
        uv pip install --python $Py torch torchvision --index-url https://download.pytorch.org/whl/cu128
    }
    uv pip install --python $Py @deps
    uv pip install --python $Py --no-deps -e $Root
} else {
    if ($CpuOnly) {
        & $Py -m pip install torch torchvision
    } else {
        & $Py -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
    }
    & $Py -m pip install @deps
    & $Py -m pip install --no-deps -e $Root
}

# 3. 初始化本地隐私目录 local/ 与 profile.yaml（若自带南大空白报告纸则自动设为默认，否则回退 blank_a4）
Write-Host "[3/5] 正在初始化 local/ 个人工作区..."
& $Hwlab init
$njuPaper = Join-Path $Root "local\papers\nju_report_paper.jpg"
$profPath = Join-Path $Root "local\profile.yaml"
if ((Test-Path $njuPaper) -and (Test-Path $profPath)) {
    $rawProf = Get-Content $profPath -Raw -Encoding UTF8
    if ($rawProf -match "configs/papers/blank_a4\.yaml") {
        $rawProf = $rawProf -replace "configs/papers/blank_a4\.yaml", "configs/papers/nju_physics.yaml"
        Set-Content -Path $profPath -Value $rawProf -Encoding UTF8
        Write-Host "      已检测到空白南大报告纸底板，自动启用 configs/papers/nju_physics.yaml" -ForegroundColor Green
    }
}

# 4. 按当前真实安装路径自动生成立即可用的 MCP 配置与 DeepSeek Harness 原生侧栏插件包！
Write-Host "[4/5] 正在生成当前目录专属 MCP 配置与 DeepSeek Harness 插件 -> local/ ..."
$mcpOut = Join-Path $Root "local\mcp_ready"
New-Item -ItemType Directory -Force -Path $mcpOut | Out-Null
$escapedRoot = $Root.Replace("\", "\\")
foreach ($tpl in Get-ChildItem (Join-Path $Root "configs\mcp\*")) {
    $txt = (Get-Content $tpl.FullName -Raw -Encoding UTF8).Replace("<HWLAB_ROOT>", $escapedRoot)
    Set-Content -Path (Join-Path $mcpOut $tpl.Name) -Value $txt -Encoding UTF8
}

$dshSrc = Join-Path $Root "plugins\deepseek-harness"
$dshReady = Join-Path $Root "local\dsh_plugin_ready"
if (Test-Path $dshSrc) {
    if (Test-Path $dshReady) { Remove-Item -Recurse -Force $dshReady }
    Copy-Item $dshSrc $dshReady -Recurse -Force
    $patchFile = Join-Path $dshReady "cordis.patch.yml"
    if (Test-Path $patchFile) {
        $pTxt = (Get-Content $patchFile -Raw -Encoding UTF8).Replace("<HWLAB_ROOT>", $Root)
        Set-Content -Path $patchFile -Value $pTxt -Encoding UTF8
    }
    Write-Host "      已生成免改路径 DeepSeek Harness 原生侧栏插件：$dshReady" -ForegroundColor Green
}

# 5. 运行环境体检
Write-Host "[5/5] 正在运行 hwlab doctor 体检..." -ForegroundColor Green
& $Hwlab doctor

Write-Host "`n部署完成！（零 TeX Live，零 Node.js 依赖）" -ForegroundColor Cyan
Write-Host "  • [DeepSeek Harness 专属] 注册原生侧栏图形插件：dsh plugin add .\local\dsh_plugin_ready" -ForegroundColor Yellow
Write-Host "  • [平板/浏览器直连采字]   启动画布：.\.venv\Scripts\hwlab.exe studio --host 0.0.0.0 --port 8767" -ForegroundColor Yellow
Write-Host "  • [详细教程]             请阅读：DEEPSEEK_HARNESS_GUIDE.md 或 TESTER_GUIDE.md" -ForegroundColor Yellow
