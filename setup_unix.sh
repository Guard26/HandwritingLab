#!/usr/bin/env bash
# HandwritingLab macOS (Apple Silicon MPS / Intel) & Linux (CUDA / Intel XPU / CPU) 零配置一键部署脚本
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

CPU_ONLY=0
WHEEL_TAG="auto"
AUTO_HOST=1
SKIP_MODELS=0
CKPT_URL=""
LINK_CKPT=""

for arg in "$@"; do
  case "$arg" in
    --cpu-only) CPU_ONLY=1 ;;
    --wheel=*) WHEEL_TAG="${arg#*=}" ;;
    --no-auto-host) AUTO_HOST=0 ;;
    --skip-models) SKIP_MODELS=1 ;;
    --ckpt-url=*) CKPT_URL="${arg#*=}" ;;
    --link-ckpt=*) LINK_CKPT="${arg#*=}" ;;
  esac
done

echo "=== HandwritingLab 跨平台零配置一键部署 ($ROOT) ==="

OS_NAME="$(uname -s)"
TORCH_INDEX=""

if [[ "$OS_NAME" == "Darwin" ]]; then
  echo "[硬件探测] macOS 环境（Apple Silicon 自动启用原生 MPS 加速）"
elif [[ "$CPU_ONLY" -eq 1 ]]; then
  echo "[硬件探测] 已指定 --cpu-only，安装轻量化 CPU 版 PyTorch"
elif [[ "$WHEEL_TAG" != "auto" ]]; then
  [[ "$WHEEL_TAG" != "cpu" ]] && TORCH_INDEX="https://download.pytorch.org/whl/${WHEEL_TAG}"
  echo "[硬件探测] 手动指定 PyTorch wheel: ${WHEEL_TAG}"
elif command -v nvidia-smi >/dev/null 2>&1; then
  DRV_CUDA="$(nvidia-smi | grep -oE 'CUDA Version: [0-9]+\.[0-9]+' | head -n1 | awk '{print $3}' || true)"
  if [[ -n "$DRV_CUDA" ]]; then
    MAJ="${DRV_CUDA%%.*}"; MIN="${DRV_CUDA#*.}"; VER=$((MAJ * 100 + MIN))
    if (( VER >= 1208 )); then TAG="cu128"
    elif (( VER >= 1204 )); then TAG="cu124"
    elif (( VER >= 1201 )); then TAG="cu121"
    elif (( VER >= 1108 )); then TAG="cu118"
    else TAG="cpu"
    fi
    if [[ "$TAG" != "cpu" ]]; then
      TORCH_INDEX="https://download.pytorch.org/whl/${TAG}"
      echo "[硬件探测] 检测到 NVIDIA 驱动支持 CUDA ${DRV_CUDA} -> 自动匹配 PyTorch [${TAG}]"
    fi
  else
    TORCH_INDEX="https://download.pytorch.org/whl/cu124"
  fi
elif command -v lspci >/dev/null 2>&1 && lspci | grep -iE 'vga|display' | grep -qiE 'intel.*arc'; then
  TORCH_INDEX="https://download.pytorch.org/whl/xpu"
  echo "[硬件探测] 检测到 Intel Arc GPU -> 自动匹配原生 PyTorch [xpu]"
else
  echo "[硬件探测] 核显/CPU 轻量化模式（自动开启后台礼让 + oneDNN bf16 + 零微调开箱）"
fi

if command -v uv >/dev/null 2>&1; then
  echo "[1/4] 检测到 uv，正在准备 Python 3.12 独立环境 .venv ..."
  [[ ! -x "$ROOT/.venv/bin/python" ]] && uv venv .venv --python 3.12
  INSTALLER="uv"
else
  echo "[1/4] 使用 python3 准备 .venv ..."
  [[ ! -x "$ROOT/.venv/bin/python" ]] && python3 -m venv .venv
  INSTALLER="pip"
fi

PY="$ROOT/.venv/bin/python"
HWLAB="$ROOT/.venv/bin/hwlab"

DEPS=(
  "diffusers==0.22.0" "accelerate>=1.0" "huggingface-hub==0.23.5" "transformers>=4.44"
  "pyyaml" "opencv-python" "pillow" "scipy" "kornia" "info-nce-pytorch" "safetensors"
  "matplotlib" "pandas" "openpyxl" "pypdf" "python-pptx"
  "pymupdf" "fastapi" "uvicorn" "python-multipart"
)

echo "[2/4] 正在安装依赖（零 TeX Live、零 Node.js 运行依赖）..."
if [[ "$INSTALLER" == "uv" ]]; then
  if [[ -n "$TORCH_INDEX" ]]; then
    uv pip install --python "$PY" torch torchvision --index-url "$TORCH_INDEX"
  else
    uv pip install --python "$PY" torch torchvision
  fi
  uv pip install --python "$PY" "${DEPS[@]}"
  uv pip install --python "$PY" --no-deps -e "$ROOT"
else
  if [[ -n "$TORCH_INDEX" ]]; then
    "$PY" -m pip install torch torchvision --index-url "$TORCH_INDEX"
  else
    "$PY" -m pip install torch torchvision
  fi
  "$PY" -m pip install "${DEPS[@]}"
  "$PY" -m pip install --no-deps -e "$ROOT"
fi

echo "[3/4] 正在运行 hwlab bootstrap 零配置开箱引导..."
BS_ARGS=("bootstrap")
[[ "$AUTO_HOST" -eq 1 ]] && BS_ARGS+=("--apply-host")
[[ "$SKIP_MODELS" -eq 1 ]] && BS_ARGS+=("--skip-models")
[[ -n "$CKPT_URL" ]] && BS_ARGS+=("--ckpt-url" "$CKPT_URL")
[[ -n "$LINK_CKPT" ]] && BS_ARGS+=("--link-ckpt" "$LINK_CKPT")
"$HWLAB" "${BS_ARGS[@]}"

echo "[4/4] 正在运行 hwlab doctor 全硬件体检..."
"$HWLAB" doctor

echo ""
echo "部署完成！（默认后台礼让不卡日常使用）启动画布：./.venv/bin/hwlab studio --host 0.0.0.0 --port 8767"
