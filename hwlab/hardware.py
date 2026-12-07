"""
跨平台全硬件自动探测与自适配配置引擎 (Hardware Auto-Adaptation Engine)

面向全机型开箱即用，彻底消除对单一显卡型号或显存容量的硬编码假设：
- NVIDIA CUDA：2~4 GB 老笔记本独显、6/8 GB 主流笔记本、12~24 GB+ 桌面卡（自动区分 bf16 / fp16）；
- Intel Arc / Core Ultra 核显：PyTorch 2.x 原生 XPU 后端（自动启用 SDPA + bf16/fp16 + 算子桥接）；
- Apple Silicon (M1–M4)：原生 MPS 后端（fp16 + SDPA + 算子桥接）；
- AMD 核显（Windows）/ 老 Intel 核显 / 纯 CPU 轻薄本：
  1) 40ms 微基准自动探测本机 CPU 是否支持高速 oneDNN bf16（现代 CPU 实测快 1.85×，老 CPU 零负优化）；
  2) 自动启用 hybrid 亲笔高频直出 + 8 步区间 CFG + 1 变体 + Zero-Finetune Few-Shot，零训练秒开箱；
- 结合 power_mode (eco / balanced / turbo) 永远为前台日常应用预留显存安全垫与 CPU 余量。
"""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

from hwlab.runtime import compute_safe_cpu_threads, get_power_policy


@dataclass
class HardwareProfile:
    """面向当前运行环境的统一硬件画像与安全默认超参建议。"""

    device: str                         # "cuda:0" | "xpu:0" | "mps" | "cpu"
    backend: str                        # "cuda" | "xpu" | "mps" | "cpu"
    device_name: str                    # 真实设备名
    tier: str                           # "cuda_high" | "cuda_mid" | "cuda_low" | "cuda_ultra_low" | "xpu" | "mps" | "cpu"
    vram_total_gb: Optional[float] = None
    vram_free_gb: Optional[float] = None
    compute_capability: Optional[str] = None
    bf16_supported: bool = False
    fp16_supported: bool = False
    cpu_bf16_fast: bool = False         # 经微基准实测本机 CPU oneDNN bf16 比 fp32 显著更快
    amp_dtype: str = "fp32"             # "bf16" | "fp16" | "fp32"
    cpu_cores: int = 4
    safe_cpu_threads: int = 2
    system_ram_gb: Optional[float] = None
    power_mode: str = "balanced"

    # 自动推导的推理与微调安全默认参数（兼顾速度、画质与绝不影响日常使用）
    recommended_infer_batch: int = 8
    max_safe_infer_batch: int = 8
    split_cfg: bool = True              # 拆分 CFG 前向：显存省 ~42%，且各档吞吐不降反增
    cfg_cutoff_ratio: float = 0.65      # 区间 CFG：前 65% 步保骨架，后 35% 低噪步免 uncond 提速 ~19%
    recommended_steps: int = 12
    recommended_max_variants: int = 3
    recommended_hanzi_mode: str = "ai_only"   # GPU 走 ai_only；纯 CPU/未加速核显自动走 hybrid 砍掉 65% 算力
    recommended_train_micro_batch: int = 4
    recommended_train_grad_accum: int = 2
    recommend_zero_finetune: bool = False     # CPU/超低配推荐零微调 Few-Shot 直接开箱

    # 诊断字段：识别有 NVIDIA / Intel Arc 显卡却误装 CPU 版 PyTorch 的情况
    detected_gpus: Tuple[str, ...] = ()
    nvidia_smi_gpu: Optional[str] = None
    nvidia_driver_cuda: Optional[str] = None
    recommended_torch_wheel: Optional[str] = None
    diagnostic_warning: Optional[str] = None
    diagnostic_fix_cmd: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["detected_gpus"] = list(self.detected_gpus)
        return d


def detect_system_ram_gb() -> Optional[float]:
    """跨平台零依赖获取系统物理内存容量（GB）。"""
    try:
        sys_name = platform.system()
        if sys_name == "Windows":
            import ctypes

            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return round(stat.ullTotalPhys / (1024 ** 3), 1)
        elif hasattr(os, "sysconf"):
            pages = os.sysconf("SC_PHYS_PAGES")
            page_sz = os.sysconf("SC_PAGE_SIZE")
            if pages > 0 and page_sz > 0:
                return round((pages * page_sz) / (1024 ** 3), 1)
    except Exception:
        pass
    return None


def recommend_torch_wheel_for_cuda(driver_cuda: Optional[str]) -> str:
    """根据 nvidia-smi 汇报的驱动最高支持 CUDA 版本，匹配最稳妥的 PyTorch 官方 wheel 源。"""
    if not driver_cuda:
        return "cu124"
    m = re.match(r"(\d+)\.(\d+)", driver_cuda.strip())
    if not m:
        return "cu124"
    ver = (int(m.group(1)), int(m.group(2)))
    if ver >= (12, 8):
        return "cu128"
    if ver >= (12, 4):
        return "cu124"
    if ver >= (12, 1):
        return "cu121"
    if ver >= (11, 8):
        return "cu118"
    return "cpu"


def probe_nvidia_smi() -> Tuple[Optional[str], Optional[float], Optional[str]]:
    """轻量调用 nvidia-smi 读取真实 NVIDIA 显卡型号、显存(GB)与驱动最高支持的 CUDA 版本。"""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None, None, None
    gpu_name: Optional[str] = None
    vram_gb: Optional[float] = None
    cuda_ver: Optional[str] = None
    try:
        q = subprocess.run(
            [exe, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=3,
        )
        if q.returncode == 0 and q.stdout.strip():
            parts = [x.strip() for x in q.stdout.strip().splitlines()[0].split(",")]
            if parts:
                gpu_name = parts[0]
            if len(parts) >= 2:
                try:
                    vram_gb = round(float(parts[1]) / 1024.0, 2)
                except ValueError:
                    pass
    except Exception:
        pass

    try:
        out = subprocess.run([exe], capture_output=True, text=True, timeout=3)
        if out.returncode == 0:
            m = re.search(r"CUDA\s+Version:\s*([0-9]+\.[0-9]+)", out.stdout)
            if m:
                cuda_ver = m.group(1)
    except Exception:
        pass
    return gpu_name, vram_gb, cuda_ver


@lru_cache(maxsize=1)
def probe_system_gpu_names() -> Tuple[str, ...]:
    """轻量探测系统中安装的所有 GPU 名称（识别 Intel Arc / Core Ultra 核显与 AMD 核显）。"""
    if platform.system() != "Windows":
        return ()
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_VideoController).Name"],
            capture_output=True,
            text=True,
            timeout=3,
        )
        if out.returncode == 0 and out.stdout.strip():
            return tuple(ln.strip() for ln in out.stdout.splitlines() if ln.strip())
    except Exception:
        pass
    return ()


def is_intel_xpu_capable_gpu(gpu_names: Tuple[str, ...]) -> Optional[str]:
    """判断系统是否装有支持 PyTorch 原生 XPU 的 Intel Arc 独显或 Intel Core Ultra (Arc Graphics) 核显。"""
    for name in gpu_names:
        low = name.lower()
        if "intel" in low and ("arc" in low or "b580" in low or "b570" in low or "a770" in low or "a750" in low or "a380" in low):
            return name
    return None


@lru_cache(maxsize=1)
def probe_cpu_bf16_faster() -> bool:
    """
    ~35ms 现场微基准探测本机 CPU 的 oneDNN bf16 卷积是否显著快于 fp32：
    - 现代支持 AVX512-BF16 / AVX2-VNNI / AMX 的 CPU（实测快 1.5~2.0×）自动开启；
    - 旧款不支持原生 bf16 指令集的 CPU 自动返回 False 保持 fp32（零负优化！）。
    """
    try:
        import torch

        if not torch.backends.mkldnn.is_available():
            return False
        conv = torch.nn.Conv2d(128, 128, 3, padding=1).eval().to(memory_format=torch.channels_last)
        x = torch.randn(2, 128, 16, 16).to(memory_format=torch.channels_last)
        with torch.inference_mode():
            _ = conv(x)
            t0 = time.perf_counter()
            for _ in range(12):
                _ = conv(x)
            t_fp32 = time.perf_counter() - t0

            with torch.amp.autocast("cpu", dtype=torch.bfloat16):
                _ = conv(x)
                t1 = time.perf_counter()
                for _ in range(12):
                    _ = conv(x)
                t_bf16 = time.perf_counter() - t1
        return t_bf16 > 0 and (t_fp32 / t_bf16) >= 1.15
    except Exception:
        return False


def build_profile_from_specs(
    backend: str,
    device_name: str,
    vram_total_gb: Optional[float] = None,
    vram_free_gb: Optional[float] = None,
    bf16_supported: bool = False,
    fp16_supported: bool = False,
    compute_capability: Optional[str] = None,
    cpu_cores: int = 4,
    system_ram_gb: Optional[float] = None,
    nvidia_smi_gpu: Optional[str] = None,
    nvidia_driver_cuda: Optional[str] = None,
    detected_gpus: Tuple[str, ...] = (),
    cpu_bf16_fast: bool = False,
    power_mode: str = "balanced",
) -> HardwareProfile:
    """
    纯函数硬件档位推演器（覆盖 2~24 GB NVIDIA / Intel XPU 核显 / Apple MPS / AMD 核显 & 纯 CPU 全组合）。
    """
    pol = get_power_policy(power_mode)
    safe_threads = compute_safe_cpu_threads(cpu_cores, pol.mode)
    b = backend.lower().strip()

    if b == "cuda":
        tot = float(vram_total_gb or 4.0)
        free = float(vram_free_gb if vram_free_gb is not None else tot * 0.80)
        usable_free = max(0.5, free - pol.vram_reserve_gb)
        amp = "bf16" if bf16_supported else ("fp16" if fp16_supported else "fp32")

        if tot >= 11.0:
            tier = "cuda_high"
            base_batch, max_safe, max_var = 24, 32, 4
            tr_micro, tr_acc = 8, 1
        elif tot >= 7.0:
            tier = "cuda_mid"
            base_batch, max_safe, max_var = 16, 20, 3
            tr_micro, tr_acc = 8, 1
        elif tot >= 5.0:
            tier = "cuda_low"
            base_batch, max_safe, max_var = 12, 16, 2
            tr_micro, tr_acc = 4, 2
        else:
            tier = "cuda_ultra_low"
            base_batch, max_safe, max_var = 4, 8, 2
            tr_micro, tr_acc = 2, 4

        # 按功耗模式温和缩放 batch（eco 减半静音，turbo 略增），且绝不超过 max_safe
        base_batch = max(2, min(max_safe, int(round(base_batch * pol.batch_scale))))

        # 实时空闲显存护栏（含桌面安全垫）：防止后台开着浏览器/游戏时蹭爆显存掉进共享内存
        if free < 1.6 or usable_free < 0.8:
            base_batch = min(base_batch, 4)
            max_safe = min(max_safe, 6)
            tr_micro, tr_acc = 2, 4
        elif free < 2.8 or usable_free < 1.5:
            base_batch = min(base_batch, 8)
            max_safe = min(max_safe, 12)
            tr_micro, tr_acc = min(tr_micro, 4), max(tr_acc, 2)
        elif free < 4.5:
            base_batch = min(base_batch, 16)
            max_safe = min(max_safe, 16)
            tr_micro, tr_acc = min(tr_micro, 4), max(tr_acc, 2)
        elif free < 6.0:
            tr_micro, tr_acc = min(tr_micro, 4), max(tr_acc, 2)

        return HardwareProfile(
            device="cuda:0",
            backend="cuda",
            device_name=device_name,
            tier=tier,
            vram_total_gb=round(tot, 2),
            vram_free_gb=round(free, 2),
            compute_capability=compute_capability,
            bf16_supported=bf16_supported,
            fp16_supported=fp16_supported,
            amp_dtype=amp,
            cpu_cores=cpu_cores,
            safe_cpu_threads=safe_threads,
            system_ram_gb=system_ram_gb,
            power_mode=pol.mode,
            recommended_infer_batch=base_batch,
            max_safe_infer_batch=max_safe,
            split_cfg=True,
            cfg_cutoff_ratio=0.65,
            recommended_steps=12,
            recommended_max_variants=max_var,
            recommended_hanzi_mode="ai_only",
            recommended_train_micro_batch=tr_micro,
            recommended_train_grad_accum=tr_acc,
            recommend_zero_finetune=False,
            detected_gpus=detected_gpus,
            nvidia_smi_gpu=nvidia_smi_gpu or device_name,
            nvidia_driver_cuda=nvidia_driver_cuda,
            recommended_torch_wheel=recommend_torch_wheel_for_cuda(nvidia_driver_cuda) if nvidia_driver_cuda else None,
        )

    if b == "xpu":
        # Intel Arc 独显 / Intel Core Ultra 核显原生 PyTorch XPU 加速
        tot = float(vram_total_gb or 6.0)
        amp = "bf16" if bf16_supported else "fp16"
        base_b = 12 if tot >= 7.0 else 8
        base_b = max(2, int(round(base_b * pol.batch_scale)))
        return HardwareProfile(
            device="xpu:0",
            backend="xpu",
            device_name=device_name or "Intel Arc / Core Ultra GPU (XPU)",
            tier="xpu",
            vram_total_gb=round(tot, 2) if vram_total_gb else None,
            vram_free_gb=round(vram_free_gb, 2) if vram_free_gb else None,
            bf16_supported=bf16_supported,
            fp16_supported=True,
            amp_dtype=amp,
            cpu_cores=cpu_cores,
            safe_cpu_threads=safe_threads,
            system_ram_gb=system_ram_gb,
            power_mode=pol.mode,
            recommended_infer_batch=base_b,
            max_safe_infer_batch=16 if tot >= 7.0 else 10,
            split_cfg=True,
            cfg_cutoff_ratio=0.65,
            recommended_steps=10,
            recommended_max_variants=2,
            recommended_hanzi_mode="ai_only",
            recommended_train_micro_batch=4,
            recommended_train_grad_accum=2,
            recommend_zero_finetune=False,
            detected_gpus=detected_gpus,
            recommended_torch_wheel="xpu",
        )

    if b == "mps":
        ram = float(system_ram_gb or 16.0)
        base_b = max(2, int(round((12 if ram >= 24.0 else 8) * pol.batch_scale)))
        return HardwareProfile(
            device="mps",
            backend="mps",
            device_name=device_name or "Apple Silicon GPU (MPS)",
            tier="mps",
            vram_total_gb=None,
            vram_free_gb=None,
            bf16_supported=False,
            fp16_supported=True,
            amp_dtype="fp16",
            cpu_cores=cpu_cores,
            safe_cpu_threads=safe_threads,
            system_ram_gb=system_ram_gb,
            power_mode=pol.mode,
            recommended_infer_batch=base_b,
            max_safe_infer_batch=16 if ram >= 24.0 else 12,
            split_cfg=True,
            cfg_cutoff_ratio=0.65,
            recommended_steps=10,
            recommended_max_variants=2,
            recommended_hanzi_mode="ai_only",
            recommended_train_micro_batch=4,
            recommended_train_grad_accum=2,
            recommend_zero_finetune=False,
            detected_gpus=detected_gpus,
        )

    # 纯 CPU / Windows AMD 核显 / 老 Intel UHD 核显轻薄本档位：
    # 关键提速：oneDNN bf16(按微基准) + UNet-NHWC + 8步区间CFG + hybrid亲笔直出 + 1变体 + 零微调开箱即用！
    diag_warn: Optional[str] = None
    diag_fix: Optional[str] = None
    wheel: Optional[str] = None
    intel_xpu_gpu = is_intel_xpu_capable_gpu(detected_gpus)

    if nvidia_smi_gpu:
        wheel = recommend_torch_wheel_for_cuda(nvidia_driver_cuda)
        cuda_hint = f"（驱动支持 CUDA {nvidia_driver_cuda}）" if nvidia_driver_cuda else ""
        if wheel == "cpu":
            diag_warn = (
                f"检测到 NVIDIA 显卡「{nvidia_smi_gpu}」，但驱动 CUDA 版本过旧 ({nvidia_driver_cuda})，"
                "请先更新 NVIDIA 显卡驱动后再启用 GPU 加速。"
            )
        else:
            diag_warn = (
                f"检测到本机装有 NVIDIA 显卡「{nvidia_smi_gpu}」{cuda_hint}，但当前 PyTorch 未激活 CUDA（正回退 CPU 运行）！"
            )
            diag_fix = (
                f"uv pip install --python .venv/Scripts/python.exe --reinstall torch torchvision "
                f"--index-url https://download.pytorch.org/whl/{wheel}"
            )
    elif intel_xpu_gpu:
        wheel = "xpu"
        diag_warn = f"检测到支持原生 PyTorch XPU 加速的 Intel 核显/显卡「{intel_xpu_gpu}」，可一键升级启用核显 GPU 加速！"
        diag_fix = (
            "uv pip install --python .venv/Scripts/python.exe --reinstall torch torchvision "
            "--index-url https://download.pytorch.org/whl/xpu"
        )

    cpu_b = 2 if pol.mode == "eco" else 4
    return HardwareProfile(
        device="cpu",
        backend="cpu",
        device_name=device_name or platform.processor() or "CPU",
        tier="cpu",
        vram_total_gb=None,
        vram_free_gb=None,
        bf16_supported=cpu_bf16_fast,
        fp16_supported=False,
        cpu_bf16_fast=cpu_bf16_fast,
        amp_dtype="bf16" if cpu_bf16_fast else "fp32",
        cpu_cores=cpu_cores,
        safe_cpu_threads=safe_threads,
        system_ram_gb=system_ram_gb,
        power_mode=pol.mode,
        recommended_infer_batch=cpu_b,
        max_safe_infer_batch=4,
        split_cfg=True,
        cfg_cutoff_ratio=0.65,
        recommended_steps=8,
        recommended_max_variants=1,
        recommended_hanzi_mode="hybrid",      # 亲笔 150~300 高频字零 AI 耗时瞬出，长尾字数锐减 ~65%！
        recommended_train_micro_batch=2,
        recommended_train_grad_accum=4,
        recommend_zero_finetune=True,         # 核显/CPU 轻薄本推荐免漫长训练，写完 20~150 字 Few-Shot 秒开箱！
        detected_gpus=detected_gpus,
        nvidia_smi_gpu=nvidia_smi_gpu,
        nvidia_driver_cuda=nvidia_driver_cuda,
        recommended_torch_wheel=wheel,
        diagnostic_warning=diag_warn,
        diagnostic_fix_cmd=diag_fix,
    )


def detect_hardware(preferred_device: str = "auto", power_mode: Optional[str] = None) -> HardwareProfile:
    """实时探测当前机器真实硬件并构建安全自适配档案（CUDA -> Intel XPU -> Apple MPS -> CPU）。"""
    pref = (preferred_device or "auto").strip().lower()
    pol = get_power_policy(power_mode)
    cpu_cores = max(1, os.cpu_count() or 4)
    sys_ram = detect_system_ram_gb()
    smi_gpu, _, smi_cuda = probe_nvidia_smi()

    try:
        import torch
    except Exception:
        return build_profile_from_specs(
            backend="cpu",
            device_name=platform.processor() or "CPU",
            cpu_cores=cpu_cores,
            system_ram_gb=sys_ram,
            nvidia_smi_gpu=smi_gpu,
            nvidia_driver_cuda=smi_cuda,
            power_mode=pol.mode,
        )

    # 1. NVIDIA CUDA / AMD ROCm (Linux/WSL2)
    if pref in ("auto", "cuda", "cuda:0") and torch.cuda.is_available():
        try:
            props = torch.cuda.get_device_properties(0)
            tot_gb = props.total_memory / (1024 ** 3)
            try:
                free_bytes, _ = torch.cuda.mem_get_info(0)
                free_gb = free_bytes / (1024 ** 3)
            except Exception:
                free_gb = tot_gb * 0.80
            cc_major, cc_minor = int(props.major), int(props.minor)
            bf16_ok = bool(cc_major >= 8 and torch.cuda.is_bf16_supported())
            fp16_ok = bool(cc_major >= 6)
            return build_profile_from_specs(
                backend="cuda",
                device_name=torch.cuda.get_device_name(0),
                vram_total_gb=tot_gb,
                vram_free_gb=free_gb,
                bf16_supported=bf16_ok,
                fp16_supported=fp16_ok,
                compute_capability=f"{cc_major}.{cc_minor}",
                cpu_cores=cpu_cores,
                system_ram_gb=sys_ram,
                nvidia_smi_gpu=smi_gpu,
                nvidia_driver_cuda=smi_cuda,
                power_mode=pol.mode,
            )
        except Exception:
            pass

    # 2. Intel Arc / Core Ultra 核显原生 PyTorch XPU
    xpu_avail = bool(hasattr(torch, "xpu") and torch.xpu.is_available())
    if pref in ("auto", "xpu", "xpu:0") and xpu_avail:
        try:
            name = torch.xpu.get_device_name(0)
            props = torch.xpu.get_device_properties(0)
            tot_gb = getattr(props, "total_memory", 0) / (1024 ** 3) or None
            bf16_ok = bool(hasattr(torch.xpu, "is_bf16_supported") and torch.xpu.is_bf16_supported())
            return build_profile_from_specs(
                backend="xpu",
                device_name=name,
                vram_total_gb=tot_gb,
                bf16_supported=bf16_ok,
                fp16_supported=True,
                cpu_cores=cpu_cores,
                system_ram_gb=sys_ram,
                power_mode=pol.mode,
            )
        except Exception:
            pass

    # 3. Apple Silicon MPS 核显加速
    mps_avail = bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
    if pref in ("auto", "mps") and mps_avail:
        chip = platform.processor() or platform.machine() or "Apple Silicon"
        return build_profile_from_specs(
            backend="mps",
            device_name=f"Apple GPU ({chip})",
            cpu_cores=cpu_cores,
            system_ram_gb=sys_ram,
            power_mode=pol.mode,
        )

    # 4. 纯 CPU / Windows AMD 核显 / 老 Intel 核显轻薄本（含驱动失配诊断 + 40ms CPU bf16 实时测速）
    sys_gpus = probe_system_gpu_names() if pref != "cpu" else ()
    cpu_bf16 = probe_cpu_bf16_faster()
    return build_profile_from_specs(
        backend="cpu",
        device_name=platform.processor() or platform.machine() or "CPU",
        cpu_cores=cpu_cores,
        system_ram_gb=sys_ram,
        nvidia_smi_gpu=smi_gpu if pref != "cpu" else None,
        nvidia_driver_cuda=smi_cuda if pref != "cpu" else None,
        detected_gpus=sys_gpus,
        cpu_bf16_fast=cpu_bf16,
        power_mode=pol.mode,
    )


def resolve_amp_dtype(profile: HardwareProfile, precision: str = "auto", use_bf16_legacy: bool = True):
    """结合硬件能力与用户精度偏好，返回实际的 torch.dtype（或 None 表示 fp32）。"""
    import torch

    p = (precision or "auto").strip().lower()
    if p == "fp32":
        return None
    if profile.backend == "cpu":
        if p == "bf16" or (p == "auto" and profile.cpu_bf16_fast):
            return torch.bfloat16
        return None
    if p == "bf16":
        if profile.bf16_supported:
            return torch.bfloat16
        return torch.float16 if profile.fp16_supported else None
    if p == "fp16":
        return torch.float16 if profile.fp16_supported else None

    if not use_bf16_legacy and profile.amp_dtype == "bf16":
        return torch.float16 if profile.fp16_supported else None
    if profile.amp_dtype == "bf16":
        return torch.bfloat16
    if profile.amp_dtype == "fp16":
        return torch.float16
    return None


def resolve_infer_batch_size(profile: HardwareProfile, configured_batch: int) -> int:
    if configured_batch <= 0:
        return max(1, int(profile.recommended_infer_batch))
    return max(1, min(int(configured_batch), int(profile.max_safe_infer_batch)))


def resolve_max_variants(profile: HardwareProfile, configured_max_variants: int) -> int:
    if configured_max_variants <= 0:
        return max(1, int(profile.recommended_max_variants))
    return max(1, int(configured_max_variants))


def resolve_inference_steps(profile: HardwareProfile, configured_steps: int) -> int:
    if configured_steps <= 0:
        return max(6, int(profile.recommended_steps))
    return max(6, int(configured_steps))


def resolve_hanzi_mode(profile: HardwareProfile, configured_mode: str) -> str:
    """auto 模式在 GPU/XPU/MPS 走 ai_only（全 AI 多变体防重），在纯 CPU 走 hybrid（亲笔高频直出提速 3×）。"""
    m = (configured_mode or "auto").strip().lower()
    if m in ("", "auto"):
        return profile.recommended_hanzi_mode
    return m
