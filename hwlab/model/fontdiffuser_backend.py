"""
统一 FontDiffuser 模型加载与高性能 bf16 批量推理后端。
消除旧版 3 处重复加载代码，支持 safetensors/pth 双格式、冻结 content_encoder 自动复用、
宋体字模对象缓存与 RTX 5070 bf16 Tensor Core 加速。
"""

from __future__ import annotations

import os
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

from PIL import Image, ImageDraw
import cv2
import numpy as np

from hwlab.config import ModelConfig, PathsConfig, load_pil_font
from hwlab.model.base import FontGeneratorBackend


def _apply_physiological_content_warp(
    pil_img: Image.Image,
    variant_seed: int,
    strength: float = 1.0,
) -> Image.Image:
    """
    真人书写生理低频微形变（Content-Perturbed Diffusion Sampling）：
    strength=1.0 为常规多变体防重强度；高保真纠错模式可设为 0.25~0.35 仅留极轻手势差异。
    """
    st = float(np.clip(strength, 0.0, 1.5))
    if st <= 0.01:
        return pil_img
    rng = np.random.default_rng(variant_seed)
    arr = np.array(pil_img.convert("L"), dtype=np.uint8)
    h, w = arr.shape

    sx = float(rng.uniform(1.0 - 0.09 * st, 1.0 + 0.09 * st))
    sy = float(rng.uniform(1.0 - 0.08 * st, 1.0 + 0.08 * st))
    shear = float(rng.uniform(-0.055 * st, 0.055 * st))
    angle = float(rng.uniform(-3.0 * st, 3.0 * st))
    rad = np.deg2rad(angle)
    c, s = np.cos(rad), np.sin(rad)

    cx, cy = w * 0.5, h * 0.5
    M_rot = np.array([[c, -s], [s, c]], dtype=np.float32)
    M_sh = np.array([[1.0, shear], [0.0, 1.0]], dtype=np.float32)
    M_sc = np.array([[sx, 0.0], [0.0, sy]], dtype=np.float32)
    A = M_rot @ M_sh @ M_sc
    t = np.array([cx, cy], dtype=np.float32) - A @ np.array([cx, cy], dtype=np.float32)
    M = np.hstack([A, t[:, None]])

    warped = cv2.warpAffine(
        arr, M, (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255,
    )

    disp = 2.6 * st
    grid_dx = rng.uniform(-disp, disp, size=(3, 3)).astype(np.float32)
    grid_dy = rng.uniform(-disp, disp, size=(3, 3)).astype(np.float32)
    grid_dx[0, :] *= 0.45
    grid_dx[-1, :] *= 0.45
    grid_dy[:, 0] *= 0.45
    grid_dy[:, -1] *= 0.45

    dx = cv2.resize(grid_dx, (w, h), interpolation=cv2.INTER_CUBIC)
    dy = cv2.resize(grid_dy, (w, h), interpolation=cv2.INTER_CUBIC)
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    remapped = cv2.remap(
        warped, xs + dx, ys + dy,
        interpolation=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255,
    )
    return Image.fromarray(remapped).convert("RGB")


def render_content_char(
    ch: str,
    size: int = 96,
    variant_seed: Optional[int] = None,
    warp_strength: float = 1.0,
) -> Image.Image:
    """用缓存后的标准宋体渲染居中白底黑字内容图；传入 variant_seed 时施加生理低频微形变。"""
    font = load_pil_font("song", int(size * 0.78))
    canvas = Image.new("RGB", (size, size), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    bbox = draw.textbbox((0, 0), ch, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x = (size - tw) // 2 - bbox[0]
    y = (size - th) // 2 - bbox[1]
    draw.text((x, y), ch, fill=(0, 0, 0), font=font)
    if variant_seed is not None:
        return _apply_physiological_content_warp(canvas, variant_seed, strength=warp_strength)
    return canvas


def load_state_dict_flex(directory: Path, module_name: str, fallback_dir: Optional[Path] = None) -> dict:
    """
    灵活加载模块权重：优先同目录 .safetensors，其次 .pth；若缺失则自动回退到 fallback_dir。
    （使冻结未变的 content_encoder 无需重复拷贝保存，单份个人权重立省一半空间。）
    """
    import torch
    from safetensors.torch import load_file

    search_dirs = [directory] + ([fallback_dir] if fallback_dir is not None else [])
    for d in search_dirs:
        if d is None or not d.exists():
            continue
        st_path = d / f"{module_name}.safetensors"
        if st_path.exists():
            return load_file(str(st_path), device="cpu")
        pth_path = d / f"{module_name}.pth"
        if pth_path.exists():
            return torch.load(str(pth_path), map_location="cpu", weights_only=True)
    raise FileNotFoundError(
        f"未能加载 {module_name} 权重，已检索目录: {[str(x) for x in search_dirs]}"
    )


def ensure_fontdiffuser_on_path(fontdiffuser_dir: Path) -> None:
    fd_str = str(fontdiffuser_dir.resolve())
    if fd_str not in sys.path:
        sys.path.insert(0, fd_str)


def build_fontdiffuser_modules(
    fontdiffuser_dir: Path,
    ckpt_dir: Path,
    base_ckpt_dir: Optional[Path] = None,
    resolution: int = 96,
):
    """构建并加载 (unet, style_encoder, content_encoder, train_scheduler, args)。"""
    ensure_fontdiffuser_on_path(fontdiffuser_dir)
    from configs.fontdiffuser import get_parser
    from src import (
        build_content_encoder,
        build_ddpm_scheduler,
        build_style_encoder,
        build_unet,
    )

    parser = get_parser()
    args = parser.parse_args([])
    args.resolution = resolution
    args.style_image_size = (resolution, resolution)
    args.content_image_size = (resolution, resolution)

    unet = build_unet(args=args)
    unet.load_state_dict(load_state_dict_flex(ckpt_dir, "unet", base_ckpt_dir))

    style_encoder = build_style_encoder(args=args)
    style_encoder.load_state_dict(load_state_dict_flex(ckpt_dir, "style_encoder", base_ckpt_dir))

    content_encoder = build_content_encoder(args=args)
    content_encoder.load_state_dict(load_state_dict_flex(ckpt_dir, "content_encoder", base_ckpt_dir))

    train_scheduler = build_ddpm_scheduler(args=args)
    return unet, style_encoder, content_encoder, train_scheduler, args


class FontDiffuserBackend(FontGeneratorBackend):
    """本地 PyTorch + FontDiffuser 扩散补字引擎（支持 bf16 加速与风格检索钩子）。"""

    def __init__(
        self,
        paths: PathsConfig,
        model_cfg: ModelConfig,
        style_selector: Optional[Callable[[str, int, Sequence[Path]], Path]] = None,
    ):
        self.paths = paths
        self.cfg = model_cfg
        self.style_selector = style_selector
        self._pipe = None
        self._device: Optional[str] = None
        self._tf = None
        self._style_tensor_cache = {}

    def is_ready(self) -> bool:
        if not self.paths.fontdiffuser_dir.exists():
            return False
        has_personal = (
            (self.paths.personal_ckpt_dir / "unet.safetensors").exists()
            or (self.paths.personal_ckpt_dir / "unet.pth").exists()
        )
        has_base = (self.paths.base_ckpt_dir / "content_encoder.pth").exists()
        return has_personal and has_base

    def _ensure_loaded(self) -> None:
        if self._pipe is not None:
            return
        import torch
        import torchvision.transforms as transforms

        ensure_fontdiffuser_on_path(self.paths.fontdiffuser_dir)
        from src import FontDiffuserDPMPipeline, FontDiffuserModelDPM

        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        ckpt_dir = self.paths.personal_ckpt_dir
        if not (ckpt_dir.exists() and ((ckpt_dir / "unet.safetensors").exists() or (ckpt_dir / "unet.pth").exists())):
            print(f"[FontDiffuserBackend] 个人权重未就绪 ({ckpt_dir})，自动回退至官方底模。")
            ckpt_dir = self.paths.base_ckpt_dir

        unet, style_encoder, content_encoder, train_scheduler, args = build_fontdiffuser_modules(
            fontdiffuser_dir=self.paths.fontdiffuser_dir,
            ckpt_dir=ckpt_dir,
            base_ckpt_dir=self.paths.base_ckpt_dir,
            resolution=self.cfg.resolution,
        )
        model = FontDiffuserModelDPM(
            unet=unet,
            style_encoder=style_encoder,
            content_encoder=content_encoder,
        ).to(device)
        model.eval()

        self._pipe = FontDiffuserDPMPipeline(
            model=model,
            ddpm_train_scheduler=train_scheduler,
            model_type=args.model_type,
            guidance_type=args.guidance_type,
            guidance_scale=self.cfg.guidance_scale,
        )
        self._device = device
        self._tf = transforms.Compose([
            transforms.Resize((self.cfg.resolution, self.cfg.resolution), interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ])
        bf16_ok = bool(self.cfg.use_bf16 and device.startswith("cuda") and torch.cuda.is_bf16_supported())
        bf16_tag = "bf16" if bf16_ok else "fp32"
        eff_bs = self._effective_batch_size()
        print(
            f"[FontDiffuserBackend] Loaded {ckpt_dir.name} on {device} ({bf16_tag}, steps={self.cfg.num_inference_steps}, "
            f"batch={eff_bs}/{self.cfg.batch_size})",
            flush=True,
        )
        if device == "cpu":
            print(
                "[FontDiffuserBackend] 警告：当前正在使用 CPU 推理（速度极慢）！如本机有 NVIDIA 显卡，请检查 CUDA 版 PyTorch 是否安装正确。",
                flush=True,
            )

    def _effective_batch_size(self) -> int:
        """按显存容量自动限制安全 batch_size，防止 8 GB 笔记本显卡触发 Windows 共享内存龟速换页！"""
        cfg_bs = max(1, int(self.cfg.batch_size))
        if self._device == "cpu":
            return min(cfg_bs, 4)
        try:
            import torch
            if torch.cuda.is_available():
                vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
                if vram_gb <= 6.5:
                    return min(cfg_bs, 8)
                if vram_gb <= 9.0:
                    return min(cfg_bs, 16)
                if vram_gb <= 12.5:
                    return min(cfg_bs, 32)
        except Exception:
            pass
        return cfg_bs

    def _load_style_tensor(self, path: Path):
        key = str(path)
        if key not in self._style_tensor_cache:
            im = Image.open(path).convert("RGB")
            self._style_tensor_cache[key] = self._tf(im)
        return self._style_tensor_cache[key]

    def generate_batch(
        self,
        chars: Sequence[str],
        style_image_paths: Sequence[Path],
        seed: int = 1000,
        variant_seeds: Optional[Sequence[Optional[int]]] = None,
        guidance_scale: Optional[float] = None,
        warp_strength: float = 1.0,
    ) -> List[Image.Image]:
        if not chars:
            return []
        if not style_image_paths:
            raise ValueError("style_image_paths 不能为空：至少需要 1 张亲笔汉字 96x96 参考图。")

        self._ensure_loaded()
        import torch

        assert self._pipe is not None and self._device is not None and self._tf is not None
        orig_cfg = self._pipe.guidance_scale
        if guidance_scale is not None:
            self._pipe.guidance_scale = float(guidance_scale)
        res = self.cfg.resolution
        batch_sz = self._effective_batch_size()
        use_bf16 = bool(self.cfg.use_bf16 and self._device.startswith("cuda") and torch.cuda.is_bf16_supported())
        results: List[Image.Image] = []

        try:
            for start in range(0, len(chars), batch_sz):
                chunk = chars[start : start + batch_sz]
                content_tensors = []
                for idx, ch in enumerate(chunk):
                    g_idx = start + idx
                    v_seed = variant_seeds[g_idx] if (variant_seeds is not None and g_idx < len(variant_seeds)) else None
                    content_tensors.append(
                        self._tf(render_content_char(ch, res, variant_seed=v_seed, warp_strength=warp_strength))
                    )
                content_batch = torch.stack(content_tensors).to(self._device)

                style_tensors = []
                exact_pair = (self.style_selector is None) and (len(style_image_paths) == len(chars))
                for idx, ch in enumerate(chunk):
                    g_idx = start + idx
                    if self.style_selector is not None:
                        s_path = self.style_selector(ch, g_idx, style_image_paths)
                    elif exact_pair:
                        s_path = style_image_paths[g_idx]
                    else:
                        s_path = style_image_paths[(g_idx + seed) % len(style_image_paths)]
                    style_tensors.append(self._load_style_tensor(s_path))
                style_batch = torch.stack(style_tensors).to(self._device)

                torch.manual_seed(seed + start)
                ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else nullcontext()
                with torch.no_grad(), ctx:
                    gen_imgs = self._pipe.generate(
                        content_images=content_batch,
                        style_images=style_batch,
                        batch_size=len(chunk),
                        order=2,
                        num_inference_step=self.cfg.num_inference_steps,
                        content_encoder_downsample_size=3,
                        t_start=None,
                        t_end=None,
                        dm_size=(res, res),
                        algorithm_type="dpmsolver++",
                        skip_type="time_uniform",
                        method="multistep",
                        correcting_x0_fn=None,
                    )
                results.extend(gen_imgs)
                del content_batch, style_batch
                if self._device.startswith("cuda"):
                    torch.cuda.empty_cache()
        finally:
            self._pipe.guidance_scale = orig_cfg

        return results

    def close(self) -> None:
        if self._pipe is not None:
            self._pipe = None
            self._style_tensor_cache.clear()
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
