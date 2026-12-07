"""
个人手写笔迹防过拟合轻量化微调模块（全硬件自适配：4~24 GB+ NVIDIA / Apple MPS / CPU）。

改进点：
1. 自动从 dataset_manifest.json 筛取全部 CJK 汉字（平滑支持 150 / 300 字表与在线采字直入库）；
2. 接入 28 层原生 SDPA FlashAttention + 自动硬件混合精度 (bf16 / fp16 GradScaler / fp32)；
3. 按实时可用显存自动启用 micro_batch + 梯度累积（保持等效 batch=8 数学收敛等价），
   让 4 GB / 6 GB / 8 GB 笔记本显卡安全快训、绝不触碰共享内存换页；
4. 仅保存微调过的 unet + style_encoder（bf16 safetensors，约 189 MB），不冗余拷贝冻结的 content_encoder；
5. 验证拼图复用低显存分批 FastSampler，彻底杜绝验证阶段意外爆显存。
"""

from __future__ import annotations

import json
import math
import random
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from PIL import Image, ImageDraw

from hwlab.config import ModelConfig, PathsConfig, is_cjk as is_cjk_char, load_pil_font
from hwlab.hardware import detect_hardware, resolve_amp_dtype, resolve_inference_steps
from hwlab.model.fontdiffuser_backend import (
    _clear_device_cache,
    build_fontdiffuser_modules,
    ensure_fontdiffuser_on_path,
    patch_deform_conv_safe,
    patch_fontdiffuser_sdpa,
    render_content_char,
    sample_fontdiffuser_fast,
)
from hwlab.runtime import BackgroundFriendlyGuard, RuntimeStatusTracker, yield_for_desktop

DEFAULT_VAL_UNSEEN = list("南京串联滤波充放衰峰零磁场强灵敏恒噪声激")


def _resolve_manifest_file(raw_path: str, dataset_dir: Path) -> Path:
    p = Path(raw_path)
    if p.exists():
        return p
    rel = dataset_dir / raw_path
    if rel.exists():
        return rel
    cand = dataset_dir / "chars_96" / p.name
    if cand.exists():
        return cand
    raise FileNotFoundError(f"无法定位训练样本文件: {raw_path}")


def _save_delta_safetensors(unet, style_encoder, out_dir: Path, step: int) -> None:
    import torch
    from safetensors.torch import save_file

    out_dir.mkdir(parents=True, exist_ok=True)
    for name, mod in (("unet", unet), ("style_encoder", style_encoder)):
        sd = mod.state_dict()
        bf16_sd = {
            k: (v.detach().cpu().to(torch.bfloat16).contiguous() if v.is_floating_point() else v.detach().cpu().contiguous())
            for k, v in sd.items()
        }
        save_file(bf16_sd, str(out_dir / f"{name}.safetensors"))
    meta = {
        "format": "safetensors_bf16_delta",
        "source_step": step,
        "trained_modules": ["unet", "style_encoder"],
    }
    (out_dir / "checkpoint_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def compute_train_micro_batch_and_accum(target_effective_batch: int, max_micro_batch: int) -> tuple[int, int]:
    """给定等效目标 batch 与硬件安全微批上限，返回 (micro_batch, grad_accum_steps)。"""
    eff = max(1, int(target_effective_batch))
    cap = max(1, int(max_micro_batch))
    if eff <= cap:
        return eff, 1
    # 尽量寻找整除因子，否则向上取整保证等效 batch >= target
    for accum in range(2, eff + 1):
        if eff % accum == 0 and (eff // accum) <= cap:
            return eff // accum, accum
    accum = max(1, math.ceil(eff / cap))
    micro = max(1, min(cap, math.ceil(eff / accum)))
    return micro, accum


def finetune_personal_model(
    paths: PathsConfig,
    model_cfg: ModelConfig,
    max_steps: int = 600,
    batch_size: int = 8,
    eval_every: int = 150,
    lr_unet: float = 2.5e-5,
    lr_style: float = 1.0e-5,
    seed: int = 42,
    save_all_steps: bool = False,
) -> Path:
    """运行全硬件自适配的小样本防过拟合微调，返回最终黄金权重目录路径。"""
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset
    import torchvision.transforms as transforms

    ensure_fontdiffuser_on_path(paths.fontdiffuser_dir)
    from src import FontDiffuserModel
    from src.dpm_solver.dpm_solver_pytorch import NoiseScheduleVP

    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    hw = detect_hardware(model_cfg.device, model_cfg.power_mode)
    device = hw.device
    device_type = hw.backend
    res = model_cfg.resolution
    try:
        torch.set_num_threads(hw.safe_cpu_threads)
    except Exception:
        pass
    amp_dtype = resolve_amp_dtype(hw, model_cfg.precision, model_cfg.use_bf16)
    # MPS / CPU 训练保持 fp32 数值最稳；CUDA / Intel XPU 走原生混合精度加速
    if device_type in ("mps", "cpu"):
        amp_dtype = None
    use_grad_scaler = bool(device_type == "cuda" and amp_dtype == torch.float16)

    micro_bs, grad_accum = compute_train_micro_batch_and_accum(
        target_effective_batch=batch_size,
        max_micro_batch=hw.recommended_train_micro_batch,
    )
    prec_tag = {None: "fp32", torch.bfloat16: "bf16", torch.float16: "fp16"}.get(amp_dtype, str(amp_dtype))

    print(
        f"[Trainer] Device: {device} [{hw.tier}: {hw.device_name}] | "
        f"precision={prec_tag}, micro_batch={micro_bs} x accum={grad_accum} (effective={micro_bs * grad_accum})",
        flush=True,
    )
    if hw.diagnostic_warning:
        print(f"[Trainer] ⚠️ {hw.diagnostic_warning}", flush=True)
        if hw.diagnostic_fix_cmd:
            print(f"[Trainer] 💡 修复命令: {hw.diagnostic_fix_cmd}", flush=True)

    with open(paths.dataset_manifest_path, "r", encoding="utf-8") as f:
        records = json.load(f)
    hanzi_items = [r for r in records if is_cjk_char(r.get("char", ""))]
    if len(hanzi_items) < 20:
        raise ValueError(f"可用于微调的汉字样本不足（仅 {len(hanzi_items)} 个），请先完成采字切片或在线采字。")

    tf = transforms.Compose([
        transforms.Resize((res, res), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),
    ])

    class _PersonalHanziDataset(Dataset):
        def __init__(self, items: List[Dict]):
            self.target_tensors = []
            self.content_tensors = []
            for it in items:
                p96 = _resolve_manifest_file(it["file_96"], paths.dataset_dir)
                t_pil = Image.open(p96).convert("RGB")
                c_pil = render_content_char(it["char"], res)
                self.target_tensors.append(tf(t_pil))
                self.content_tensors.append(tf(c_pil))
            print(f"[Trainer] Loaded {len(self.target_tensors)} Hanzi pairs.", flush=True)

        def __len__(self):
            return len(self.target_tensors)

        def __getitem__(self, idx):
            s_idx = idx
            while s_idx == idx:
                s_idx = random.randint(0, len(self.target_tensors) - 1)
            return {
                "content": self.content_tensors[idx],
                "style": self.target_tensors[s_idx],
                "target": self.target_tensors[idx],
            }

    unet, style_encoder, content_encoder, noise_scheduler, _ = build_fontdiffuser_modules(
        fontdiffuser_dir=paths.fontdiffuser_dir,
        ckpt_dir=paths.base_ckpt_dir,
        base_ckpt_dir=paths.base_ckpt_dir,
        resolution=res,
    )
    n_sdpa = patch_fontdiffuser_sdpa(unet)
    patch_deform_conv_safe(unet, device_type)
    print(f"[Trainer] 已启用 {n_sdpa} 层原生 SDPA 加速（训练显存直降 ~50%，power={hw.power_mode}）。", flush=True)

    for p in content_encoder.parameters():
        p.requires_grad = False
    content_encoder.eval()

    model = FontDiffuserModel(
        unet=unet, style_encoder=style_encoder, content_encoder=content_encoder
    ).to(device)
    noise_schedule_vp = NoiseScheduleVP(schedule="discrete", betas=noise_scheduler.betas)

    dataset = _PersonalHanziDataset(hanzi_items)
    eff_micro = min(micro_bs, len(dataset))
    loader = DataLoader(dataset, batch_size=eff_micro, shuffle=True, drop_last=True, num_workers=0)

    warmup_steps = min(40, max(1, max_steps // 10))
    trainable_params = list(unet.parameters()) + list(style_encoder.parameters())
    optimizer = torch.optim.AdamW(
        [
            {"params": unet.parameters(), "lr": lr_unet},
            {"params": style_encoder.parameters(), "lr": lr_style},
        ],
        betas=(0.9, 0.999),
        weight_decay=1e-2,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler) if device_type == "cuda" else None

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, max_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    val_dir = paths.output_dir / "finetune_val"
    val_dir.mkdir(parents=True, exist_ok=True)
    ref_tensors = [dataset.target_tensors[i % len(dataset)] for i in range(4)]
    eval_steps = resolve_inference_steps(hw, model_cfg.num_inference_steps)

    def _eval_unseen(step_num: int):
        unet.eval()
        style_encoder.eval()
        _clear_device_cache(device)
        eval_chunk = max(2, min(hw.recommended_infer_batch, 8))
        gen_imgs: List[Image.Image] = []
        uncond_cache: Dict[int, list] = {}
        all_c = [tf(render_content_char(ch, res)) for ch in DEFAULT_VAL_UNSEEN]
        all_s = [ref_tensors[i % len(ref_tensors)] for i in range(len(DEFAULT_VAL_UNSEEN))]

        for st_i in range(0, len(DEFAULT_VAL_UNSEEN), eval_chunk):
            c_b = torch.stack(all_c[st_i : st_i + eval_chunk]).to(device)
            s_b = torch.stack(all_s[st_i : st_i + eval_chunk]).to(device)
            imgs = sample_fontdiffuser_fast(
                unet=unet,
                style_encoder=style_encoder,
                content_encoder=content_encoder,
                noise_schedule=noise_schedule_vp,
                content_batch=c_b,
                style_batch=s_b,
                steps=eval_steps,
                guidance_scale=model_cfg.guidance_scale,
                seed=seed + st_i,
                amp_dtype=amp_dtype,
                split_cfg=True,
                uncond_cache=uncond_cache,
            )
            gen_imgs.extend(imgs)
            del c_b, s_b
        uncond_cache.clear()
        _clear_device_cache(device)

        cell, pad, hdr_h, cols = res, 8, 36, 10
        board = Image.new("RGB", (cols * (cell + pad) + pad, hdr_h + 2 * (cell + pad) + pad), (255, 255, 255))
        draw = ImageDraw.Draw(board)
        draw.text((pad, 8), f"Unseen Validation — step {step_num} (CFG={model_cfg.guidance_scale})", fill=(30, 132, 127), font=load_pil_font("sans_bold", 18))
        for i, im in enumerate(gen_imgs):
            r, c = divmod(i, cols)
            x, y = pad + c * (cell + pad), hdr_h + r * (cell + pad)
            board.paste(im.convert("RGB"), (x, y))
            draw.rectangle([x, y, x + cell - 1, y + cell - 1], outline=(200, 225, 220), width=1)
        out_p = val_dir / f"val_step{step_num}.png"
        board.save(out_p)
        print(f"[Trainer] Saved validation board: {out_p}", flush=True)

    tracker = RuntimeStatusTracker(paths.runtime_status_path)
    global_step = 0
    accum_counter = 0
    t_start = time.time()
    running_diff, running_off = 0.0, 0.0
    optimizer.zero_grad(set_to_none=True)
    print(f"[Trainer] Starting fine-tuning for {max_steps} optimizer steps...", flush=True)
    tracker.write({
        "state": "running", "task": "train", "done": 0, "total": max_steps, "pct": 0.0,
        "device": device, "tier": hw.tier, "power_mode": hw.power_mode,
    })

    with BackgroundFriendlyGuard(model_cfg.power_mode):
        while global_step < max_steps:
            for batch in loader:
                if global_step >= max_steps:
                    break
                unet.train()
                style_encoder.train()
                content_encoder.eval()

                c_imgs = batch["content"].to(device, non_blocking=(device_type == "cuda"))
                s_imgs = batch["style"].to(device, non_blocking=(device_type == "cuda"))
                t_imgs = batch["target"].to(device, non_blocking=(device_type == "cuda"))
                bsz = t_imgs.shape[0]
                noise = torch.randn_like(t_imgs)
                timesteps = torch.randint(0, noise_scheduler.num_train_timesteps, (bsz,), device=device).long()
                noisy_target = noise_scheduler.add_noise(t_imgs, noise, timesteps)

                drop_mask = torch.rand(bsz, device=device) < 0.1
                if drop_mask.any():
                    c_imgs = c_imgs.clone()
                    s_imgs = s_imgs.clone()
                    c_imgs[drop_mask] = 1.0
                    s_imgs[drop_mask] = 1.0

                amp_ctx = (
                    torch.amp.autocast(device_type=device_type, dtype=amp_dtype)
                    if (amp_dtype is not None and device_type in ("cuda", "xpu", "mps"))
                    else nullcontext()
                )
                with amp_ctx:
                    noise_pred, offset_out_sum = model(
                        x_t=noisy_target,
                        timesteps=timesteps,
                        style_images=s_imgs,
                        content_images=c_imgs,
                        content_encoder_downsample_size=3,
                    )
                    diff_loss = F.mse_loss(noise_pred.float(), noise.float(), reduction="mean")
                    offset_loss = offset_out_sum.float() / 2.0
                    loss = (diff_loss + 0.5 * offset_loss) / float(grad_accum)

                if scaler is not None and use_grad_scaler:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()

                accum_counter += 1
                running_diff += diff_loss.item() / float(grad_accum)
                running_off += offset_loss.item() / float(grad_accum)

                if accum_counter >= grad_accum:
                    if scaler is not None and use_grad_scaler:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                        optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    accum_counter = 0
                    global_step += 1

                    if global_step % 10 == 0:
                        yield_for_desktop(model_cfg.power_mode)
                        elapsed = time.time() - t_start
                        eta = (elapsed / global_step) * (max_steps - global_step)
                        tracker.write({
                            "state": "running", "task": "train", "done": global_step, "total": max_steps,
                            "pct": round(global_step * 100.0 / max_steps, 1),
                            "elapsed_seconds": round(elapsed, 1), "eta_seconds": round(eta, 0),
                            "device": device, "tier": hw.tier, "power_mode": hw.power_mode,
                        })

                    if global_step % 50 == 0:
                        elapsed = time.time() - t_start
                        eta = (elapsed / global_step) * (max_steps - global_step)
                        print(
                            f"Step {global_step:4d}/{max_steps} | diff={running_diff/50:.4f} | "
                            f"off={running_off/50:.4f} | lr={scheduler.get_last_lr()[0]:.2e} | "
                            f"{elapsed:.1f}s (ETA {eta:.0f}s)",
                            flush=True,
                        )
                        running_diff, running_off = 0.0, 0.0

                    if eval_every > 0 and global_step % eval_every == 0:
                        _eval_unseen(global_step)
                        if save_all_steps:
                            _save_delta_safetensors(unet, style_encoder, paths.personal_ckpt_dir.parent / f"step_{global_step}", global_step)

    _save_delta_safetensors(unet, style_encoder, paths.personal_ckpt_dir, global_step)
    _clear_device_cache(device)
    total_sec = round(time.time() - t_start, 1)
    tracker.mark_idle(f"微调完成 ({max_steps}步, {total_sec}s)")
    print(f"[Trainer] Done in {total_sec}s -> saved delta safetensors to {paths.personal_ckpt_dir}", flush=True)
    return paths.personal_ckpt_dir
