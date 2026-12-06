"""
个人手写笔迹防过拟合轻量化微调模块（RTX 5070 3 分钟完成）。
改进点：
1. 自动从 dataset_manifest.json 筛取全部 CJK 汉字（不再写死 sheet_01~03，平滑支持 300 字表）；
2. 仅保存微调过的 unet + style_encoder（bf16 safetensors，约 189 MB），不冗余拷贝冻结的 content_encoder；
3. 复用统一模型构建器与缓存宋体渲染器，零重复代码。
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from PIL import Image, ImageDraw

from hwlab.config import ModelConfig, PathsConfig, is_cjk as is_cjk_char, load_pil_font
from hwlab.model.fontdiffuser_backend import (
    build_fontdiffuser_modules,
    ensure_fontdiffuser_on_path,
    render_content_char,
)

DEFAULT_VAL_UNSEEN = list("南京串联滤波充放衰峰零磁场强灵敏恒噪声激")


def _resolve_manifest_file(raw_path: str, dataset_dir: Path) -> Path:
    p = Path(raw_path)
    if p.exists():
        return p
    rel = dataset_dir / raw_path
    if rel.exists():
        return rel
    # 兼容旧路径迁移后的按文件名兜底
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
    """运行小样本防过拟合微调，返回最终黄金权重目录路径。"""
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset
    import torchvision.transforms as transforms

    ensure_fontdiffuser_on_path(paths.fontdiffuser_dir)
    from src import FontDiffuserDPMPipeline, FontDiffuserModel, FontDiffuserModelDPM

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    res = model_cfg.resolution
    print(f"[Trainer] Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    with open(paths.dataset_manifest_path, "r", encoding="utf-8") as f:
        records = json.load(f)
    hanzi_items = [r for r in records if is_cjk_char(r.get("char", ""))]
    if len(hanzi_items) < 20:
        raise ValueError(f"可用于微调的汉字样本不足（仅 {len(hanzi_items)} 个），请先完成采字切片。")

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
            print(f"[Trainer] Loaded {len(self.target_tensors)} Hanzi pairs.")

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

    unet, style_encoder, content_encoder, noise_scheduler, args = build_fontdiffuser_modules(
        fontdiffuser_dir=paths.fontdiffuser_dir,
        ckpt_dir=paths.base_ckpt_dir,
        base_ckpt_dir=paths.base_ckpt_dir,
        resolution=res,
    )
    for p in content_encoder.parameters():
        p.requires_grad = False
    content_encoder.eval()

    model = FontDiffuserModel(
        unet=unet, style_encoder=style_encoder, content_encoder=content_encoder
    ).to(device)

    dataset = _PersonalHanziDataset(hanzi_items)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=0)

    warmup_steps = min(40, max(1, max_steps // 10))
    optimizer = torch.optim.AdamW(
        [
            {"params": unet.parameters(), "lr": lr_unet},
            {"params": style_encoder.parameters(), "lr": lr_style},
        ],
        betas=(0.9, 0.999),
        weight_decay=1e-2,
    )

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, max_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    val_dir = paths.output_dir / "finetune_val"
    val_dir.mkdir(parents=True, exist_ok=True)
    ref_tensors = [dataset.target_tensors[i % len(dataset)] for i in range(4)]

    @torch.no_grad()
    def _eval_unseen(step_num: int):
        unet.eval()
        style_encoder.eval()
        dpm_model = FontDiffuserModelDPM(
            unet=unet, style_encoder=style_encoder, content_encoder=content_encoder
        ).to(device)
        dpm_model.eval()
        pipe = FontDiffuserDPMPipeline(
            model=dpm_model,
            ddpm_train_scheduler=noise_scheduler,
            model_type=args.model_type,
            guidance_type=args.guidance_type,
            guidance_scale=model_cfg.guidance_scale,
        )
        c_batch = torch.stack([tf(render_content_char(ch, res)) for ch in DEFAULT_VAL_UNSEEN]).to(device)
        s_batch = torch.stack([ref_tensors[i % len(ref_tensors)] for i in range(len(DEFAULT_VAL_UNSEEN))]).to(device)
        torch.manual_seed(seed)
        eval_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if (device.startswith("cuda") and torch.cuda.is_bf16_supported()) else torch.no_grad()
        with eval_ctx:
            gen_imgs = pipe.generate(
                content_images=c_batch,
                style_images=s_batch,
                batch_size=len(DEFAULT_VAL_UNSEEN),
                order=2,
                num_inference_step=model_cfg.num_inference_steps,
                content_encoder_downsample_size=3,
                t_start=None,
                t_end=None,
                dm_size=(res, res),
                algorithm_type="dpmsolver++",
                skip_type="time_uniform",
                method="multistep",
                correcting_x0_fn=None,
            )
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
        print(f"[Trainer] Saved validation board: {out_p}")

    from contextlib import nullcontext
    use_bf16 = bool(device.startswith("cuda") and torch.cuda.is_bf16_supported())
    global_step = 0
    t_start = time.time()
    running_diff, running_off = 0.0, 0.0
    print(f"[Trainer] Starting fine-tuning for {max_steps} steps (batch={batch_size}, {'bf16' if use_bf16 else 'fp32'})...")

    while global_step < max_steps:
        for batch in loader:
            if global_step >= max_steps:
                break
            unet.train()
            style_encoder.train()
            content_encoder.eval()

            c_imgs = batch["content"].to(device)
            s_imgs = batch["style"].to(device)
            t_imgs = batch["target"].to(device)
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

            amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else nullcontext()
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
                loss = diff_loss + 0.5 * offset_loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(unet.parameters()) + list(style_encoder.parameters()), 1.0)
            optimizer.step()
            scheduler.step()

            global_step += 1
            running_diff += diff_loss.item()
            running_off += offset_loss.item()

            if global_step % 50 == 0:
                print(
                    f"Step {global_step:4d}/{max_steps} | diff={running_diff/50:.4f} | "
                    f"off={running_off/50:.4f} | lr={scheduler.get_last_lr()[0]:.2e} | {time.time() - t_start:.1f}s"
                )
                running_diff, running_off = 0.0, 0.0

            if eval_every > 0 and global_step % eval_every == 0:
                _eval_unseen(global_step)
                if save_all_steps:
                    _save_delta_safetensors(unet, style_encoder, paths.personal_ckpt_dir.parent / f"step_{global_step}", global_step)

    _save_delta_safetensors(unet, style_encoder, paths.personal_ckpt_dir, global_step)
    print(f"[Trainer] Done in {time.time() - t_start:.1f}s -> saved delta safetensors to {paths.personal_ckpt_dir}")
    return paths.personal_ckpt_dir
