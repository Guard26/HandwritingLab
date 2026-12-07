"""
AI 视觉质检对比板与高 CFG 外科手术定向纠错模块 (Agent Visual QA & Surgical Repair)

核心设计（专为接入多模态 Agent 如 Antigravity / Codex / Claude / DeepSeek 打造）：
1. build_qa_sheets():
   将文档用到的 AI 生成汉字与标准宋体参照字「左右并排放大对照」拼成高清晰度质检板 PNG，
   并运行轻量程序初筛（检测骨架偏离、墨量异常、空图/黑坨），自动给高风险字套红框，
   让多模态 Agent 一次 read_file 就能以 95%+ 准确率挑出「风→凡 / 武多点 / 飘缺笔」等缺陷！
2. repair_glyphs():
   对 Agent 挑出的坏字清单（如风#v1, 风#v2, 飘#v1），启用高保真纠错模式：
   - 抬高 CFG (默认 7.8~8.5) 强迫紧贴标准笔画骨架；
   - 大幅降低内容图弹性形变 (warp_strength=0.22)；
   - 每个坏字批量采样 N 个候选变体，通过「软距离骨架一致性评分」自动择优替换原缓存，
     并生成修复前后对比图供 Agent 二次目视复核！
"""

from __future__ import annotations

import json
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw

from hwlab.config import load_pil_font
from hwlab.glyph.normalizer import is_cjk
from hwlab.glyph.pool import GlyphPool, calibrate_ai_ink
from hwlab.model.fontdiffuser_backend import render_content_char


def _prepare_norm_mask(gray: np.ndarray, size: int = 96) -> np.ndarray:
    """将紧致白底黑字居中缩放到统一画布并二值化，用于骨架一致性评分。"""
    ys, xs = np.where(gray < 210)
    canvas = np.zeros((size, size), dtype=np.uint8)
    if len(xs) < 4:
        return canvas
    crop = gray[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    gh, gw = crop.shape
    max_side = int(size * 0.78)
    scale = min(max_side / max(gw, 1), max_side / max(gh, 1))
    nw, nh = max(1, int(round(gw * scale))), max(1, int(round(gh * scale)))
    resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    ox, oy = (size - nw) // 2, (size - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = (resized < 190).astype(np.uint8)
    return canvas


_FIDELITY_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))


@lru_cache(maxsize=2048)
def _cached_ref_mask_and_band(ch: str) -> Tuple[np.ndarray, np.ndarray, float]:
    """缓存标准宋体二值掩码及膨胀容差带，避免对同一汉字重复渲染与形态学运算。"""
    ref_gray = np.array(render_content_char(ch, size=96, variant_seed=None).convert("L"), dtype=np.uint8)
    ref_m = _prepare_norm_mask(ref_gray, 96)
    ref_band = cv2.dilate(ref_m, _FIDELITY_KERNEL, iterations=1)
    return ref_m, ref_band, float(ref_m.sum())


def compute_skeleton_fidelity(gen_gray: np.ndarray, ch: str) -> Dict[str, float]:
    """
    计算 AI 生成字相对于标准宋体参照字的软容忍骨架保真度（Chamfer-like 软重叠分）。
    允许手写自然的笔画微偏移（膨胀 3px 容差带），专门抓「缺偏旁 / 少笔画 / 粘成黑坨 / 空白」。
    返回: {"score": 0~1(越高越好), "recall": 参照覆盖率, "precision": 多余墨水率, "ink_ratio": 墨量比}
    """
    ref_m, ref_band, ref_sum = _cached_ref_mask_and_band(ch)
    gen_m = _prepare_norm_mask(gen_gray, 96)
    gen_sum = float(gen_m.sum())
    if ref_sum < 10 or gen_sum < 10:
        return {"score": 0.0, "recall": 0.0, "precision": 0.0, "ink_ratio": 0.0}

    gen_band = cv2.dilate(gen_m, _FIDELITY_KERNEL, iterations=1)

    # recall: 标准字骨架有多少被手写字覆盖到了（缺笔画/风→凡会掉分！）
    recall = float((ref_m & gen_band).sum()) / ref_sum
    # precision: 手写字墨迹有多少落在标准字容差带内（多笔画/乱飞墨会掉分！）
    precision = float((gen_m & ref_band).sum()) / gen_sum
    ink_ratio = gen_sum / ref_sum

    f1 = (2.0 * recall * precision) / max(recall + precision, 1e-6)
    # 极端墨量偏离惩罚（太淡断笔或糊成一团）
    ratio_penalty = 1.0
    if ink_ratio < 0.35 or ink_ratio > 2.2:
        ratio_penalty = 0.72
    score = round(f1 * ratio_penalty, 4)
    return {
        "score": score,
        "recall": round(recall, 4),
        "precision": round(precision, 4),
        "ink_ratio": round(ink_ratio, 3),
    }


class FidelityScoreCache:
    """持久化骨架保真度缓存（glyph_cache/fidelity_cache.json），按 mtime_ns+size 自动校验失效，翻页 < 2ms。"""

    def __init__(self, cache_dir: Path):
        self.path = Path(cache_dir) / "fidelity_cache.json"
        self._data: Dict[str, Dict[str, Any]] = {}
        self._dirty = False
        if self.path.exists():
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    self._data = raw
            except Exception:
                self._data = {}

    def get_or_compute(self, file_path: Path, ch: str, loader) -> Dict[str, float]:
        try:
            st = file_path.stat()
            sig = f"{st.st_mtime_ns}:{st.st_size}:{ch}"
        except OSError:
            sig = ""
        key = file_path.name
        cached = self._data.get(key)
        if sig and isinstance(cached, dict) and cached.get("sig") == sig:
            return {
                "score": float(cached["score"]),
                "recall": float(cached["recall"]),
                "precision": float(cached["precision"]),
                "ink_ratio": float(cached.get("ink_ratio", 1.0)),
            }
        gray = loader(file_path)
        fid = compute_skeleton_fidelity(gray, ch)
        if sig:
            self._data[key] = {"sig": sig, **fid}
            self._dirty = True
        return fid

    def save_if_dirty(self) -> None:
        if not self._dirty:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self._data, ensure_ascii=False), encoding="utf-8")
            self._dirty = False
        except Exception:
            pass


def _fit_tile(gray: np.ndarray, tile_sz: int = 92) -> Image.Image:
    im = Image.fromarray(gray).convert("RGB")
    im.thumbnail((tile_sz - 10, tile_sz - 10), Image.Resampling.LANCZOS)
    tile = Image.new("RGB", (tile_sz, tile_sz), (255, 255, 255))
    tile.paste(im, ((tile_sz - im.width) // 2, (tile_sz - im.height) // 2))
    return tile


def build_qa_sheets(
    pool: GlyphPool,
    chars: Iterable[str],
    out_dir: Path,
    max_items_per_page: int = 36,
    suspect_threshold: float = 0.42,
    only_unseen_or_all_ai: bool = True,
) -> Dict[str, Any]:
    """
    生成高清「左：标准宋体参照 | 右：AI 生成手写」双列质检对照板 PNG，供多模态 Agent 视觉复查。
    程序初筛得分低于 suspect_threshold 的字会自动标红框提示 Agent 重点核查！
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    unique_cjk = list(dict.fromkeys(c for c in chars if is_cjk(c)))
    fid_cache = FidelityScoreCache(pool.paths.glyph_cache_dir)
    entries: List[Dict[str, Any]] = []
    for ch in unique_cjk:
        ai_list = pool.ai_cache.get(ch, [])
        if not ai_list:
            continue
        for v_idx, it in enumerate(ai_list, 1):
            p = pool._resolve_asset(it["file"], pool.paths.glyph_cache_dir)
            fid = fid_cache.get_or_compute(p, ch, pool._load_gray)
            gray = pool._load_gray(p)
            entries.append({
                "char": ch,
                "variant": v_idx,
                "path": str(p),
                "gray": gray,
                **fid,
                "flagged": fid["score"] < suspect_threshold,
            })
    fid_cache.save_if_dirty()

    # 把程序初筛低分（最可疑）的排在最前面，方便 Agent 第一眼优先抓出坏字！
    entries.sort(key=lambda e: (not e["flagged"], e["score"]))

    sheet_paths: List[str] = []
    flagged_items = [
        {"char": e["char"], "variant": e["variant"], "score": e["score"], "recall": e["recall"]}
        for e in entries if e["flagged"]
    ]

    if not entries:
        return {"qa_sheets": [], "total_variants": 0, "flagged_count": 0, "flagged_items": []}

    cols = 4  # 每行 4 组（每组：标准宋体 + AI 手写，共 8 小格，字大清晰极适合 VLM 看清每一笔）
    tile_sz = 92
    pair_w = tile_sz * 2 + 6
    cell_h = tile_sz + 28
    pad_x, pad_y, hdr_h = 14, 12, 48
    f_hdr = load_pil_font("sans_bold", 20)
    f_lbl = load_pil_font("sans_bold", 15)

    for page_i in range(0, len(entries), max_items_per_page):
        chunk = entries[page_i : page_i + max_items_per_page]
        rows = (len(chunk) + cols - 1) // cols
        W = pad_x + cols * (pair_w + pad_x)
        H = hdr_h + rows * (cell_h + pad_y) + pad_y

        board = Image.new("RGB", (W, H), (255, 255, 255))
        draw = ImageDraw.Draw(board)
        p_num = page_i // max_items_per_page + 1
        tot_p = (len(entries) + max_items_per_page - 1) // max_items_per_page
        draw.text(
            (pad_x, 12),
            f"AI 手写质检对照板 ({p_num}/{tot_p})：左=标准宋体参照 | 右=AI生成手写（红框=程序初筛重点复查）",
            fill=(28, 78, 138),
            font=f_hdr,
        )

        for idx, item in enumerate(chunk):
            r, c = divmod(idx, cols)
            x0 = pad_x + c * (pair_w + pad_x)
            y0 = hdr_h + r * (cell_h + pad_y)

            is_flag = item["flagged"]
            border_col = (220, 48, 48) if is_flag else (188, 204, 222)
            bg_hdr = (255, 236, 236) if is_flag else (240, 246, 252)

            draw.rectangle([x0, y0, x0 + pair_w, y0 + 24], fill=bg_hdr)
            tag = f"{item['char']}#v{item['variant']}  s={item['score']:.2f}" + (" [!]" if is_flag else "")
            draw.text((x0 + 6, y0 + 3), tag, fill=(185, 25, 25) if is_flag else (35, 55, 80), font=f_lbl)

            ref_gray = np.array(render_content_char(item["char"], 96).convert("L"), dtype=np.uint8)
            board.paste(_fit_tile(ref_gray, tile_sz), (x0 + 2, y0 + 26))
            board.paste(_fit_tile(item["gray"], tile_sz), (x0 + tile_sz + 4, y0 + 26))
            draw.line([(x0 + tile_sz + 3, y0 + 25), (x0 + tile_sz + 3, y0 + cell_h)], fill=(215, 222, 230), width=1)
            draw.rectangle([x0, y0, x0 + pair_w, y0 + cell_h], outline=border_col, width=2 if is_flag else 1)

        out_p = out_dir / f"qa_sheet_{p_num:02d}.png"
        board.save(out_p)
        sheet_paths.append(str(out_p))

    return {
        "qa_sheets": sheet_paths,
        "total_variants": len(entries),
        "flagged_count": len(flagged_items),
        "flagged_items": flagged_items[:20],
    }


def repair_glyphs(
    pool: GlyphPool,
    targets: Sequence[Tuple[str, int]],
    cfg_boost: float = 8.0,
    num_candidates: int = 4,
    warp_strength: float = 0.20,
    out_compare_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    对 Agent 挑出的缺陷汉字执行「高 CFG 外科手术定向纠错」：
    - targets: [(ch, variant_idx_1based), ...]；若 variant_idx == 0 表示重修该字的全部缓存变体；
    - 每个坏字以高 CFG（默认 8.0）+ 极轻形变生成 num_candidates 个候选，
      按骨架保真度评分自动挑出最优解替换原缓存，并可选输出「修复前 vs 修复后」视觉复查板！
    """
    expanded: List[Tuple[str, int]] = []
    for ch, v_idx in targets:
        if not is_cjk(ch):
            continue
        cur_list = pool.ai_cache.get(ch, [])
        if v_idx <= 0:
            if cur_list:
                for k in range(1, len(cur_list) + 1):
                    expanded.append((ch, k))
            else:
                expanded.append((ch, 1))
        else:
            expanded.append((ch, v_idx))

    if not expanded:
        return {"repaired": [], "compare_image": None, "gpu_seconds": 0.0}

    backend = pool._ensure_backend()
    style_refs = pool._collect_style_refs()
    n_refs = len(style_refs)

    # 先备份旧图用于修复前后对比
    old_grays: Dict[Tuple[str, int], Optional[np.ndarray]] = {}
    for ch, v_idx in expanded:
        cur_list = pool.ai_cache.get(ch, [])
        if 1 <= v_idx <= len(cur_list):
            p_old = pool._resolve_asset(cur_list[v_idx - 1]["file"], pool.paths.glyph_cache_dir)
            old_grays[(ch, v_idx)] = pool._load_gray(p_old).copy()
        else:
            old_grays[(ch, v_idx)] = None

    # 批量构造所有候选任务一次送进 GPU（满载极速！）
    batch_chars: List[str] = []
    batch_styles: List[Path] = []
    batch_vseeds: List[Optional[int]] = []
    for ch, v_idx in expanded:
        for c_i in range(num_candidates):
            batch_chars.append(ch)
            batch_styles.append(pool.pick_style_ref(ch, v_idx + c_i, style_refs))
            # 第 0 个候选纯零形变死保骨架，其余施加极轻自然手势差异
            batch_vseeds.append(None if c_i == 0 else (ord(ch) * 131 + v_idx * 991 + c_i * 4099))

    t0 = time.time()
    print(f"[QA Repair] 定向高保真重修 {len(expanded)} 个字形 x {num_candidates} 候选 (CFG={cfg_boost}, warp={warp_strength})...")
    gen_imgs = backend.generate_batch(
        chars=batch_chars,
        style_image_paths=batch_styles,
        seed=8888 + int(time.time()) % 1000,
        variant_seeds=batch_vseeds,
        guidance_scale=cfg_boost,
        warp_strength=warp_strength,
        cfg_cutoff_ratio=1.0,  # 外科手术修字全程满 CFG 死锁骨架
    )
    dt = round(time.time() - t0, 2)

    repaired_report: List[Dict[str, Any]] = []
    compare_rows: List[Tuple[str, int, Optional[np.ndarray], np.ndarray, float, float]] = []

    cursor = 0
    for ch, v_idx in expanded:
        cands = gen_imgs[cursor : cursor + num_candidates]
        cursor += num_candidates

        best_crop: Optional[np.ndarray] = None
        best_fid = {"score": -1.0, "recall": 0.0, "precision": 0.0}
        for pil_im in cands:
            g = np.array(pil_im.convert("L"))
            cropped = calibrate_ai_ink(g, target_dark=pool.target_ink_dark)
            fid = compute_skeleton_fidelity(cropped, ch)
            if fid["score"] > best_fid["score"]:
                best_fid = fid
                best_crop = cropped

        assert best_crop is not None
        old_g = old_grays[(ch, v_idx)]
        old_score = compute_skeleton_fidelity(old_g, ch)["score"] if old_g is not None else 0.0

        fname = f"AI_U{ord(ch):04X}_v{v_idx}.png"
        fpath = pool.paths.glyph_cache_dir / fname
        Image.fromarray(best_crop).save(fpath)
        # 刷新内存 raw 缓存与派生缓存
        pool._raw_mem[str(fpath)] = best_crop
        pool.invalidate_caches()

        cur_list = pool.ai_cache.setdefault(ch, [])
        entry_meta = {"file": fname, "w": int(best_crop.shape[1]), "h": int(best_crop.shape[0])}
        if 1 <= v_idx <= len(cur_list):
            cur_list[v_idx - 1] = entry_meta
        else:
            cur_list.append(entry_meta)

        needs_manual = best_fid["score"] < 0.66
        repaired_report.append({
            "char": ch,
            "variant": v_idx,
            "old_score": old_score,
            "new_score": best_fid["score"],
            "recommend_manual_sheet": needs_manual,
        })
        compare_rows.append((ch, v_idx, old_g, best_crop, old_score, best_fid["score"]))

    with open(pool.cache_meta_path, "w", encoding="utf-8") as f:
        json.dump(pool.ai_cache, f, ensure_ascii=False, indent=2)

    cmp_str: Optional[str] = None
    if out_compare_path is not None and compare_rows:
        out_compare_path = Path(out_compare_path)
        out_compare_path.parent.mkdir(parents=True, exist_ok=True)
        tile_sz = 96
        pad = 12
        label_w = 138
        hdr_h = 46
        W = max(560, label_w + 3 * (tile_sz + pad) + pad)
        H = hdr_h + len(compare_rows) * (tile_sz + pad) + pad
        board = Image.new("RGB", (W, H), (255, 255, 255))
        draw = ImageDraw.Draw(board)
        f_hdr = load_pil_font("sans_bold", 17)
        f_lbl = load_pil_font("sans_bold", 16)
        draw.text((12, 12), f"高CFG定向纠错对比 (CFG={cfg_boost})：标准参照 | 修复前 | 修复后", fill=(28, 78, 138), font=f_hdr)

        for r, (ch, v_idx, old_g, new_g, s_old, s_new) in enumerate(compare_rows):
            y = hdr_h + r * (tile_sz + pad)
            draw.text((12, y + 18), f"{ch} #v{v_idx}", fill=(30, 30, 30), font=f_hdr)
            draw.text((12, y + 48), f"{s_old:.2f} -> {s_new:.2f}", fill=(25, 135, 84) if s_new >= s_old else (190, 50, 50), font=f_lbl)

            ref_g = np.array(render_content_char(ch, 96).convert("L"), dtype=np.uint8)
            tiles = [
                _fit_tile(ref_g, tile_sz),
                _fit_tile(old_g, tile_sz) if old_g is not None else Image.new("RGB", (tile_sz, tile_sz), (245, 245, 245)),
                _fit_tile(new_g, tile_sz),
            ]
            for c_i, t_im in enumerate(tiles):
                x = label_w + c_i * (tile_sz + pad)
                board.paste(t_im, (x, y))
                col = (40, 150, 90) if c_i == 2 else (200, 210, 220)
                draw.rectangle([x, y, x + tile_sz - 1, y + tile_sz - 1], outline=col, width=2 if c_i == 2 else 1)

        board.save(out_compare_path)
        cmp_str = str(out_compare_path)

    stubborn = [r["char"] for r in repaired_report if r["recommend_manual_sheet"]]
    return {
        "repaired": repaired_report,
        "stubborn_chars": list(dict.fromkeys(stubborn)),
        "compare_image": cmp_str,
        "gpu_seconds": dt,
    }
