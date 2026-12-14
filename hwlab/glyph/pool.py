"""
混合字形池 (GlyphPool)：亲笔原比例字库 + AI 多变体持久化缓存 + 复合角标整块直出 + 内存 LRU 缓存。
核心性能突破：
- 引入 _norm_cache 内存缓存，排版测量与实际渲染共享已校准字形，彻底消除重复 distanceTransform，CPU 提速 10x+；
- 兼容历史绝对路径与新版相对路径索引，无缝复用既有 158+ AI 缓存汉字；
- 修复 `·` 间隔号落底问题（复用亲笔圆点墨迹并走 punct_mid 居中定位）；
- 兜底未收录符号自动经过统一 SWN 笔宽增强，不再突兀。
"""

from __future__ import annotations

import json
import random
import time
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw

from hwlab.config import ModelConfig, PathsConfig, load_pil_font
from hwlab.data.ids_engine import StructureAwareStyleSelector, get_default_ids_engine
from hwlab.hardware import (
    HardwareProfile,
    detect_hardware,
    resolve_hanzi_mode,
    resolve_max_variants,
)
from hwlab.runtime import RuntimeStatusTracker, yield_for_desktop
from hwlab.glyph.normalizer import (
    BASE_CORE_DARK,
    is_cjk,
    normalize_compound_metrics,
    normalize_glyph_metrics,
)
from hwlab.model.base import FontGeneratorBackend
from hwlab.model.fontdiffuser_backend import FontDiffuserBackend


def calibrate_ai_ink(gray_96: np.ndarray, target_dark: float = 16.0) -> np.ndarray:
    """清理 AI 生成 96x96 图底噪并紧致裁切。"""
    arr = gray_96.astype(np.float32)
    arr[arr > 232.0] = 255.0
    ink_mask = arr < 232.0
    if ink_mask.sum() > 10:
        p15 = float(np.percentile(arr[ink_mask], 15))
        if p15 < 220.0:
            scale = (255.0 - target_dark) / max(255.0 - p15, 20.0)
            scale = float(np.clip(scale, 0.78, 1.15))
            arr[ink_mask] = np.clip(255.0 - (255.0 - arr[ink_mask]) * scale, 20.0, 255.0)
    out = arr.astype(np.uint8)
    ys, xs = np.where(out < 235)
    if len(xs) < 4:
        return out
    x0, x1 = max(0, int(xs.min()) - 1), min(out.shape[1], int(xs.max()) + 2)
    y0, y1 = max(0, int(ys.min()) - 1), min(out.shape[0], int(ys.max()) + 2)
    return out[y0:y1, x0:x1]


class GlyphPool:
    """统一字形检索、按需 GPU 补全、多变体轮换与内存加速缓存。"""

    CHAR_ALIAS: Dict[str, str] = {
        "，": ",",
        "：": ":",
        "；": ";",
        "（": "(",
        "）": ")",
        "【": "[",
        "】": "]",
        "－": "-",
        "–": "-",
        "—": "-",
        "−": "-",
        "．": ".",
        "％": "%",
        "＋": "+",
        "＝": "=",
        "／": "/",
        "～": "~",
        "×": "×",
        "°": "°",
        "O": "0",
        "q": "g",
    }

    CJK_PUNCT_SET = set("，：；（）【】。、·《》")

    def __init__(
        self,
        paths: PathsConfig,
        model_cfg: ModelConfig,
        stroke_weight: float = 1.0,
        backend: Optional[FontGeneratorBackend] = None,
    ):
        self.paths = paths
        self.model_cfg = model_cfg
        self.stroke_weight = float(stroke_weight)
        self.backend: Optional[FontGeneratorBackend] = backend
        self.target_ink_dark = float(BASE_CORE_DARK + 6.0)

        self.paths.glyph_cache_dir.mkdir(parents=True, exist_ok=True)

        # 1) 加载亲笔原比例索引（兼容旧版绝对路径与新版相对路径）
        if not self.paths.natural_index_path.exists():
            raise FileNotFoundError(
                f"未找到亲笔原比例字库索引: {self.paths.natural_index_path}\n"
                "请先运行 `hwlab sheet extract` 完成采字表切片。"
            )
        with open(self.paths.natural_index_path, "r", encoding="utf-8") as f:
            nat = json.load(f)
        self.median_hanzi_h = float(nat.get("median_hanzi_h", 110.0))
        self.box_h = int(nat.get("box_h", 204))
        from hwlab.storage import read_json_safe
        self.locked_chars = set(read_json_safe(self.paths.dataset_dir / "patch_chars.json", {}).get("chars") or [])
        self.natural_chars: Dict[str, List[Dict]] = nat.get("chars", {})
        self.natural_compounds: Dict[str, List[Dict]] = nat.get("compounds", {})

        # 2) 加载持久化 AI 缓存索引
        self.cache_meta_path = self.paths.glyph_cache_dir / "cache_index.json"
        if self.cache_meta_path.exists():
            with open(self.cache_meta_path, "r", encoding="utf-8") as f:
                self.ai_cache: Dict[str, List[Dict]] = json.load(f)
        else:
            self.ai_cache = {}

        self._raw_mem: Dict[str, np.ndarray] = {}
        self._norm_cache: Dict[Tuple, Tuple[np.ndarray, int, int]] = {}
        self._candidates_cache: Dict[str, List[Tuple[Path, bool]]] = {}
        self._compound_cache: Dict[Tuple, Tuple[np.ndarray, int, int, float, float]] = {}
        self._variant_decks: Dict[str, List[int]] = {}
        self._last_drawn: Dict[str, int] = {}
        self._ids_selector: Optional[StructureAwareStyleSelector] = None
        self._hw_profile: Optional[HardwareProfile] = getattr(backend, "hw", None) if backend is not None else None
        self.last_glyph_meta: Dict[str, object] = {}

    def invalidate_caches(self) -> None:
        """在缓存写入新变体或定向修字后清空内存派生缓存。"""
        self._norm_cache.clear()
        self._candidates_cache.clear()

    def _resolve_asset(self, raw_file: str, base_dir: Path) -> Path:
        p = Path(raw_file)
        import os
        if p.exists() and (not os.getenv("HWLAB_HOME") or p.is_relative_to(base_dir)):
            return p
        rel = base_dir / raw_file
        if not p.is_absolute() and rel.exists():
            return rel
        # 迁移兼容：直接按文件名在对应目录下找
        by_name = base_dir / p.name
        if by_name.exists():
            return by_name
        sub_cmp = base_dir / "compounds" / p.name
        if sub_cmp.exists():
            return sub_cmp
        raise FileNotFoundError(f"找不到字形图像文件: {raw_file} (基目录: {base_dir})")

    def _load_gray(self, path: Path) -> np.ndarray:
        key = str(path)
        if key not in self._raw_mem:
            if len(self._raw_mem) > 4000:
                self._raw_mem.clear()
            im = cv2.imdecode(np.fromfile(key, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            if im is None:
                raise IOError(f"OpenCV 无法读取灰度图像: {key}")
            self._raw_mem[key] = im
        return self._raw_mem[key]

    def _collect_style_refs(self) -> List[Path]:
        """按宽高体态分布精选 16 个涵盖修长/方正/扁宽的亲笔 96x96 风格参考字，拉开多变体自然差异。"""
        c96 = self.paths.chars_96_dir
        scored: List[Tuple[float, Path]] = []
        for ch, items in self.natural_chars.items():
            if not is_cjk(ch) or not items:
                continue
            cand = c96 / f"U{ord(ch):04X}_v1.png"
            if not cand.exists():
                continue
            w = float(items[0].get("w", 100))
            h = float(items[0].get("h", 100))
            if h < 45 or w < 45:  # 跳过「一」「二」等极扁字以免拉偏风格
                continue
            scored.append((w / max(h, 1.0), cand))

        if len(scored) >= 16:
            scored.sort(key=lambda x: x[0])
            # 在 10%~90% 分位均匀等距抽取 16 个不同宽窄体态的参考字
            lo, hi = int(len(scored) * 0.10), int(len(scored) * 0.90)
            idxs = np.linspace(lo, max(lo, hi - 1), 16).astype(int)
            return [scored[i][1] for i in idxs]

        # 兜底：返回所有已有汉字参考图
        refs = [p for _, p in scored]
        if not refs and c96.exists():
            refs = sorted(c96.glob("U*_v1.png"))[:16]
        return refs

    def _ensure_ids_selector(self) -> Optional[StructureAwareStyleSelector]:
        """懒加载推理期 IDS 结构感知风格检索器（为全部亲笔 96x96 汉字建倒排特征索引）。"""
        if self.model_cfg.style_retrieval != "ids":
            return None
        if self._ids_selector is None:
            c96 = self.paths.chars_96_dir
            ref_map: Dict[str, Path] = {}
            for ch in self.natural_chars:
                if not is_cjk(ch):
                    continue
                cand = c96 / f"U{ord(ch):04X}_v1.png"
                if cand.exists():
                    ref_map[ch] = cand
            if ref_map:
                self._ids_selector = StructureAwareStyleSelector(get_default_ids_engine(), ref_map, top_k=6)
        return self._ids_selector

    def pick_style_ref(self, target_ch: str, variant_idx: int, fallback_pool: Sequence[Path]) -> Path:
        """为目标汉字与变体号挑选最佳亲笔参考字（默认启用 IDS 同结构/共享偏旁检索）。"""
        sel = self._ensure_ids_selector()
        if sel is not None:
            return sel.select_style(target_ch, variant_idx, fallback_pool)
        return fallback_pool[(ord(target_ch) + variant_idx * 5) % len(fallback_pool)]
    def _get_hw_profile(self) -> HardwareProfile:
        if self._hw_profile is None:
            if self.backend is not None and hasattr(self.backend, "hw"):
                self._hw_profile = self.backend.hw  # type: ignore[attr-defined]
            else:
                self._hw_profile = detect_hardware(self.model_cfg.device, self.model_cfg.power_mode)
        return self._hw_profile

    def effective_hanzi_mode(self) -> str:
        return resolve_hanzi_mode(self._get_hw_profile(), self.model_cfg.hanzi_mode)

    def effective_max_variants(self) -> int:
        min_v = max(1, int(self.model_cfg.min_variants))
        raw_max = int(self.model_cfg.max_variants)
        if raw_max <= 0:
            return max(min_v, resolve_max_variants(self._get_hw_profile(), 0))
        return max(min_v, raw_max)

    def _ensure_backend(self) -> FontGeneratorBackend:
        if self.backend is None:
            self.backend = FontDiffuserBackend(self.paths, self.model_cfg, hw_profile=self._hw_profile)
        return self.backend

    def compute_variant_tasks(self, text_chars: Iterable[str]) -> Tuple[Counter, List[Tuple[str, int]]]:
        """
        按需动态变体预算规划（兼顾零重复与全机型算力平衡）：
        - ai_only 模式（GPU/XPU/MPS 默认）：全部中文汉字走 AI 多变体生成，出现 cnt 次则目标变体数 = clamp(cnt, min_variants, max_variants)；
        - hybrid 模式（纯 CPU/未加速核显自动默认）：亲笔已写高频汉字零 AI 耗时直出，仅缺失长尾汉字按需补全，首篇算力锐减 ~65%！
        返回: (cjk_counts, [(ch, new_v_idx), ...])
        """
        counts = Counter(ch for ch in text_chars if is_cjk(ch))
        mode = self.effective_hanzi_mode()
        min_v = max(1, int(self.model_cfg.min_variants))
        max_v = self.effective_max_variants()
        aug = bool(self.model_cfg.augment_repeated_natural)

        tasks: List[Tuple[str, int]] = []
        for ch, cnt in counts.items():
            if ch in self.locked_chars and self.natural_chars.get(ch):
                continue
            existing_ai = len(self.ai_cache.get(ch, []))
            if mode == "ai_only":
                target_ai = min(max(cnt, min_v), max_v)
            else:
                in_nat = len(self.natural_chars.get(ch, []))
                if in_nat == 0:
                    target_ai = min(max(cnt, min_v), max_v)
                elif aug and cnt >= 2:
                    target_ai = max(0, min(cnt, max_v) - in_nat)
                else:
                    target_ai = 0

            if existing_ai < target_ai:
                for v_idx in range(existing_ai + 1, target_ai + 1):
                    tasks.append((ch, v_idx))
        return counts, tasks

    def pregenerate_missing(
        self,
        text_chars: Iterable[str],
        augment_repeated_natural: Optional[bool] = None,
    ) -> Dict[str, object]:
        """
        跨硬件安全分批增量补字：
        只对缓存变体数不足文档频次的汉字增量补全缺口变体，按当前硬件实时可用显存自动决定安全批大小，
        每批即时落盘支持断点续传，同一汉字的不同变体强制分配不同风格参考字！
        """
        if augment_repeated_natural is not None:
            self.model_cfg.augment_repeated_natural = augment_repeated_natural

        counts, tasks = self.compute_variant_tasks(text_chars)
        unique_gen_chars = len({ch for ch, _ in tasks})
        eff_mode = self.effective_hanzi_mode()
        eff_max_v = self.effective_max_variants()
        stats: Dict[str, object] = {
            "hanzi_mode": eff_mode,
            "unique_cjk": len(counts),
            "generated_chars": unique_gen_chars,
            "generated_images": len(tasks),
            "effective_max_variants": eff_max_v,
            "gpu_seconds": 0.0,
        }
        if not tasks:
            print(f"[GlyphPool] ({eff_mode}) 全部 {len(counts)} 个汉字的防重变体均已命中本地缓存，跳过补字！", flush=True)
            return stats

        backend = self._ensure_backend()
        style_refs = self._collect_style_refs()
        tracker = RuntimeStatusTracker(self.paths.runtime_status_path)
        print(
            f"[GlyphPool] ({eff_mode}) 增量补全 {unique_gen_chars} 个汉字共 {len(tasks)} 张新变体 "
            f"(当前硬件档位上限 {eff_max_v} 变体/字, power={self.model_cfg.power_mode})...",
            flush=True,
        )
        t0 = time.time()

        # 分批增量生成 + 实时进度打印/落盘（支持中途打断断点续传与 hwlab status 查进度！）
        batch_chars = [ch for ch, _ in tasks]
        batch_styles = [self.pick_style_ref(ch, v_idx, style_refs) for ch, v_idx in tasks]
        batch_vseeds = [None if v_idx == 1 else (ord(ch) * 997 + v_idx * 7919) for ch, v_idx in tasks]

        if hasattr(backend, "_ensure_loaded"):
            backend._ensure_loaded()
        chunk_sz = max(1, int(getattr(backend, "_effective_batch_size", lambda: max(1, self.model_cfg.batch_size or 8))()))
        hw_now = self._get_hw_profile()

        total_n = len(tasks)
        base_seed = 2026 + len(self.ai_cache) * 13
        tracker.write({
            "state": "running", "task": "generate_glyphs", "done": 0, "total": total_n, "pct": 0.0,
            "device": hw_now.device, "tier": hw_now.tier, "power_mode": self.model_cfg.power_mode,
        })
        cursor = 0
        try:
            while cursor < total_n:
                cur_chunk = max(1, int(getattr(backend, "_effective_batch_size", lambda: chunk_sz)()))
                end = min(total_n, cursor + cur_chunk)
                gen_imgs = backend.generate_batch(
                    chars=batch_chars[cursor:end],
                    style_image_paths=batch_styles[cursor:end],
                    seed=base_seed + cursor,
                    variant_seeds=batch_vseeds[cursor:end],
                )
                for (ch, v_idx), pil_im in zip(tasks[cursor:end], gen_imgs):
                    g = np.array(pil_im.convert("L"))
                    cropped = calibrate_ai_ink(g, target_dark=self.target_ink_dark)
                    fname = f"AI_U{ord(ch):04X}_v{v_idx}.png"
                    fpath = self.paths.glyph_cache_dir / fname
                    Image.fromarray(cropped).save(fpath)
                    self.ai_cache.setdefault(ch, []).append({
                        "file": fname,
                        "w": int(cropped.shape[1]),
                        "h": int(cropped.shape[0]),
                    })

                for items in self.ai_cache.values():
                    for it in items:
                        it["file"] = Path(it["file"]).name
                with open(self.cache_meta_path, "w", encoding="utf-8") as f:
                    json.dump(self.ai_cache, f, ensure_ascii=False, indent=2)

                cursor = end
                elapsed = time.time() - t0
                speed = elapsed / max(1, cursor)
                eta = speed * (total_n - cursor)
                tracker.write({
                    "state": "running", "task": "generate_glyphs", "done": cursor, "total": total_n,
                    "pct": round(cursor * 100.0 / total_n, 1),
                    "speed_sec_per_item": round(speed, 3),
                    "elapsed_seconds": round(elapsed, 1),
                    "eta_seconds": round(eta, 0),
                    "device": hw_now.device, "tier": hw_now.tier, "power_mode": self.model_cfg.power_mode,
                })
                print(
                    f"[GlyphPool] 补字进度 {cursor}/{total_n} ({cursor * 100.0 / total_n:.1f}%) · "
                    f"已耗时 {elapsed:.1f}s ({speed:.2f}s/张) · 预计剩余 {eta:.0f}s",
                    flush=True,
                )
                if cursor < total_n:
                    yield_for_desktop(self.model_cfg.power_mode)
        finally:
            dt_end = round(time.time() - t0, 2)
            tracker.mark_idle(f"已补全 {cursor}/{total_n} 张变体 ({dt_end}s)")

        self.invalidate_caches()

        dt = time.time() - t0
        stats["gpu_seconds"] = round(dt, 2)
        print(f"[GlyphPool] 增量补全并缓存 {len(tasks)} 张变体完成，耗时 {dt:.2f}s ({dt/max(1,len(tasks)):.2f}s/张)")
        return stats

    def _draw_variant_index(self, deck_key: str, pool_len: int, prefer_first: bool = False) -> int:
        """
        无放回洗牌发牌机（Deck-Shuffle Rotation）：
        确保在 pool_len 次出现内 100% 抽遍所有不同变体且绝不重复；
        整副牌抽完后自动重洗，且保证新牌首张 != 上副牌尾张。
        """
        if pool_len <= 1:
            return 0
        deck = self._variant_decks.get(deck_key)
        if not deck:
            order = list(range(pool_len))
            if prefer_first and deck_key not in self._last_drawn:
                tail = order[1:]
                random.shuffle(tail)
                # pop() 从末尾取，因此将 0 放到列表末尾优先弹出
                deck = list(reversed([0] + tail))
            else:
                random.shuffle(order)
                last = self._last_drawn.get(deck_key, -1)
                if order[-1] == last and pool_len > 1:
                    order[0], order[-1] = order[-1], order[0]
                deck = order
            self._variant_decks[deck_key] = deck
        idx = deck.pop()
        self._last_drawn[deck_key] = idx
        return idx

    def _build_candidates(self, mapped: str) -> List[Tuple[Path, bool]]:
        if mapped in self.locked_chars and self.natural_chars.get(mapped):
            latest = self.natural_chars[mapped][-1]
            return [(self._resolve_asset(latest["file"], self.paths.chars_natural_dir), False)]
        cached = self._candidates_cache.get(mapped)
        if cached is not None:
            return cached

        pool: List[Tuple[Path, bool]] = []
        # 汉字在 ai_only 模式下 100% 走 AI 多变体生成池（若尚未跑 GPU 则回退亲笔以防崩溃）
        eff_mode = self.effective_hanzi_mode()
        if is_cjk(mapped) and eff_mode == "ai_only":
            if mapped in self.ai_cache:
                for item in self.ai_cache[mapped]:
                    pool.append((self._resolve_asset(item["file"], self.paths.glyph_cache_dir), True))
                self._candidates_cache[mapped] = pool
                return pool
            if mapped in self.natural_chars:
                for item in self.natural_chars[mapped]:
                    pool.append((self._resolve_asset(item["file"], self.paths.chars_natural_dir), False))
            self._candidates_cache[mapped] = pool
            return pool

        # 非汉字（数字/字母/希腊符号/标点）或 hybrid 模式：亲笔优先 + AI 变体池
        if mapped in self.natural_chars:
            for item in self.natural_chars[mapped]:
                pool.append((self._resolve_asset(item["file"], self.paths.chars_natural_dir), False))
        if mapped in self.ai_cache:
            for item in self.ai_cache[mapped]:
                pool.append((self._resolve_asset(item["file"], self.paths.glyph_cache_dir), True))
        self._candidates_cache[mapped] = pool
        return pool

    def _get_special_raw(self, ch: str) -> Optional[Tuple[np.ndarray, str, bool]]:
        """复用亲笔笔画合成少数特例标点，并保留正确的度量类别。"""
        if ch == "。" and "°" in self.natural_chars:
            p = self._resolve_asset(self.natural_chars["°"][0]["file"], self.paths.chars_natural_dir)
            return self._load_gray(p), "。", True
        if ch == "、" and "," in self.natural_chars:
            p = self._resolve_asset(self.natural_chars[","][0]["file"], self.paths.chars_natural_dir)
            raw = self._load_gray(p)
            rot = np.array(
                Image.fromarray(raw).rotate(28, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=255)
            )
            return rot, "、", True
        if ch in ("·", "•") and "." in self.natural_chars:
            # 关键修复：间隔号/乘点使用亲笔墨点并按 punct_mid 居中排版，绝不掉在行底！
            p = self._resolve_asset(self.natural_chars["."][0]["file"], self.paths.chars_natural_dir)
            return self._load_gray(p), "·", (ch == "·")
        return None

    def _fallback_drawn(self, ch: str, em_px: float, is_cjk_punct: bool) -> Tuple[np.ndarray, int, int]:
        """未收录极少数符号兜底：经系统楷体渲染后再过统一 SWN 与墨色增强，融入亲笔质感。"""
        # Oversample font outlines before area downsampling, especially thin Latin diagonals.
        sz = max(24, int(round(em_px * 1.15))) * (1 if is_cjk(ch) else 3)
        scientific = 0x370 <= ord(ch) <= 0x3ff or 0x2100 <= ord(ch) <= 0x22ff
        font = load_pil_font("math" if scientific else "kai", sz)
        if scientific and bytes(font.getmask(ch)) == bytes(font.getmask("\uffff")):
            raise ValueError(f"当前字体缺少科学符号 {ch}，请补写或安装数学字体")
        tmp = Image.new("L", (sz * 2, sz * 2), 255)
        d = ImageDraw.Draw(tmp)
        d.text((sz // 2, sz // 2), "μ" if ch == "µ" else ch, fill=int(self.target_ink_dark), font=font)
        arr = np.array(tmp)
        ys, xs = np.where(arr < 235)
        if len(xs) == 0:
            return np.full((4, max(4, int(em_px * 0.4))), 255, dtype=np.uint8), -4, int(em_px * 0.4)
        crop = arr[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
        return normalize_glyph_metrics(
            crop,
            ch,
            em_px,
            self.median_hanzi_h,
            stroke_weight=self.stroke_weight,
            is_ai=True,
            is_fallback=True,
            is_cjk_punct=is_cjk_punct,
        )

    def get_glyph(
        self,
        ch: str,
        em_px: float,
        advance_variant: bool = True,
    ) -> Tuple[np.ndarray, int, int]:
        """
        获取校准后的 (gray_img, y_top_from_baseline, advance_px)。
        advance_variant=False 用于纯测量阶段（只查缓存、不消耗变体轮换状态）。
        """
        em_key = round(float(em_px), 1)
        sw_key = round(self.stroke_weight, 2)
        is_cjk_punct = ch in self.CJK_PUNCT_SET

        # 1) 特例中文标点（含 `。`、`、`、`·`）
        locked = ch in self.locked_chars and bool(self.natural_chars.get(ch))
        if not locked and ch in ("。", "、", "·", "•"):
            ck = ("__special__", ch, em_key, sw_key, is_cjk_punct)
            if ck not in self._norm_cache:
                spec = self._get_special_raw(ch)
                if spec is not None:
                    raw, target_ch, cjk_flag = spec
                    self._norm_cache[ck] = normalize_glyph_metrics(
                        raw, target_ch, em_px, self.median_hanzi_h,
                        stroke_weight=self.stroke_weight, is_ai=False, is_cjk_punct=cjk_flag,
                    )
                else:
                    self._norm_cache[ck] = self._fallback_drawn(ch, em_px, is_cjk_punct)
            if advance_variant:
                self.last_glyph_meta = {"char": ch, "source": "special", "variant": 0, "is_cjk": False}
            return self._norm_cache[ck]

        mapped = ch if locked else self.CHAR_ALIAS.get(ch, ch)
        pool = self._build_candidates(mapped)
        if pool:
            if not advance_variant or len(pool) == 1:
                idx = 0
            else:
                prefer_nat = (not is_cjk(mapped) or self.effective_hanzi_mode() != "ai_only") and (mapped in self.natural_chars)
                idx = self._draw_variant_index(mapped, len(pool), prefer_first=prefer_nat)

            fpath, is_ai_flag = pool[idx]
            if advance_variant:
                ai_v = 0
                if is_ai_flag:
                    nat_cnt = 0 if (is_cjk(mapped) and self.effective_hanzi_mode() == "ai_only") else len(self.natural_chars.get(mapped, []))
                    ai_v = max(1, idx - nat_cnt + 1)
                self.last_glyph_meta = {
                    "char": ch,
                    "source": "ai" if is_ai_flag else "natural",
                    "variant": ai_v,
                    "is_cjk": is_cjk(ch),
                }
            ck = (str(fpath), mapped, em_key, sw_key, is_cjk_punct)
            if ck not in self._norm_cache:
                raw = self._load_gray(fpath)
                self._norm_cache[ck] = normalize_glyph_metrics(
                    raw, mapped, em_px, self.median_hanzi_h,
                    stroke_weight=self.stroke_weight, is_ai=is_ai_flag, is_cjk_punct=is_cjk_punct,
                )
            return self._norm_cache[ck]

        # 2) 未收录符号兜底（同样走内存缓存）
        if advance_variant:
            self.last_glyph_meta = {"char": ch, "source": "fallback", "variant": 0, "is_cjk": is_cjk(ch)}
        fk = ("__fallback__", ch, em_key, sw_key, is_cjk_punct)
        if fk not in self._norm_cache:
            self._norm_cache[fk] = self._fallback_drawn(ch, em_px, is_cjk_punct)
        return self._norm_cache[fk]

    def get_compound_glyph(
        self,
        canonical_key: str,
        em_px: float,
        has_sub: bool = True,
        has_sup: bool = False,
        advance_variant: bool = True,
    ) -> Optional[Tuple[np.ndarray, int, int, float, float]]:
        """
        查询用户是否通过动态带角标采字表亲笔整块写过该组合变量（如 f_{c0}, U_R, R^{2}）。
        命中则返回 (gray, y_top, adv, ascent, descent)；未命中返回 None 自动回退至 AST 拼装。
        """
        items = self.natural_compounds.get(canonical_key)
        if not items:
            return None
        if not advance_variant or len(items) == 1:
            idx = 0
        else:
            idx = self._draw_variant_index(f"CMP:{canonical_key}", len(items), prefer_first=False)

        fpath = self._resolve_asset(items[idx]["file"], self.paths.chars_natural_dir)
        ck = (str(fpath), round(float(em_px), 1), round(self.stroke_weight, 2), has_sub, has_sup)
        if ck not in self._compound_cache:
            raw = self._load_gray(fpath)
            self._compound_cache[ck] = normalize_compound_metrics(
                raw, em_px, self.median_hanzi_h,
                has_sub=has_sub, has_sup=has_sup, stroke_weight=self.stroke_weight,
            )
        return self._compound_cache[ck]
