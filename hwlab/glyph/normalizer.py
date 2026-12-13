"""
核心字形度量初始化与忠实原笔触校准模块 (Glyph Metric Initialization & Ink Calibration)
优化要点：
1. 彻底收敛为单一「忠实原笔触 natural」基线 + 连续笔重微调因子 stroke_weight (默认 1.0)；
   严禁对正常笔画执行形态学削细（杜绝旧版 stylus 发虚问题）。
2. 采用 256 项 uint8 LUT 查表替代逐像素浮点幂运算，大幅加速 CPU 渲染热路径。
3. 修复间隔号/乘点 `·` 归类至 `punct_mid` 居中排版，补齐 `~`、`∈`、`≠`、`∠`、`《》` 等符号分类。
4. 新增 `normalize_compound_metrics`，支持亲笔整块手写带角标变量（如 f_{c0}, U_R, R^2）直接校准直出。
"""

from __future__ import annotations

from functools import lru_cache
from typing import Tuple

import cv2
import numpy as np

from hwlab.config import is_cjk

# ===================== 字符 6 分类定义 =====================
FLAT_HANZI = set("一二三工土干王上下")
UPPER_AND_DIGITS = set("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZΔΘΩΛΠΣΦΨ")
LOWER_XHEIGHT = set("acemnorsuvwxzαμτπω")
LOWER_ASCENDER = set("bdhkltβθλ")
LOWER_DESCENDER = set("gpqyfφγρ")
MATH_OPS = set("=+-±×÷≈→≤≥<>~∈≠∠")
BRACKETS = set("()[]{}/|《》")
PUNCT_BOTTOM = set(".,、。；;")
PUNCT_TOP = set("°'\"`")
PUNCT_MID = set(":·•")

BASE_BG_CUT = 228.0
BASE_CORE_DARK = 10.0
BASE_GAMMA = 1.88
BASE_TARGET_SW_AT_68 = 3.75


def classify_char(ch: str) -> str:
    if ch in FLAT_HANZI:
        return "flat_hanzi"
    if is_cjk(ch):
        return "hanzi"
    if ch in UPPER_AND_DIGITS:
        return "upper_digit"
    if ch in LOWER_XHEIGHT:
        return "lower_x"
    if ch in LOWER_ASCENDER:
        return "lower_asc"
    if ch in LOWER_DESCENDER:
        return "lower_desc"
    if ch in MATH_OPS:
        return "math_op"
    if ch in BRACKETS:
        return "bracket"
    if ch in PUNCT_BOTTOM:
        return "punct_bot"
    if ch in PUNCT_TOP:
        return "punct_top"
    if ch in PUNCT_MID:
        return "punct_mid"
    return "other"


@lru_cache(maxsize=512)
def _build_ink_lut(bg_cut_int: int, p12_int: int, gamma_q: int, core_dark_int: int) -> np.ndarray:
    """256 项 uint8 LUT 查表（替代逐像素 np.power 浮点幂运算）。"""
    xs = np.arange(256, dtype=np.float32)
    bg = float(bg_cut_int)
    denom = max(bg - float(p12_int), 26.0)
    gamma = gamma_q / 100.0
    core = float(core_dark_int)
    t = np.clip((bg - xs) / denom, 0.0, 1.0)
    t_enh = 1.0 - np.power(1.0 - t, gamma)
    lut = np.clip(255.0 - t_enh * (255.0 - core), core, 255.0).astype(np.uint8)
    lut[xs >= bg] = 255
    return lut


# 二次轻压黑静态查找表（常量，零运行期开销）
_SECOND_PASS_LUT = _build_ink_lut(235, int(BASE_CORE_DARK), 118, int(BASE_CORE_DARK))
_MORPH_K3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


def tighten_bbox(gray_img: np.ndarray, pad: int = 1) -> np.ndarray:
    """紧致裁切白边，保留 pad 像素抗锯齿安全缘。"""
    ys, xs = np.where(gray_img < 240)
    if len(xs) < 2:
        return gray_img
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(gray_img.shape[0], int(ys.max()) + pad + 1)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(gray_img.shape[1], int(xs.max()) + pad + 1)
    return gray_img[y0:y1, x0:x1]


def measure_stroke_width(gray_img: np.ndarray) -> float:
    """基于欧氏距离变换 (Distance Transform) 估算字形平均物理笔宽 (px)。"""
    padded = cv2.copyMakeBorder(gray_img, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=255)
    bin_ink = (padded < 180).astype(np.uint8)
    if bin_ink.sum() < 4:
        return 1.5
    dist = cv2.distanceTransform(bin_ink, cv2.DIST_L2, 5)
    vals = dist[bin_ink > 0]
    if len(vals) == 0:
        return 1.5
    radius = float(np.percentile(vals, 85))
    return max(1.0, 2.0 * radius)


def normalize_stroke_width(gray_img: np.ndarray, target_sw: float) -> np.ndarray:
    """
    连续亚像素级统一物理笔宽初始化 (SWN)：
    - 对过细笔画（如被缩小的「1」或页眉小字）做安全软加粗；
    - 严格保护正常笔画：仅极端过粗 (>1.35x 目标) 才极轻收细，杜绝削细发虚。
    """
    cur_sw = measure_stroke_width(gray_img)
    diff = target_sw - cur_sw
    if abs(diff) < 0.22:
        return gray_img

    pad = 6
    padded = cv2.copyMakeBorder(gray_img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)

    if diff > 0:
        steps_float = min(diff / 1.5, 2.2)
        n_full = int(steps_float)
        frac = steps_float - n_full
        cur = padded
        for _ in range(n_full):
            cur = cv2.erode(cur, _MORPH_K3, iterations=1)
        if frac > 0.05:
            nxt = cv2.erode(cur, _MORPH_K3, iterations=1)
            cur = np.clip(
                cur.astype(np.float32) * (1.0 - frac) + nxt.astype(np.float32) * frac, 0, 255
            ).astype(np.uint8)
    else:
        if cur_sw <= target_sw * 1.35:
            return gray_img
        excess = cur_sw - target_sw * 1.15
        steps_float = min(excess / 1.6, 0.35)
        nxt = cv2.dilate(padded, _MORPH_K3, iterations=1)
        cur = np.clip(
            padded.astype(np.float32) * (1.0 - steps_float) + nxt.astype(np.float32) * steps_float, 0, 255
        ).astype(np.uint8)

    return tighten_bbox(cur, pad=1)


def enhance_ink(
    gray_img: np.ndarray,
    stroke_weight: float = 1.0,
    is_ai: bool = False,
    em_px: float = 68.0,
    ch: str = "",
    sample_scale: int = 1,
) -> np.ndarray:
    """
    统一忠实原笔触墨水增强与物理笔宽校准管线（LUT 加速版）。
    stroke_weight: 连续笔重因子，默认 1.0，合理微调范围 [0.88, 1.18]。
    """
    sw_factor = float(np.clip(stroke_weight, 0.85, 1.25))
    bg_cut_int = 222 if is_ai else int(BASE_BG_CUT)
    ink_mask = gray_img < bg_cut_int
    if ink_mask.sum() < 2:
        return np.full_like(gray_img, 255)

    p12_int = int(round(float(np.percentile(gray_img[ink_mask], 12))))
    gamma_q = int(round(BASE_GAMMA * (1.04 if is_ai else 1.0) * 100))
    lut = _build_ink_lut(bg_cut_int, p12_int, gamma_q, int(BASE_CORE_DARK))
    out = lut[gray_img]

    # 极小实心点号不强行拉宽，避免吹成大黑块
    if ch in (".", "·", "•"):
        return out

    base_sw = BASE_TARGET_SW_AT_68 * sw_factor
    target_sw = base_sw * ((max(em_px, 24.0) / 68.0) ** 0.35)
    if ch in ("°", "。"):
        target_sw = min(target_sw, 2.85 * sw_factor)

    if sample_scale > 1:
        # Calibrate font outlines before downsampling. Preserve delicate joins
        # by limiting the inset to a quarter of the measured stem width.
        width = measure_stroke_width(out)
        radius = min(width / 4, (width - target_sw * sample_scale) / 2)
        if radius > 0:
            steps = int(radius)
            fraction = radius - steps
            inner = cv2.dilate(out, _MORPH_K3, iterations=steps, borderType=cv2.BORDER_CONSTANT, borderValue=255)
            inset = cv2.dilate(inner, _MORPH_K3, borderType=cv2.BORDER_CONSTANT, borderValue=255)
            return cv2.addWeighted(inner, 1 - fraction, inset, fraction, 0)
        target_sw *= sample_scale
    out = normalize_stroke_width(out, target_sw=target_sw)
    return _SECOND_PASS_LUT[out]


def compute_optical_center_y(gray_img: np.ndarray) -> float:
    """65% 几何外接框中心 + 35% 墨迹质量重心。"""
    h = max(gray_img.shape[0], 1)
    weights = np.clip(255.0 - gray_img.astype(np.float32), 0.0, 255.0)
    total_w = float(weights.sum())
    if total_w < 1.0:
        return 0.5
    ys = np.arange(h, dtype=np.float32)[:, None]
    com_y = float((weights * ys).sum() / total_w) / h
    return 0.65 * 0.5 + 0.35 * com_y


def normalize_glyph_metrics(
    raw_gray: np.ndarray,
    ch: str,
    em_px: float,
    median_hanzi_h: float,
    stroke_weight: float = 1.0,
    is_ai: bool = False,
    is_cjk_punct: bool = False,
    is_fallback: bool = False,
) -> Tuple[np.ndarray, int, int]:
    """
    6 分类大小初始化 + 视觉重心/基线对齐 + 忠实原笔触增强。
    返回: (enhanced_gray, y_top_from_baseline_px, advance_px)
    """
    cropped = tighten_bbox(raw_gray, pad=1)
    gh, gw = cropped.shape[:2]
    aspect = gw / max(gh, 1)
    cat = classify_char(ch)

    if cat == "hanzi":
        if is_ai:
            target_h = em_px * 0.96
            scale = target_h / max(gh, 1)
            if aspect > 1.35:
                scale = min(scale, (em_px * 1.06) / max(gw, 1))
        else:
            raw_rel = gh / max(median_hanzi_h, 1.0)
            clamped_rel = float(np.clip(1.0 + 0.25 * (raw_rel - 1.0), 0.86, 1.10))
            target_h = em_px * 0.96 * clamped_rel
            scale = target_h / max(gh, 1)
            if gw * scale > em_px * 1.12:
                scale = (em_px * 1.12) / max(gw, 1)
    elif cat == "flat_hanzi":
        target_w = em_px * (0.86 if ch == "一" else 0.90)
        scale = target_w / max(gw, 1)
        if gh * scale > em_px * 0.92:
            scale = (em_px * 0.92) / max(gh, 1)
    elif cat == "upper_digit":
        target_h = em_px * 0.80
        scale = target_h / max(gh, 1)
        if gw * scale > em_px * 0.82:
            scale = (em_px * 0.82) / max(gw, 1)
    elif cat == "lower_x":
        target_h = em_px * 0.54
        scale = target_h / max(gh, 1)
        if gw * scale > em_px * 0.72:
            scale = (em_px * 0.72) / max(gw, 1)
    elif cat == "lower_asc":
        scale = (em_px * 0.82) / max(gh, 1)
    elif cat == "lower_desc":
        target_h = em_px * (0.94 if ch in ("f", "φ") else 0.82)
        scale = target_h / max(gh, 1)
    elif cat == "math_op":
        if ch in ("-", "－", "–", "—", "−"):
            scale = (em_px * 0.50) / max(gw, 1)
        elif ch in ("=", "≈", "~", "≠"):
            scale = (em_px * 0.56) / max(gw, 1)
        elif ch == "→":
            scale = (em_px * 0.85) / max(gw, 1)
        else:
            scale = (em_px * 0.58) / max(max(gw, gh), 1)
    elif cat == "bracket":
        scale = (em_px * 0.92) / max(gh, 1)
    elif cat == "punct_bot":
        if ch == ".":
            scale = (em_px * 0.11) / max(max(gw, gh), 1)
        elif ch == "。":
            scale = (em_px * 0.24) / max(max(gw, gh), 1)
        elif ch in (",", "，", "、"):
            scale = (em_px * 0.24) / max(gh, 1)
        else:
            scale = (em_px * 0.44) / max(gh, 1)
    elif cat == "punct_top":
        scale = (em_px * 0.25) / max(max(gw, gh), 1)
    elif cat == "punct_mid":
        if ch in ("·", "•"):
            scale = (em_px * 0.14) / max(max(gw, gh), 1)
        else:
            scale = (em_px * 0.42) / max(gh, 1)
    else:
        scale = (em_px * 0.74) / max(gh, 1)

    nw = max(3, int(round(gw * scale)))
    nh = max(3, int(round(gh * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    sample_scale = 3 if is_fallback and not is_cjk(ch) else 1
    if sample_scale > 1:
        resized = cv2.resize(cropped, (nw * sample_scale, nh * sample_scale), interpolation=cv2.INTER_CUBIC)
    elif ch.isdecimal():
        high = cv2.resize(cropped, (nw * 3, nh * 3), interpolation=cv2.INTER_CUBIC)
        resized = cv2.resize(high, (nw, nh), interpolation=cv2.INTER_AREA)
    else:
        resized = cv2.resize(cropped, (nw, nh), interpolation=interp)

    enhanced = enhance_ink(resized, stroke_weight=stroke_weight, is_ai=is_ai, em_px=em_px, ch=ch,
                           sample_scale=sample_scale)
    if sample_scale > 1:
        enhanced = cv2.resize(enhanced, (nw, nh), interpolation=cv2.INTER_AREA)
    nh, nw = enhanced.shape[:2]
    opt_cy = compute_optical_center_y(enhanced)

    if cat in ("hanzi", "flat_hanzi"):
        y_top = int(round(-em_px * 0.44 - nh * opt_cy))
        adv = max(nw + int(em_px * 0.08), int(em_px * 0.93))
    elif cat in ("upper_digit", "lower_x", "lower_asc"):
        y_top = -nh
        adv = nw + int(em_px * 0.08)
    elif cat == "lower_desc":
        desc = int(em_px * (0.28 if ch in ("f", "φ") else 0.22))
        y_top = -(nh - desc)
        adv = nw + int(em_px * 0.08)
    elif cat == "math_op":
        y_top = int(round(-em_px * 0.42 - nh * 0.5))
        adv = nw + int(em_px * 0.20)
    elif cat == "bracket":
        y_top = int(round(-em_px * 0.44 - nh * 0.5))
        adv = nw + int(em_px * 0.10)
    elif cat == "punct_bot":
        if ch in (",", "，", "；", ";"):
            y_top = -int(nh * 0.78)
        elif ch == "。":
            y_top = -int(nh * 1.10)
        else:
            y_top = -int(nh * 0.95)
        min_adv = int(em_px * (0.52 if (is_cjk_punct or ch in ("。", "、")) else 0.24))
        adv = max(nw + int(em_px * 0.12), min_adv)
    elif cat == "punct_top":
        y_top = -int(em_px * 0.84)
        adv = nw + int(em_px * 0.06)
    elif cat == "punct_mid":
        if ch in ("·", "•"):
            # 间隔号 / 乘点精准悬浮在视觉中轴线
            y_top = int(round(-em_px * 0.42 - nh * 0.5))
            min_adv = int(em_px * (0.44 if is_cjk_punct else 0.26))
            adv = max(nw + int(em_px * 0.14), min_adv)
        else:
            y_top = int(round(-em_px * 0.34 - nh * 0.5))
            min_adv = int(em_px * (0.50 if is_cjk_punct else 0.28))
            adv = max(nw + int(em_px * 0.12), min_adv)
    else:
        y_top = int(round(-em_px * 0.44 - nh * opt_cy))
        adv = nw + int(em_px * 0.12)

    return enhanced, y_top, adv


def normalize_compound_metrics(
    raw_gray: np.ndarray,
    em_px: float,
    median_hanzi_h: float,
    has_sub: bool = True,
    has_sup: bool = False,
    stroke_weight: float = 1.0,
) -> Tuple[np.ndarray, int, int, float, float]:
    """
    校准用户亲笔整块手写的带角标变量（如 f_{c0}, U_R, R^2）。
    返回: (enhanced_gray, y_top_from_baseline, advance_px, ascent, descent)
    """
    cropped = tighten_bbox(raw_gray, pad=1)
    gh, gw = cropped.shape[:2]
    # 带角标整块高度略大于普通大写，按自然中位字高做温和软钳位缩放
    target_h = em_px * (1.08 if (has_sub and has_sup) else 0.96)
    scale = target_h / max(gh, 1)
    if gw * scale > em_px * 2.1:
        scale = (em_px * 2.1) / max(gw, 1)

    nw = max(4, int(round(gw * scale)))
    nh = max(4, int(round(gh * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(cropped, (nw, nh), interpolation=interp)
    enhanced = enhance_ink(resized, stroke_weight=stroke_weight, is_ai=False, em_px=em_px, ch="")
    nh, nw = enhanced.shape[:2]

    desc = em_px * (0.24 if has_sub else 0.04)
    y_top = -int(round(nh - desc))
    ascent = float(max(0, -y_top))
    descent = float(max(0, nh + y_top))
    adv = nw + int(em_px * 0.08)
    return enhanced, y_top, adv, ascent, descent
