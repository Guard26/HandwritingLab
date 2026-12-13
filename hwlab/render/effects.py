"""
底层手写图形特效模块：
- Multiply 正片叠底（字形与高清图表均适用，纸纹自然透出、零白块遮挡）
- 真人连写防重复微扰动（非等比缩放 + 微错切 + 手腕旋转）
- 自然手绘分数横线、自适应高度手绘根号、自适应高度手绘圆/方括号（\\left(...\\right)）
"""

from __future__ import annotations

import math
import random

import cv2
import numpy as np


def multiply_paste(
    canvas_rgb: np.ndarray,
    gray_glyph: np.ndarray,
    x: int,
    y: int,
    ink_factor: float = 1.0,
) -> None:
    """正片叠底将白底灰黑字形贴到 RGB 报告纸上（零白块遮挡，整型向量化加速）。"""
    H, W = canvas_rgb.shape[:2]
    gh, gw = gray_glyph.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + gw), min(H, y + gh)
    if x0 >= x1 or y0 >= y1:
        return
    gx0, gy0 = x0 - x, y0 - y
    gx1, gy1 = gx0 + (x1 - x0), gy0 + (y1 - y0)

    patch = gray_glyph[gy0:gy1, gx0:gx1]
    if abs(ink_factor - 1.0) > 1e-3:
        p_u16 = np.clip(255.0 - (255.0 - patch.astype(np.float32)) * ink_factor, 18.0, 255.0).astype(np.uint16)
    else:
        p_u16 = patch.astype(np.uint16)
    roi = canvas_rgb[y0:y1, x0:x1].astype(np.uint16)
    canvas_rgb[y0:y1, x0:x1] = ((roi * p_u16[:, :, None]) // 255).astype(np.uint8)


def multiply_paste_rgb(
    canvas_rgb: np.ndarray,
    img_rgb: np.ndarray,
    x: int,
    y: int,
) -> None:
    """正片叠底将白底高清曲线图/三线表 RGB 图像自然融合到纸张纹理上（uint16 向量化）。"""
    H, W = canvas_rgb.shape[:2]
    ih, iw = img_rgb.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + iw), min(H, y + ih)
    if x0 >= x1 or y0 >= y1:
        return
    ix0, iy0 = x0 - x, y0 - y
    ix1, iy1 = ix0 + (x1 - x0), iy0 + (y1 - y0)

    fg = img_rgb[iy0:iy1, ix0:ix1].astype(np.uint16)
    bg = canvas_rgb[y0:y1, x0:x1].astype(np.uint16)
    canvas_rgb[y0:y1, x0:x1] = ((bg * fg) // 255).astype(np.uint8)


def jitter_glyph(
    gray_img: np.ndarray,
    scale_jitter: float = 0.04,
    rot_deg: float = 2.2,
    shear_max: float = 0.042,
) -> np.ndarray:
    """
    真人连写微扰动（单步合成仿射矩阵 + cv2.warpAffine 加速）：
    将非等比缩放、轻微水平错切与手腕微倾角合并为单次线性变换，
    彻底消除旧版 3 次 PIL 分步重采样开销与二次边缘糊化，实测提速 ~6x！
    """
    h, w = gray_img.shape
    sx = 1.0 + random.uniform(-scale_jitter, scale_jitter)
    sy = 1.0 + random.uniform(-scale_jitter, scale_jitter)
    sh = random.uniform(-shear_max, shear_max) if max(w, h) > 14 else 0.0
    ang = random.uniform(-rot_deg, rot_deg) if max(w, h) > 10 else 0.0

    rad = math.radians(ang)
    c, s = math.cos(rad), math.sin(rad)
    # A = R(ang) @ Shear(sh) @ Scale(sx, sy)
    a00 = c * sx
    a01 = (c * sh - s) * sy
    a10 = s * sx
    a11 = (s * sh + c) * sy

    # 计算变换后四个角点包围盒，避免裁切笔锋
    cx, cy = (w - 1) * 0.5, (h - 1) * 0.5
    corners_x = (-cx, cx, -cx, cx)
    corners_y = (-cy, -cy, cy, cy)
    tx_pts = [a00 * x + a01 * y for x, y in zip(corners_x, corners_y)]
    ty_pts = [a10 * x + a11 * y for x, y in zip(corners_x, corners_y)]
    out_w = max(2, int(math.ceil(max(tx_pts) - min(tx_pts))) + 2)
    out_h = max(2, int(math.ceil(max(ty_pts) - min(ty_pts))) + 2)

    ocx, ocy = (out_w - 1) * 0.5, (out_h - 1) * 0.5
    M = np.array(
        [
            [a00, a01, ocx - (a00 * cx + a01 * cy)],
            [a10, a11, ocy - (a10 * cx + a11 * cy)],
        ],
        dtype=np.float32,
    )
    return cv2.warpAffine(
        gray_img,
        M,
        (out_w, out_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255,
    )


def _draw_math_stroke(canvas, points, left, top, right, bottom, thickness, dark):
    # Supersample just the stroke bounds. OpenCV adds roughly one pixel to the pen diameter.
    scale = 4
    width, height = right - left, bottom - top
    mask = np.full((height * scale, width * scale), 255, np.uint8)
    local = np.rint((points - [left, top]) * scale).astype(np.int32)
    cv2.polylines(mask, [local], False, color=dark,
                  thickness=max(1, round(thickness * scale) - 1), lineType=cv2.LINE_AA)
    multiply_paste(canvas, cv2.resize(mask, (width, height), interpolation=cv2.INTER_AREA), left, top)


def draw_hand_hline(
    canvas_rgb: np.ndarray,
    x0: float,
    x1: float,
    y: float,
    thickness: float = 2,
    dark: int = 22,
) -> None:
    """绘制带自然微弧、柔化抗锯齿的手写分数线/根号顶横线。"""
    length = max(10, int(x1 - x0))
    xs = np.linspace(x0, x1, max(8, length // 14))
    slope = random.uniform(-1.2, 1.2)
    arch = random.uniform(-1.0, 1.0)
    pts = []
    for k, xx in enumerate(xs):
        t = k / max(1, len(xs) - 1)
        yy = y + slope * (t - 0.5) + arch * math.sin(math.pi * t) + random.uniform(-0.4, 0.4)
        pts.append([xx, yy])
    pts_arr = np.array(pts, dtype=np.float32).reshape((-1, 1, 2))
    pad = 8
    bx0, by0 = max(0, int(x0) - pad), max(0, int(y) - 12)
    bx1, by1 = min(canvas_rgb.shape[1], int(x1) + pad), min(canvas_rgb.shape[0], int(y) + 12)
    if bx1 <= bx0 or by1 <= by0:
        return
    _draw_math_stroke(canvas_rgb, pts_arr, bx0, by0, bx1, by1, thickness, dark)


def draw_hand_sqrt_hook(
    canvas_rgb: np.ndarray,
    bx0: int,
    top_y: float,
    rad_w: int,
    rad_h: int,
    thickness: float = 2,
    dark: int = 22,
) -> None:
    """绘制自适应高度手写根号左侧折勾。"""
    pts = np.array(
        [
            [bx0 + 2, int(top_y + rad_h * 0.58)],
            [bx0 + int(rad_w * 0.24), int(top_y + rad_h * 0.50)],
            [bx0 + int(rad_w * 0.52), int(top_y + rad_h * 0.94)],
            [bx0 + rad_w, int(top_y + 2)],
        ],
        dtype=np.int32,
    ).reshape((-1, 1, 2))
    pad = 8
    rx0, ry0 = max(0, bx0 - pad), max(0, int(top_y) - pad)
    rx1, ry1 = min(canvas_rgb.shape[1], bx0 + rad_w + pad), min(canvas_rgb.shape[0], int(top_y + rad_h) + pad)
    if rx1 <= rx0 or ry1 <= ry0:
        return
    _draw_math_stroke(canvas_rgb, pts, rx0, ry0, rx1, ry1, thickness, dark)


def draw_hand_delim(
    canvas_rgb: np.ndarray,
    delim: str,
    x: float,
    top_y: float,
    bot_y: float,
    width: float,
    thickness: int = 2,
    dark: int = 22,
) -> None:
    """
    绘制自适应高度手写大括号 ( ) [ ] |，彻底解决 \\left(\\frac{...}{...}\\right) 括号太矮问题。
    """
    h = max(20.0, bot_y - top_y)
    w = max(10.0, width)
    pts = []

    if delim in ("(", ")"):
        # 二次贝塞尔平滑弧线 + 轻微手写自然抖动
        is_left = delim == "("
        x_edge = x + w * (0.85 if is_left else 0.15)
        x_ctrl = x + w * (0.05 if is_left else 0.95)
        mid_y = (top_y + bot_y) * 0.5 + random.uniform(-1.5, 1.5)
        steps = max(14, int(h // 7))
        for k in range(steps + 1):
            t = k / steps
            omt = 1.0 - t
            px = (omt * omt) * x_edge + 2.0 * omt * t * x_ctrl + (t * t) * x_edge + random.uniform(-0.4, 0.4)
            py = (omt * omt) * top_y + 2.0 * omt * t * mid_y + (t * t) * bot_y + random.uniform(-0.35, 0.35)
            pts.append([int(round(px)), int(round(py))])
    elif delim in ("[", "]"):
        is_left = delim == "["
        x_outer = x + w * (0.25 if is_left else 0.75)
        x_tip = x + w * (0.90 if is_left else 0.10)
        pts = [
            [int(round(x_tip)), int(round(top_y + random.uniform(-0.8, 0.8)))],
            [int(round(x_outer)), int(round(top_y + random.uniform(-0.8, 0.8)))],
            [int(round(x_outer + random.uniform(-1.0, 1.0))), int(round(bot_y + random.uniform(-0.8, 0.8)))],
            [int(round(x_tip)), int(round(bot_y + random.uniform(-0.8, 0.8)))],
        ]
    else:  # "|"
        xc = x + w * 0.5
        pts = [
            [int(round(xc + random.uniform(-0.8, 0.8))), int(round(top_y))],
            [int(round(xc + random.uniform(-0.8, 0.8))), int(round(bot_y))],
        ]

    pts_arr = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
    pad = 8
    bx0 = max(0, int(x) - pad)
    by0 = max(0, int(top_y) - pad)
    bx1 = min(canvas_rgb.shape[1], int(x + w) + pad)
    by1 = min(canvas_rgb.shape[0], int(bot_y) + pad)
    if bx1 <= bx0 or by1 <= by0:
        return
    tmp = np.full((by1 - by0, bx1 - bx0), 255, dtype=np.uint8)
    cv2.polylines(tmp, [pts_arr - np.array([[[bx0, by0]]], dtype=np.int32)], False, color=dark, thickness=thickness, lineType=cv2.LINE_AA)
    tmp = cv2.GaussianBlur(tmp, (3, 3), 0.55)
    multiply_paste(canvas_rgb, tmp, bx0, by0)
