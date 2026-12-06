"""
OneNote / 平板横版 16:9 个人手写采集模板生成器
特性：
1. 2880x1620 高清大格 + 四角品红透视定位靶标 + 纯浅蓝可滤除米字格；
2. 支持任意页数，并支持 `--from-md` 动态扫描报告生成高频带角标变量补充采字页（如 f_{c0}, U_R, R^2）；
3. 输出标准化 template_manifest.json（每格携带 kind='char'|'compound' 与规范键）。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image, ImageDraw

from hwlab.config import load_pil_font
from hwlab.data.charsets import PRESET_150_SHEETS, CompoundSpec, extract_frequent_compounds_from_md
from hwlab.data.ids_engine import get_default_ids_engine

CANVAS_W = 2880
CANVAS_H = 1620
COLS = 10
ROWS = 5
CELLS_PER_SHEET = COLS * ROWS

MARKER_MARGIN = 68
MARKER_SIZE = 34
MARKERS = [
    (MARKER_MARGIN, MARKER_MARGIN),
    (CANVAS_W - MARKER_MARGIN, MARKER_MARGIN),
    (CANVAS_W - MARKER_MARGIN, CANVAS_H - MARKER_MARGIN),
    (MARKER_MARGIN, CANVAS_H - MARKER_MARGIN),
]

GRID_LEFT = 140
GRID_TOP = 165
CELL_W = 248
CELL_H = 264
GAP_X = 13
GAP_Y = 16
HEADER_H = 48

BG_COLOR = (255, 255, 255)
TITLE_COLOR = (30, 120, 220)
SUB_COLOR = (70, 150, 230)
BORDER_COLOR = (100, 180, 245)
HEADER_BG = (232, 244, 255)
GUIDE_COLOR = (200, 230, 252)
PROMPT_TEXT_COLOR = (45, 130, 225)
IDX_COLOR = (130, 185, 240)
MARKER_COLOR = (255, 0, 220)


def _draw_dashed_line(draw: ImageDraw.ImageDraw, p1, p2, color, dash=8, gap=6, width=2):
    x1, y1 = p1
    x2, y2 = p2
    dx, dy = x2 - x1, y2 - y1
    dist = (dx * dx + dy * dy) ** 0.5
    if dist == 0:
        return
    ux, uy = dx / dist, dy / dist
    pos = 0.0
    while pos < dist:
        end = min(pos + dash, dist)
        draw.line([(x1 + ux * pos, y1 + uy * pos), (x1 + ux * end, y1 + uy * end)], fill=color, width=width)
        pos += dash + gap


def _draw_marker(draw: ImageDraw.ImageDraw, cx: int, cy: int, size: int):
    half = size // 2
    draw.rectangle([cx - half, cy - half, cx + half, cy + half], fill=MARKER_COLOR)
    inner = half - 6
    draw.rectangle([cx - inner, cy - inner, cx + inner, cy + inner], fill=BG_COLOR)
    dot = 5
    draw.ellipse([cx - dot, cy - dot, cx + dot, cy + dot], fill=MARKER_COLOR)


def _draw_prompt_item(
    draw: ImageDraw.ImageDraw,
    item: Dict[str, Any],
    x0: int,
    y0: int,
    font_main,
    font_script,
):
    """在格子顶栏居中绘制参考字符或带上下标的复合变量提示。"""
    if item["kind"] == "char":
        ch = item["token"]
        bbox = draw.textbbox((0, 0), ch, font=font_main)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        tx = x0 + (CELL_W - tw) // 2 - bbox[0]
        ty = y0 + (HEADER_H - th) // 2 - bbox[1]
        draw.text((tx, ty), ch, fill=PROMPT_TEXT_COLOR, font=font_main)
        return

    base = item["base"]
    sub = item.get("sub", "")
    sup = item.get("sup", "")
    b_box = draw.textbbox((0, 0), base, font=font_main)
    bw, bh = b_box[2] - b_box[0], b_box[3] - b_box[1]
    sub_w = draw.textbbox((0, 0), sub, font=font_script)[2] if sub else 0
    sup_w = draw.textbbox((0, 0), sup, font=font_script)[2] if sup else 0
    tot_w = bw + max(sub_w, sup_w) + 2

    bx = x0 + (CELL_W - tot_w) // 2 - b_box[0]
    by = y0 + (HEADER_H - bh) // 2 - b_box[1] - 2
    draw.text((bx, by), base, fill=PROMPT_TEXT_COLOR, font=font_main)

    sx = bx + b_box[0] + bw + 2
    if sup:
        draw.text((sx, y0 + 3), sup, fill=PROMPT_TEXT_COLOR, font=font_script)
    if sub:
        draw.text((sx, y0 + 21), sub, fill=PROMPT_TEXT_COLOR, font=font_script)


def _build_compound_sheet(
    compounds: List[CompoundSpec],
    sheet_num: int,
    variants_per_item: int = 2,
) -> Dict[str, Any]:
    items: List[Dict[str, Any]] = []
    for sp in compounds:
        for _ in range(variants_per_item):
            if len(items) >= CELLS_PER_SHEET:
                break
            items.append({
                "kind": "compound",
                "token": sp.key,
                "base": sp.base,
                "sub": sp.sub,
                "sup": sp.sup,
            })
        if len(items) >= CELLS_PER_SHEET:
            break

    sid = f"sheet_{sheet_num:02d}"
    return {
        "id": sid,
        "filename": f"{sid}_动态高频带角标变量{len(items)}.png",
        "title": f"补充采集表 {sid.upper()}：报告高频带角标变量整块直出（{len(items)}格，每项{variants_per_item}变体）",
        "subtitle": "将每个带角标变量按日常自然比例整块写在白色米字格内；排版时将优先整块调用，彻底消除角标拼装割裂感",
        "items": items,
    }


def generate_templates(
    out_dir: Path,
    preset: str = "150",
    from_md: Optional[Path] = None,
    compound_only: bool = False,
    compound_top_k: int = 25,
    compound_variants: int = 2,
    extra_chars: Optional[List[str]] = None,
    extra_variants: int = 2,
    existing_hanzi: Optional[List[str]] = None,
) -> Path:
    """
    生成采集模板 PNG 与 template_manifest.json。
    支持 preset 档位：
      - "150"       : 5 页快速体验表（150 汉字 + 100 符号，约 15 分钟写完）
      - "300"       : 8 页 Set-Cover 甜点档（300 最优覆盖汉字 + 100 符号，覆盖 93%+ 部件与 12/12 结构）
      - "300-delta" : 3 页老用户增量补盲表（在既有 150 字基础上精准补齐 150 个缺口偏旁汉字，免重抄前 5 页！）
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sheet_specs: List[Dict[str, Any]] = []
    if not compound_only and not extra_chars:
        if preset == "150":
            for raw in PRESET_150_SHEETS:
                sheet_specs.append({
                    "id": raw["id"],
                    "filename": raw["filename"],
                    "title": raw["title"],
                    "subtitle": raw["subtitle"],
                    "items": [{"kind": "char", "token": ch} for ch in raw["chars"]],
                })
        elif preset == "300":
            eng = get_default_ids_engine()
            opt_300 = eng.select_optimal_charset(target_size=300)
            cov = eng.evaluate_coverage(opt_300)
            cov_pct = cov["weighted_component_coverage"] * 100.0
            for page_i in range(6):
                chunk = opt_300[page_i * CELLS_PER_SHEET : (page_i + 1) * CELLS_PER_SHEET]
                sid = f"sheet_{page_i + 1:02d}"
                sheet_specs.append({
                    "id": sid,
                    "filename": f"{sid}_SetCover最优汉字50.png",
                    "title": f"个人手写采集表 {page_i + 1}/8：Set-Cover 最优部件覆盖汉字（{len(chunk)}字，全表覆盖{cov_pct:.1f}%）",
                    "subtitle": "经 Unicode IDS 加权集合覆盖精选，写完 6 页汉字即可覆盖 12/12 全部结构与 93%+ 常用部件，大幅减少生僻字变形",
                    "items": [{"kind": "char", "token": ch} for ch in chunk],
                })
            # 追加 2 页 100 符号表（sheet_07, sheet_08）
            for offset, raw in enumerate(PRESET_150_SHEETS[3:], start=7):
                sid = f"sheet_{offset:02d}"
                sheet_specs.append({
                    "id": sid,
                    "filename": f"{sid}_{raw['filename'].split('_', 2)[-1]}",
                    "title": raw["title"].replace("4/5", "7/8").replace("5/5", "8/8"),
                    "subtitle": raw["subtitle"],
                    "items": [{"kind": "char", "token": ch} for ch in raw["chars"]],
                })
        elif preset == "300-delta":
            eng = get_default_ids_engine()
            base_hanzi = list(existing_hanzi) if existing_hanzi else [c for s in PRESET_150_SHEETS[:3] for c in s["chars"]]
            delta_150 = eng.select_incremental_delta(base_hanzi, add_count=150)
            cov_after = eng.evaluate_coverage(base_hanzi + delta_150)
            cov_pct = cov_after["weighted_component_coverage"] * 100.0
            for page_i in range(3):
                chunk = delta_150[page_i * CELLS_PER_SHEET : (page_i + 1) * CELLS_PER_SHEET]
                sheet_num = 6 + page_i
                sid = f"sheet_{sheet_num:02d}"
                sheet_specs.append({
                    "id": sid,
                    "filename": f"{sid}_增量补盲最优汉字50.png",
                    "title": f"增量补盲表 {sid.upper()} ({page_i + 1}/3)：填补偏旁盲区（与原150字合并覆盖{cov_pct:.1f}%·12/12结构）",
                    "subtitle": "无需重抄前 5 页！写完这 3 页放进 local/filled_sheets/ 后运行 hwlab sheet extract 即可无缝升级至 300 字黄金库",
                    "items": [{"kind": "char", "token": ch} for ch in chunk],
                })
        else:
            raise ValueError(f"不支持的 preset='{preset}'，可选: '150' | '300' | '300-delta'")

    if from_md is not None:
        md_text = Path(from_md).read_text(encoding="utf-8-sig")
        compounds = extract_frequent_compounds_from_md(md_text, top_k=compound_top_k)
        if compounds:
            next_num = len(sheet_specs) + 1
            if compound_only:
                next_num = 6
            sheet_specs.append(_build_compound_sheet(compounds, sheet_num=next_num, variants_per_item=compound_variants))
        else:
            print(f"[TemplateGen] 未在 {from_md} 中检测到可提取的带角标变量。")

    if extra_chars:
        dedup = list(dict.fromkeys(c for c in extra_chars if c.strip()))
        items = []
        for ch in dedup:
            for _ in range(max(1, extra_variants)):
                if len(items) < CELLS_PER_SHEET:
                    items.append({"kind": "char", "token": ch})
        next_num = max(7, len(sheet_specs) + 1)
        sid = f"sheet_{next_num:02d}"
        sheet_specs.append({
            "id": sid,
            "filename": f"{sid}_顽固汉字补写纠错{len(items)}.png",
            "title": f"补写纠错表 {sid.upper()}：AI 质检标记的顽固生僻/偏旁汉字（{len(items)}格）",
            "subtitle": "写完放进 local/filled_sheets/ 后运行 hwlab sheet extract，即可永久升级为亲笔直出或加入微调训练集",
            "items": items,
        })

    font_title = load_pil_font("sans_bold", 36)
    font_sub = load_pil_font("sans", 21)
    font_char = load_pil_font("sans_bold", 30)
    font_script = load_pil_font("sans_bold", 19)
    font_idx = load_pil_font("sans", 17)

    manifest: Dict[str, Any] = {
        "version": 2,
        "canvas": {"width": CANVAS_W, "height": CANVAS_H},
        "markers": MARKERS,
        "grid": {
            "left": GRID_LEFT,
            "top": GRID_TOP,
            "cols": COLS,
            "rows": ROWS,
            "cell_w": CELL_W,
            "cell_h": CELL_H,
            "gap_x": GAP_X,
            "gap_y": GAP_Y,
            "header_h": HEADER_H,
        },
        "sheets": [],
    }

    for sheet in sheet_specs:
        items = sheet["items"]
        if len(items) > CELLS_PER_SHEET:
            raise ValueError(f"{sheet['id']} 超过单页最大 50 格上限: {len(items)}")

        img = Image.new("RGB", (CANVAS_W, CANVAS_H), BG_COLOR)
        draw = ImageDraw.Draw(img)

        for mx, my in MARKERS:
            _draw_marker(draw, mx, my, MARKER_SIZE)

        draw.text((140, 42), sheet["title"], fill=TITLE_COLOR, font=font_title)
        draw.text((140, 96), sheet["subtitle"], fill=SUB_COLOR, font=font_sub)
        draw.text((CANVAS_W - 310, 48), f"[{sheet['id'].upper()}]", fill=SUB_COLOR, font=font_title)

        cells_meta = []
        for idx, item in enumerate(items):
            r, c = divmod(idx, COLS)
            x0 = GRID_LEFT + c * (CELL_W + GAP_X)
            y0 = GRID_TOP + r * (CELL_H + GAP_Y)
            x1 = x0 + CELL_W
            y1 = y0 + CELL_H
            wy0, wy1 = y0 + HEADER_H, y1

            draw.rectangle([x0, y0, x1, wy0], fill=HEADER_BG)
            wcx, wcy = (x0 + x1) // 2, (wy0 + wy1) // 2
            _draw_dashed_line(draw, (wcx, wy0 + 4), (wcx, wy1 - 4), GUIDE_COLOR, dash=7, gap=6, width=2)
            _draw_dashed_line(draw, (x0 + 4, wcy), (x1 - 4, wcy), GUIDE_COLOR, dash=7, gap=6, width=2)
            _draw_dashed_line(draw, (x0 + 8, wy0 + 8), (x1 - 8, wy1 - 8), GUIDE_COLOR, dash=6, gap=9, width=1)
            _draw_dashed_line(draw, (x1 - 8, wy0 + 8), (x0 + 8, wy1 - 8), GUIDE_COLOR, dash=6, gap=9, width=1)

            draw.rectangle([x0, y0, x1, y1], outline=BORDER_COLOR, width=2)
            draw.line([(x0, wy0), (x1, wy0)], fill=BORDER_COLOR, width=2)

            draw.text((x0 + 8, y0 + 13), f"{idx + 1:02d}", fill=IDX_COLOR, font=font_idx)
            _draw_prompt_item(draw, item, x0, y0, font_char, font_script)

            cell_entry: Dict[str, Any] = {
                "index": idx + 1,
                "row": r,
                "col": c,
                "kind": item["kind"],
                "char": item["token"],  # 兼容旧版 manifest 字段名
                "token": item["token"],
                "write_box": [x0, wy0, x1, wy1],
            }
            if item["kind"] == "compound":
                cell_entry["base"] = item["base"]
                cell_entry["sub"] = item.get("sub", "")
                cell_entry["sup"] = item.get("sup", "")
            cells_meta.append(cell_entry)

        out_path = out_dir / sheet["filename"]
        img.save(out_path, "PNG", optimize=True)
        manifest["sheets"].append({
            "id": sheet["id"],
            "filename": sheet["filename"],
            "title": sheet["title"],
            "cells": cells_meta,
        })
        print(f"[TemplateGen] Generated: {out_path} ({len(items)} cells)")

    meta_path = out_dir / "template_manifest.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"[TemplateGen] Saved manifest: {meta_path}")
    return meta_path
