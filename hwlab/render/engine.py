"""
个人手写多页流式排版引擎 (HandwrittenReportEngine)
核心升级：
1. 测量与渲染全链路命中 GlyphPool 内存缓存，多页长报告 CPU 排版 < 0.3 s；
2. 完整支持自适应高度手写大括号 \\left(...\\right)、复合角标整块优先直出、超宽独立公式自动折行/缩放防溢出；
3. 模拟人类「行尾弹性微贪 + 严格避头尾法则 + 行级微浪漂移 + 字级微扰动」；
4. 300 DPI 高清曲线图与中文三线表自动裁白边 + Multiply 正片叠底自然融合 + 智能防跨页截断。
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image

from hwlab.config import PaperConfig
from hwlab.glyph.pool import GlyphPool
from hwlab.render.effects import (
    draw_hand_delim,
    draw_hand_hline,
    draw_hand_sqrt_hook,
    jitter_glyph,
    multiply_paste,
    multiply_paste_rgb,
)
from hwlab.render.markdown_parser import DocBlock
from hwlab.render.math_ast import (
    collect_chars_from_ast,
    extract_script_compound_key,
    parse_math_ast,
    split_display_math,
)
from hwlab.render.paper import PaperCanvas


NO_LINE_START = set("，。、：；！？）)】].,:%°")
NO_LINE_END = set("（([【")


def collect_document_chars(blocks: Sequence[DocBlock], header_info: Optional[Dict[str, str]] = None) -> List[str]:
    """扫描页眉与全部文档块（含行内/块级公式中的 \\text{汉字}），提取待渲染字符集。"""
    chars: List[str] = []
    for v in (header_info or {}).values():
        chars.extend(list(str(v)))
    for b in blocks:
        if b.kind in ("heading", "paragraph"):
            full_txt = (b.prefix or "") + b.text
            for p in re.split(r"(\$[^$\n]+\$)", full_txt):
                if p.startswith("$") and p.endswith("$") and len(p) >= 2:
                    chars.extend(collect_chars_from_ast(parse_math_ast(p[1:-1])))
                else:
                    chars.extend(list(p))
        elif b.kind == "math":
            chars.extend(collect_chars_from_ast(parse_math_ast(b.text)))
    return chars


def _trim_image_whitespace(img_rgb: np.ndarray, pad: int = 10) -> np.ndarray:
    """温和裁切 300 DPI PNG 四周冗余纯白边，让嵌入版面更紧凑大方。"""
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    ys, xs = np.where(gray < 248)
    if len(xs) < 10:
        return img_rgb
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(img_rgb.shape[0], int(ys.max()) + pad + 1)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(img_rgb.shape[1], int(xs.max()) + pad + 1)
    return img_rgb[y0:y1, x0:x1]


class HandwrittenReportEngine:
    """多页手写科学报告流式排版与导出引擎。"""

    def __init__(
        self,
        pool: GlyphPool,
        paper_cfg: PaperConfig,
        header_info: Optional[Dict[str, str]] = None,
        start_page_num: int = 1,
        em_body: Optional[float] = None,
        line_step: Optional[float] = None,
    ):
        self.pool = pool
        self.paper_cfg = paper_cfg
        self.paper = PaperCanvas(paper_cfg)
        self.header_info = dict(header_info or {})
        self.start_page_num = int(start_page_num)

        lay = paper_cfg.layout
        self.page_h, self.page_w = self.paper.page_h, self.paper.page_w
        self.margin_left = lay.margin_left
        self.margin_right = lay.margin_right
        self.content_top = lay.content_top
        self.content_bottom = lay.content_bottom
        self.em_body = float(em_body if em_body is not None else lay.em_body)
        self.line_step = float(line_step if line_step is not None else lay.line_step)
        self.greedy_over_px = float(lay.greedy_over_px)

        self.pages: List[np.ndarray] = []
        self.page_boxes: List[List[Dict[str, Any]]] = []
        self.cur_page: np.ndarray = np.empty((1, 1, 3), dtype=np.uint8)
        self.cur_boxes: List[Dict[str, Any]] = []
        self.cur_y: float = float(self.content_top)
        self.page_idx: int = 0
        self._new_page()

    def _record_glyph_box(self, ch: str, x: int, y: int, img: np.ndarray) -> None:
        meta = getattr(self.pool, "last_glyph_meta", None) or {}
        src = str(meta.get("source", ""))
        if len(ch) != 1 or not ch.isprintable() or ch.isspace():
            return
        gh, gw = img.shape[:2]
        self.cur_boxes.append(
            {
                "ch": ch,
                "x": int(x),
                "y": int(y),
                "w": int(gw),
                "h": int(gh),
                "src": src or "ai",
                **{key: meta[key] for key in ("sample_id", "sha256") if key in meta},
                "v": int(meta.get("variant", 0)),
            }
        )

    def _new_page(self) -> None:
        self.cur_page = self.paper.new_page_rgb()
        self.pages.append(self.cur_page)
        self.cur_boxes = []
        self.page_boxes.append(self.cur_boxes)
        self.page_idx += 1
        self.cur_y = float(self.content_top)
        self._fill_header(self.start_page_num + self.page_idx - 1)

    def _fill_header(self, page_num: int) -> None:
        info = dict(self.header_info)
        info["page"] = str(page_num)

        for slot in self.paper_cfg.header_slots:
            text = info.get(slot.key, "")
            if not text:
                continue

            em_cur = slot.em
            avail = max(20, slot.x1 - slot.x0 - 8)

            def _measure_str(em_val: float) -> Tuple[List[Tuple[Optional[np.ndarray], int, int]], float]:
                arr = []
                w_sum = 0.0
                for ch in text:
                    if ch == " ":
                        sp = int(em_val * 0.35)
                        arr.append((None, 0, sp))
                        w_sum += sp
                    else:
                        g, yt, adv = self.pool.get_glyph(ch, em_val, advance_variant=False)
                        arr.append((g, yt, adv))
                        w_sum += adv
                return arr, w_sum

            _, tot_w = _measure_str(em_cur)
            if tot_w > avail and tot_w > 0:
                em_cur = em_cur * max(0.84, avail / tot_w)
                _, tot_w = _measure_str(em_cur)

            squeeze = min(1.0, avail / max(tot_w, 1.0))
            eff_w = tot_w * squeeze

            if slot.align == "center":
                sx = slot.x0 + max(4.0, (avail - eff_w) / 2.0)
            elif slot.align == "right":
                sx = max(slot.x0 + 4.0, slot.x1 - 4.0 - eff_w)
            else:
                sx = slot.x0 + 8.0

            cx = sx
            for ch in text:
                if ch == " ":
                    cx += int(em_cur * 0.35) * squeeze
                    continue
                g, yt, adv = self.pool.get_glyph(ch, em_cur, advance_variant=True)
                jg = jitter_glyph(g, scale_jitter=0.025, rot_deg=1.5)
                px = int(round(cx))
                py = int(round(slot.baseline_y + yt + random.uniform(-1.6, 1.6)))
                multiply_paste(
                    self.cur_page,
                    jg,
                    px,
                    py,
                    ink_factor=random.uniform(1.02, 1.12),
                )
                self._record_glyph_box(ch, px, py, jg)
                cx += adv * squeeze

    # ===================== 数学 AST 测量与渲染 =====================
    def _structure(self, node, em, depth, origin=None):
        """Use the same child offsets during measurement and painting."""
        kind = node["type"]
        body = node.get("body", [])
        if kind == "operator":
            body = [{"type": "char", "val": node["val"]}]
        size = em * 1.32 if kind == "operator" else em
        w, a, d = self.measure_ast(body, size, frac_depth=depth) if body else (0., 0., 0.)
        children = [(body, size, 0., 0.)]
        if kind in ("operator", "stack"):
            above, below = node.get("sup"), node.get("sub")
            stacked = node.get("limits", True)
            small = em * .56
            upper = self.measure_ast(above, small, frac_depth=depth) if above else (0, 0, 0)
            lower = self.measure_ast(below, small, frac_depth=depth) if below else (0, 0, 0)
            span = max(upper[0], lower[0])
            width = max(w, span) if stacked else w + span
            if stacked:
                children[0] = (body, size, (width-w)/2, 0)
            if above:
                lift = a + upper[2] + em*.09 if stacked else em*.72
                children.append((above, small, (width-upper[0])/2 if stacked else w, -lift))
                a = max(a, lift + upper[1])
            if below:
                drop = d + lower[1] + em*.09 if stacked else em*.32
                children.append((below, small, (width-lower[0])/2 if stacked else w, drop))
                d = max(d, drop + lower[2])
            w = width + .08*em
        elif kind == "accent":
            w = max(w, .55*em)
            if origin:
                self._accent(node["mark"], origin[0], origin[1]-a-em*.18, w, em)
            a += em*.36
        if origin:
            for parts, scale, dx, dy in children:
                if parts:
                    self.draw_ast(parts, origin[0]+dx, origin[1]+dy, scale, frac_depth=depth)
        return w, a, d

    def _accent(self, mark, x, y, width, em):
        color = (int(self.pool.target_ink_dark),)*3
        weight = max(1, round(em*.04*self.pool.stroke_weight))
        if mark.endswith("dot"):
            n = {"dot": 1, "ddot": 2, "dddot": 3}[mark]
            for i in range(n):
                at = x + width/2 + (i-(n-1)/2)*em*.19
                cv2.circle(self.cur_page, (round(at), round(y)), max(2, round(em*.053)), color, -1, cv2.LINE_AA)
            return
        start, end = x + .04*em, x + width - .04*em
        points = [(start, y), (end, y)]
        if mark == "vec":
            points += [(end-.14*em, y-.08*em), (end, y), (end-.14*em, y+.08*em)]
        elif mark.endswith("hat"):
            points.insert(1, (x+width/2, y-.12*em))
        elif mark.endswith("tilde"):
            points = [(start+(end-start)*t, y-.06*em*math.sin(2*math.pi*t)) for t in np.linspace(0, 1, 20)]
        cv2.polylines(self.cur_page, [np.rint(points).astype(np.int32)], False, color, weight, cv2.LINE_AA)

    def measure_ast(
        self,
        nodes: Sequence[Dict[str, Any]],
        em: float,
        is_script: bool = False,
        frac_depth: int = 0,
    ) -> Tuple[float, float, float]:
        """返回 (width, ascent_above_baseline, descent_below_baseline)，纯查缓存零状态污染。"""
        total_w = 0.0
        max_asc = em * 0.72
        max_desc = em * 0.22
        tight = 0.84 if is_script else 1.0

        for nd in nodes:
            t = nd["type"]
            if t == "char":
                ch = nd["val"]
                if ch == " ":
                    total_w += em * 0.28 * tight
                else:
                    _, _, adv = self.pool.get_glyph(ch, em, advance_variant=False)
                    total_w += adv * tight

            elif t in ("group", "accent", "stack", "operator"):
                width, ascent, descent = self._structure(nd, em, frac_depth)
                total_w += width
                max_asc, max_desc = max(max_asc, ascent), max(max_desc, descent)

            elif t == "script":
                ck = extract_script_compound_key(nd)
                if ck:
                    cmp_hit = self.pool.get_compound_glyph(
                        ck, em,
                        has_sub=bool(nd.get("sub")),
                        has_sup=bool(nd.get("sup")),
                        advance_variant=False,
                    )
                    if cmp_hit is not None:
                        _, _, adv, ca, cd = cmp_hit
                        total_w += adv * tight
                        max_asc = max(max_asc, ca)
                        max_desc = max(max_desc, cd)
                        continue

                bw, ba, bd = self.measure_ast([nd["base"]], em, is_script=is_script, frac_depth=frac_depth)
                sw, sa, sd = (
                    self.measure_ast(nd["sub"], em * 0.55, is_script=True, frac_depth=frac_depth)
                    if nd.get("sub") else (0.0, 0.0, 0.0)
                )
                pw, pa, pd = (
                    self.measure_ast(nd["sup"], em * 0.54, is_script=True, frac_depth=frac_depth)
                    if nd.get("sup") else (0.0, 0.0, 0.0)
                )
                # 若 base 是高括号/分式，上标抬升到 base 顶部附近而非固定腰部！
                sup_lift = max(em * 0.50, ba - em * 0.22)
                sub_drop = max(em * 0.20, bd * 0.85)
                total_w += bw + max(sw, pw) + em * 0.04
                max_asc = max(max_asc, ba, sup_lift + pa)
                max_desc = max(max_desc, bd, sub_drop + sd)

            elif t == "delim":
                bw, ba, bd = self.measure_ast(nd["body"], em, is_script=is_script, frac_depth=frac_depth)
                is_tall = (ba + bd) > em * 1.28
                dw_l = (em * (0.34 if is_tall else 0.30)) if nd.get("left") else 0.0
                dw_r = (em * (0.34 if is_tall else 0.30)) if nd.get("right") else 0.0
                total_w += dw_l + bw + dw_r + em * 0.04
                max_asc = max(max_asc, ba + (6.0 if is_tall else 0.0))
                max_desc = max(max_desc, bd + (6.0 if is_tall else 0.0))

            elif t == "frac":
                f_em = em * (0.84 if frac_depth == 0 else 0.78)
                nw, na, ndesc = self.measure_ast(nd["num"], f_em, frac_depth=frac_depth + 1)
                dw, da, ddesc = self.measure_ast(nd["den"], f_em, frac_depth=frac_depth + 1)
                w = max(nw, dw) + em * 0.32
                total_w += w + em * 0.14
                bar_y = em * 0.34
                max_asc = max(max_asc, bar_y + 11 + na + ndesc)
                max_desc = max(max_desc, max(0.0, 11 + da + ddesc - bar_y))

            elif t == "sqrt":
                bw, ba, bd = self.measure_ast(nd["body"], em, frac_depth=frac_depth)
                if nd.get("index"):
                    iw, ia, _ = self.measure_ast(nd["index"], em*.46)
                    total_w += max(0., iw - em*.23)
                    max_asc = max(max_asc, ba + 12 + ia)
                total_w += em * 0.62 + bw + em * 0.24
                max_asc = max(max_asc, ba + 16)
                max_desc = max(max_desc, bd)

        return total_w, max_asc, max_desc

    def draw_ast(
        self,
        nodes: Sequence[Dict[str, Any]],
        x: float,
        baseline_y: float,
        em: float,
        is_script: bool = False,
        frac_depth: int = 0,
    ) -> float:
        cx = x
        tight = 0.84 if is_script else 1.0
        stroke_th = max(2, int(round(em * 0.038 * self.pool.stroke_weight)))
        from hwlab.glyph.normalizer import BASE_TARGET_SW_AT_68
        math_width = BASE_TARGET_SW_AT_68 * (max(em, 24) / 68) ** 0.35 * self.pool.stroke_weight
        stroke_dark = int(self.pool.target_ink_dark + 8)

        for nd in nodes:
            t = nd["type"]
            if t == "char":
                ch = nd["val"]
                if ch == " ":
                    cx += em * 0.28 * tight
                    continue
                g, yt, adv = self.pool.get_glyph(ch, em, advance_variant=True)
                jg = jitter_glyph(g, scale_jitter=0.028, rot_deg=1.5)
                if nd.get("style") == "italic" and ch.isalpha() and ord(ch) < 1024:
                    h, w = jg.shape[:2]
                    jg = cv2.warpAffine(jg, np.float32([[1, -.14, .14*h], [0, 1, 0]]),
                                        (w+math.ceil(h*.14), h), borderValue=255)
                elif nd.get("style") == "bold":
                    jg = cv2.erode(jg, np.ones((2, 2), np.uint8))
                dy = random.uniform(-1.4, 1.4) if is_script else random.uniform(-1.9, 1.9)
                if is_script and ch in ("-", "+", "±"):
                    yt = int(round(-em * 0.42 - jg.shape[0] * 0.5))
                if ch == "°":
                    cx -= em * 0.06
                px = int(round(cx))
                py = int(round(baseline_y + yt + dy))
                multiply_paste(
                    self.cur_page,
                    jg,
                    px,
                    py,
                    ink_factor=random.uniform(0.98, 1.10),
                )
                self._record_glyph_box(ch, px, py, jg)
                cx += adv * tight

            elif t in ("group", "accent", "stack", "operator"):
                cx += self._structure(nd, em, frac_depth, (cx, baseline_y))[0]

            elif t == "script":
                ck = extract_script_compound_key(nd)
                if ck:
                    cmp_hit = self.pool.get_compound_glyph(
                        ck, em,
                        has_sub=bool(nd.get("sub")),
                        has_sup=bool(nd.get("sup")),
                        advance_variant=True,
                    )
                    if cmp_hit is not None:
                        g, yt, adv, _, _ = cmp_hit
                        jg = jitter_glyph(g, scale_jitter=0.025, rot_deg=1.4)
                        multiply_paste(
                            self.cur_page,
                            jg,
                            int(round(cx)),
                            int(round(baseline_y + yt + random.uniform(-1.6, 1.6))),
                            ink_factor=random.uniform(0.98, 1.10),
                        )
                        cx += adv * tight
                        continue

                _, ba, bd = self.measure_ast([nd["base"]], em, is_script=is_script, frac_depth=frac_depth)
                cx = self.draw_ast([nd["base"]], cx, baseline_y, em, is_script=is_script, frac_depth=frac_depth)
                sx_end = cx
                sup_lift = max(em * 0.50, ba - em * 0.22)
                sub_drop = max(em * 0.20, bd * 0.85)
                if nd.get("sub"):
                    e1 = self.draw_ast(nd["sub"], cx - em * 0.03, baseline_y + sub_drop, em * 0.55, is_script=True, frac_depth=frac_depth)
                    sx_end = max(sx_end, e1)
                if nd.get("sup"):
                    e2 = self.draw_ast(nd["sup"], cx - em * 0.02, baseline_y - sup_lift, em * 0.54, is_script=True, frac_depth=frac_depth)
                    sx_end = max(sx_end, e2)
                cx = sx_end + em * 0.05

            elif t == "delim":
                bw, ba, bd = self.measure_ast(nd["body"], em, is_script=is_script, frac_depth=frac_depth)
                is_tall = (ba + bd) > em * 1.28
                ld, rd = nd.get("left", ""), nd.get("right", "")
                if not is_tall:
                    if ld:
                        cx = self.draw_ast([{"type": "char", "val": ld}], cx, baseline_y, em, is_script=is_script, frac_depth=frac_depth)
                    cx = self.draw_ast(nd["body"], cx, baseline_y, em, is_script=is_script, frac_depth=frac_depth)
                    if rd:
                        cx = self.draw_ast([{"type": "char", "val": rd}], cx, baseline_y, em, is_script=is_script, frac_depth=frac_depth)
                else:
                    top_y = baseline_y - ba - 4.0
                    bot_y = baseline_y + bd + 4.0
                    dw = em * 0.34
                    if ld:
                        draw_hand_delim(self.cur_page, ld, cx, top_y, bot_y, dw, thickness=stroke_th, dark=stroke_dark)
                        cx += dw + em * 0.02
                    cx = self.draw_ast(nd["body"], cx, baseline_y, em, is_script=is_script, frac_depth=frac_depth)
                    if rd:
                        draw_hand_delim(self.cur_page, rd, cx + em * 0.02, top_y, bot_y, dw, thickness=stroke_th, dark=stroke_dark)
                        cx += dw + em * 0.04

            elif t == "frac":
                f_em = em * (0.84 if frac_depth == 0 else 0.78)
                nw, na, ndesc = self.measure_ast(nd["num"], f_em, frac_depth=frac_depth + 1)
                dw, da, ddesc = self.measure_ast(nd["den"], f_em, frac_depth=frac_depth + 1)
                fw = max(nw, dw) + em * 0.30
                bar_y = baseline_y - em * 0.34
                num_base_y = bar_y - 10 - ndesc
                self.draw_ast(nd["num"], cx + (fw - nw) / 2.0, num_base_y, f_em, frac_depth=frac_depth + 1)
                draw_hand_hline(self.cur_page, cx + 4, cx + fw - 4, bar_y, thickness=math_width, dark=stroke_dark)
                den_base_y = bar_y + 10 + da
                self.draw_ast(nd["den"], cx + (fw - dw) / 2.0, den_base_y, f_em, frac_depth=frac_depth + 1)
                cx += fw + em * 0.14

            elif t == "sqrt":
                bw, ba, bd = self.measure_ast(nd["body"], em, frac_depth=frac_depth)
                rad_h = max(int(ba + bd + 14), int(em * 1.0))
                rad_w = int(em * 0.52)
                top_y = baseline_y - ba - 12
                if nd.get("index"):
                    iw = self.measure_ast(nd["index"], em*.46)[0]
                    self.draw_ast(nd["index"], cx, top_y + em*.19, em*.46)
                    cx += max(0., iw - em*.23)
                draw_hand_sqrt_hook(self.cur_page, int(round(cx)), top_y, rad_w, rad_h, thickness=math_width, dark=stroke_dark)
                draw_hand_hline(self.cur_page, cx + rad_w - 2, cx + rad_w + bw + 14, top_y + 2, thickness=math_width, dark=stroke_dark)
                self.draw_ast(nd["body"], cx + rad_w + 10, baseline_y, em, frac_depth=frac_depth)
                cx += rad_w + bw + 20

        return cx

    # ===================== 块级排版 API =====================
    def _ensure_space(self, needed_h: float) -> None:
        if self.cur_y + needed_h > self.content_bottom:
            self._new_page()

    def _tokenize_line(self, line: str) -> List[Tuple[str, Any]]:
        tokens: List[Tuple[str, Any]] = []
        for p in re.split(r"(\$[^$\n]+\$)", line):
            if not p:
                continue
            if p.startswith("$") and p.endswith("$") and len(p) >= 2:
                tokens.append(("math", parse_math_ast(p[1:-1])))
            else:
                for ch in p:
                    tokens.append(("char", ch))
        return tokens

    def add_spacer(self, height: float = 18.0) -> None:
        if self.cur_y > self.content_top + 10:
            self.cur_y += height

    def add_heading(self, text: str, level: int = 1) -> None:
        scale_map = {1: 1.20, 2: 1.08, 3: 1.02, 4: 1.00}
        em = self.em_body * scale_map.get(level, 1.0)
        pre_gap = {1: 30, 2: 24, 3: 18, 4: 12}.get(level, 14)
        if self.cur_y > self.content_top + 10:
            self.cur_y += pre_gap
        # 避免标题孤零零留在页底（预留至少 1 行正文高度）
        self._ensure_space(em * 1.6 + self.line_step)
        self.add_paragraph(text, em=em, first_indent=0.0, line_gap=em * 1.50, extra_after=10)

    def add_display_math(self, expr: str, em: Optional[float] = None) -> None:
        base_em = float(em if em is not None else self.em_body * 1.00)
        avail = float(self.margin_right - self.margin_left)

        # 先测单行宽度；若超出版心且存在顶层 \quad，先智能拆为多行并排公式
        full_ast = parse_math_ast(expr)
        w_full, _, _ = self.measure_ast(full_ast, base_em)
        if w_full > avail * 0.96:
            sub_exprs = split_display_math(expr)
        else:
            sub_exprs = [expr]

        for sub_e in sub_exprs:
            ast = parse_math_ast(sub_e)
            cur_em = base_em
            w, asc, desc = self.measure_ast(ast, cur_em)
            # 单行仍超宽时自动温和等比缩字号，绝不冲出纸面右边界
            if w > avail * 0.95 and w > 0:
                fit_scale = max(0.70, (avail * 0.94) / w)
                cur_em = base_em * fit_scale
                w, asc, desc = self.measure_ast(ast, cur_em)

            if w > avail - 24 or asc + desc + 34 > self.content_bottom - self.content_top:
                raise ValueError("独立公式超出版心，请分行书写")
            total_h = asc + desc + 34
            self._ensure_space(total_h)
            baseline_y = self.cur_y + asc + 10
            start_x = self.margin_left + max(12.0, (avail - w) / 2.0) + random.uniform(-12, 12)
            self.draw_ast(ast, start_x, baseline_y, cur_em)
            self.cur_y = baseline_y + desc + 24

    def add_paragraph(
        self,
        text: str,
        em: Optional[float] = None,
        first_indent: float = 2.0,
        line_gap: Optional[float] = None,
        extra_after: float = 12.0,
        prefix: str = "",
    ) -> None:
        em = float(em if em is not None else self.em_body)
        line_gap = float(line_gap if line_gap is not None else self.line_step)
        tokens = self._tokenize_line((prefix or "") + text)

        measured: List[Tuple[str, Any, float]] = []
        for kind, val in tokens:
            if kind == "char":
                w = (em * 0.34) if val == " " else float(self.pool.get_glyph(val, em, advance_variant=False)[2])
            else:
                w, _, _ = self.measure_ast(val, em)
                w += em * 0.06
            measured.append((kind, val, w))

        lines: List[Tuple[List[Tuple[str, Any, float]], float]] = []
        cur_line: List[Tuple[str, Any, float]] = []
        indent_px = first_indent * em
        cont_indent_px = (first_indent + 0.5) * em if prefix else 0.0
        cur_x = self.margin_left + indent_px
        greedy_limit = self.margin_right + self.greedy_over_px

        for idx_m, (kind, val, w) in enumerate(measured):
            if kind == "char" and val in NO_LINE_START and cur_line:
                cur_line.append((kind, val, w))
                cur_x += w
                continue

            rem_w = sum(x[2] for x in measured[idx_m : min(len(measured), idx_m + 3)])
            is_near_end = idx_m >= len(measured) - 2
            eff_right = (self.margin_right + 105.0) if (is_near_end and rem_w < em * 3.8) else greedy_limit

            if cur_x + w > eff_right and cur_line:
                carry = []
                while cur_line and cur_line[-1][0] == "char" and cur_line[-1][1] in NO_LINE_END:
                    carry.insert(0, cur_line.pop())
                lines.append((cur_line, indent_px if not lines else cont_indent_px))
                cur_line = carry + [(kind, val, w)]
                cur_x = self.margin_left + cont_indent_px + sum(x[2] for x in cur_line)
            else:
                cur_line.append((kind, val, w))
                cur_x += w

        if cur_line:
            lines.append((cur_line, indent_px if not lines else cont_indent_px))

        for line_idx, (line_tokens, ind) in enumerate(lines):
            max_asc, max_desc = em * 0.78, em * 0.28
            raw_line_w = sum(x[2] for x in line_tokens)
            for kind, val, _ in line_tokens:
                if kind == "math":
                    _, a, d = self.measure_ast(val, em)
                    max_asc = max(max_asc, a)
                    max_desc = max(max_desc, d)
            step_h = max(line_gap, max_asc + max_desc + 20)
            self._ensure_space(step_h)

            avail_w = (self.margin_right + 32.0) - (self.margin_left + ind)
            if raw_line_w > avail_w:
                squeeze = max(0.84, avail_w / raw_line_w)
            elif line_idx < len(lines) - 1 and raw_line_w > avail_w * 0.84:
                squeeze = min(1.04, (avail_w - 10.0) / raw_line_w)
            else:
                squeeze = 1.0

            base_y0 = self.cur_y + max_asc
            cx = self.margin_left + ind + random.uniform(-5.5, 5.5)
            wave_amp = random.uniform(2.0, 5.2)
            wave_phase = random.uniform(0, 2 * math.pi)
            line_tilt = random.uniform(-0.0032, 0.0032)

            for kind, val, w in line_tokens:
                progress = (cx - self.margin_left) / max(1.0, self.margin_right - self.margin_left)
                local_base_y = base_y0 + (cx - self.margin_left) * line_tilt + wave_amp * math.sin(math.pi * progress * 1.4 + wave_phase)
                if kind == "char":
                    if val == " ":
                        cx += w * squeeze
                        continue
                    g, yt, adv = self.pool.get_glyph(val, em, advance_variant=True)
                    jg = jitter_glyph(g, scale_jitter=0.036, rot_deg=2.0)
                    dy = random.uniform(-2.2, 2.2)
                    px = int(round(cx))
                    py = int(round(local_base_y + yt + dy))
                    multiply_paste(
                        self.cur_page,
                        jg,
                        px,
                        py,
                        ink_factor=random.uniform(0.98, 1.12),
                    )
                    self._record_glyph_box(val, px, py, jg)
                    cx += adv * squeeze * random.uniform(0.96, 1.04)
                else:
                    m_em = em * max(0.88, min(1.0, squeeze + 0.03))
                    if cx + self.measure_ast(val, m_em)[0] >= self.page_w:
                        raise ValueError("行内公式超出纸面，请改为分行公式")
                    cx = self.draw_ast(val, cx, local_base_y, m_em)
                    cx += em * 0.06 * squeeze
            self.cur_y += step_h

        self.cur_y += extra_after

    def add_image(
        self,
        img_path: Path,
        width_ratio: Optional[float] = None,
        is_table: bool = False,
        pad_y: int = 24,
    ) -> None:
        """
        嵌入 300 DPI 高清曲线图或中文三线表 PNG：
        自动裁多余白边 -> 合理限制宽高（允许每页舒适排入 2 张图）-> Multiply 正片叠底自然融入纸面。
        """
        im_bgr = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if im_bgr is None:
            print(f"[Engine] 警告：无法读取嵌入图像 {img_path}")
            return
        im_rgb = _trim_image_whitespace(cv2.cvtColor(im_bgr, cv2.COLOR_BGR2RGB), pad=10)

        content_w = self.margin_right - self.margin_left
        content_h = self.content_bottom - self.content_top
        w_ratio = width_ratio if width_ratio is not None else (0.94 if is_table else 0.86)

        target_w = int(content_w * w_ratio)
        scale = target_w / max(im_rgb.shape[1], 1)
        target_h = int(round(im_rgb.shape[0] * scale))

        # 控制单图最大高度不超过版心高度的 46%（三线表可略高至 52%），避免巨图独占整页造成空白浪费
        max_h = int(content_h * (0.52 if is_table else 0.45))
        if target_h > max_h:
            scale = max_h / max(im_rgb.shape[0], 1)
            target_h = max_h
            target_w = int(round(im_rgb.shape[1] * scale))

        self._ensure_space(target_h + pad_y * 2)
        resized = cv2.resize(im_rgb, (target_w, target_h), interpolation=cv2.INTER_AREA)
        x0 = self.margin_left + (content_w - target_w) // 2
        y0 = int(round(self.cur_y + pad_y))
        multiply_paste_rgb(self.cur_page, resized, x0, y0)
        self.cur_y = y0 + target_h + pad_y

    def render_blocks(self, blocks: Sequence[DocBlock]) -> None:
        for b in blocks:
            if b.kind == "heading":
                self.add_heading(b.text, level=b.level)
            elif b.kind == "paragraph":
                self.add_paragraph(b.text, first_indent=b.indent, prefix=b.prefix)
            elif b.kind == "math":
                self.add_display_math(b.text)
            elif b.kind == "image" and b.image_path is not None:
                self.add_image(b.image_path, is_table=bool(b.extra.get("is_table", False)))
            elif b.kind == "spacer":
                self.add_spacer(float(b.extra.get("height", 18.0)))

    def save(
        self,
        out_pdf_path: Path,
        preview_dir: Optional[Path] = None,
        dpi: float = 220.0,
        jpeg_quality: int = 86,
        max_pdf_mb: float = 20.0,
        overwrite_pdf: bool = True,
    ) -> Dict[str, Any]:
        from hwlab.render.pdf_export import write_image_pdf

        out_pdf_path = Path(out_pdf_path)
        pil_pages = [Image.fromarray(p) for p in self.pages]
        # Keep dpi as a caller-compatible argument. A4 fixes the physical size
        # and the original canvas pixels determine the initial image density.
        pdf_info = write_image_pdf(pil_pages, out_pdf_path, int(jpeg_quality), max_pdf_mb, overwrite=overwrite_pdf)

        preview_paths: List[str] = []
        layout_boxes_path: Optional[str] = None
        if preview_dir is not None:
            preview_dir = Path(preview_dir)
            preview_dir.mkdir(parents=True, exist_ok=True)
            tasks_save = [(preview_dir / f"page_{idx:02d}.png", im) for idx, im in enumerate(pil_pages, 1)]

            def save_page(pair):
                path, image = pair
                with path.open("xb") as stream:
                    image.save(stream, format="PNG", compress_level=4)

            if len(tasks_save) > 1:
                workers = min(len(tasks_save), max(2, min(6, os.cpu_count() or 4)))
                with ThreadPoolExecutor(max_workers=workers) as ex:
                    list(ex.map(save_page, tasks_save))
            else:
                for pair in tasks_save:
                    save_page(pair)
            preview_paths = [str(p) for p, _ in tasks_save]
            lb_path = preview_dir / "layout_boxes.json"
            lb_payload = {
                "page_size": [int(self.page_w), int(self.page_h)],
                "pages_count": len(pil_pages),
                "paper": self.paper_cfg.name,
                "pages": self.page_boxes,
            }
            with lb_path.open("x", encoding="utf-8") as stream:
                json.dump(lb_payload, stream, ensure_ascii=False)
            layout_boxes_path = str(lb_path)

        size_mb = round(out_pdf_path.stat().st_size / (1024 * 1024), 2)
        print(f"[Engine] 已导出 {len(pil_pages)} 页手写 PDF: {out_pdf_path} ({size_mb:.2f} MB)")
        return {
            "pdf_path": str(out_pdf_path),
            "pages": len(pil_pages),
            "size_mb": size_mb,
            "preview_paths": preview_paths,
            "layout_boxes_path": layout_boxes_path,
            **pdf_info,
        }
