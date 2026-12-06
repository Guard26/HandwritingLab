"""
手写纸张底图加载器与可编程稿纸生成器 (PaperCanvas)。
彻底解除对单一院校纸张像素坐标的硬编码依赖：
- 支持加载自定义扫描报告纸底图（如 configs/papers/nju_physics.yaml）；
- 支持零素材动态生成高分辨率空白/横线 A4 稿纸（configs/papers/blank_a4.yaml）。
"""

from __future__ import annotations

import cv2
import numpy as np

from hwlab.config import PaperConfig


class PaperCanvas:
    """纸张配置与空白页画布生成器。"""

    def __init__(self, cfg: PaperConfig):
        self.cfg = cfg
        self._template_rgb = self._load_or_build_template()
        self.page_h, self.page_w = self._template_rgb.shape[:2]

    def _load_or_build_template(self) -> np.ndarray:
        if self.cfg.background_image is not None and self.cfg.background_image.exists():
            bgr = cv2.imdecode(
                np.fromfile(str(self.cfg.background_image), dtype=np.uint8),
                cv2.IMREAD_COLOR,
            )
            if bgr is not None:
                return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        # 动态生成淡暖白 A4 稿纸（无底图或开源用户开箱即用）
        w, h = self.cfg.page_size
        canvas = np.empty((h, w, 3), dtype=np.uint8)
        canvas[:, :, 0] = self.cfg.paper_tint[0]
        canvas[:, :, 1] = self.cfg.paper_tint[1]
        canvas[:, :, 2] = self.cfg.paper_tint[2]

        lay = self.cfg.layout
        if self.cfg.ruled_lines:
            # 顶部页眉分隔双线
            header_line_y = max(120, lay.content_top - 48)
            cv2.line(canvas, (lay.margin_left, header_line_y), (lay.margin_right, header_line_y), (175, 190, 210), 2)
            cv2.line(canvas, (lay.margin_left, header_line_y + 6), (lay.margin_right, header_line_y + 6), (205, 216, 230), 1)
            # 正文淡灰横线
            y = float(lay.content_top + lay.em_body * 0.92)
            while y < lay.content_bottom:
                yi = int(round(y))
                cv2.line(canvas, (lay.margin_left, yi), (lay.margin_right, yi), self.cfg.ruled_color, 2)
                y += lay.line_step
        return canvas

    def new_page_rgb(self) -> np.ndarray:
        return self._template_rgb.copy()
