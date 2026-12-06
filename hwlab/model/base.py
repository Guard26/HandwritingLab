"""可插拔笔迹生成后端抽象基类（同时支持本地 GPU 推理与 Phase 3 远程 API 扩展）。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Optional, Sequence

from PIL import Image


class FontGeneratorBackend(ABC):
    """笔迹补字后端统一契约。"""

    @abstractmethod
    def is_ready(self) -> bool:
        """检查权重与硬件环境是否就绪。"""

    @abstractmethod
    def generate_batch(
        self,
        chars: Sequence[str],
        style_image_paths: Sequence[Path],
        seed: int = 1000,
        variant_seeds: Optional[Sequence[Optional[int]]] = None,
        guidance_scale: Optional[float] = None,
        warp_strength: float = 1.0,
    ) -> List[Image.Image]:
        """批量生成指定字符的手写 PIL 灰度/RGB 图像列表。"""

    def close(self) -> None:
        """可选释放显存或网络连接。"""
        return None
