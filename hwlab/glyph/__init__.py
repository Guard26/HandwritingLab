"""字形度量初始化、统一物理笔宽校准与多变体两级缓存池。"""

from .normalizer import (
    classify_char,
    enhance_ink,
    is_cjk,
    normalize_compound_metrics,
    normalize_glyph_metrics,
)
from .pool import GlyphPool

__all__ = [
    "is_cjk",
    "classify_char",
    "enhance_ink",
    "normalize_glyph_metrics",
    "normalize_compound_metrics",
    "GlyphPool",
]
