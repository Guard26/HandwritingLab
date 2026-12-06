"""科学公式 AST、Markdown 解析、纸张模板与多页手写流式排版引擎。"""

from .engine import HandwrittenReportEngine, collect_document_chars
from .markdown_parser import DocBlock, parse_markdown
from .math_ast import collect_chars_from_ast, parse_math_ast, split_display_math
from .paper import PaperCanvas

__all__ = [
    "DocBlock",
    "parse_markdown",
    "parse_math_ast",
    "collect_chars_from_ast",
    "split_display_math",
    "PaperCanvas",
    "HandwrittenReportEngine",
    "collect_document_chars",
]
