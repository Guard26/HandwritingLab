"""采字字符集定义与动态高频带角标变量提取器。"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


# 标准 5 页 250 格快速体验字表（150 汉字 + 100 双变体数字/字母/希腊符号/标点）
# 严格保持与既有 filled_sheets/sheet_01~05 的逐格对应关系
PRESET_150_SHEETS: List[Dict[str, object]] = [
    {
        "id": "sheet_01",
        "filename": "sheet_01_基础高频汉字50.png",
        "title": "个人手写采集表 1/5：基础高频汉字与核心结构（50字）",
        "subtitle": "OneNote 使用方法：插入图片 -> 右键「将图片设为背景」-> 用纯黑色细笔在白色米字格内自然书写（勿压蓝框）",
        "chars": list("永的一是不了在有人这中大为上个我以要时来用们生到作地于出就分对成会可主发动同工也能下过说产种面而方后"),
    },
    {
        "id": "sheet_02",
        "filename": "sheet_02_物理实验汉字50.png",
        "title": "个人手写采集表 2/5：物理实验高频汉字与复杂偏旁（50字）",
        "subtitle": "保持与第 1 页一致的日常工整写字速度和笔粗；每个字尽量居中写在下方白色米字格内",
        "chars": list("实验报告目原理仪器数据处结果误差析讨论思考电路阻容感频率谐振相位暂态稳压流温度功光线图表测量计算曲拟"),
    },
    {
        "id": "sheet_03",
        "filename": "sheet_03_补充常用汉字50.png",
        "title": "个人手写采集表 3/5：常用衔接词与补充偏旁汉字（50字）",
        "subtitle": "写完前 3 页即可集齐 150 个核心汉字，用于驱动 FontDiffuser 个人风格微调",
        "chars": list("合值偏较高低增减变化随关系显著影响改进步长均方根绝标称约导致应当得见如示其与及或但因所由此经验证明齐"),
    },
    {
        "id": "sheet_04",
        "filename": "sheet_04_数字双变体与物理符号50.png",
        "title": "个人手写采集表 4/5：数字双变体 + 核心物理字母与希腊符号（50格）",
        "subtitle": "0-9 安排写 2 遍不同微变体防重复；以下符号 100% 亲笔直出，确保实验数值零错字",
        "chars": [
            "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
            "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
            "U", "I", "R", "C", "L", "f", "t", "T", "Q", "K",
            "P", "V", "A", "H", "m", "α", "β", "Δ", "θ", "λ",
            "μ", "π", "τ", "φ", "ω", "Ω", "±", "×", "≈", "√",
        ],
    },
    {
        "id": "sheet_05",
        "filename": "sheet_05_英文字母与常用标点50.png",
        "title": "个人手写采集表 5/5：补充英文字母、单位与算式标点（50格，推荐写）",
        "subtitle": "覆盖常用英文字母与括号/等号/标点；写完后导出完整图片（保留四角品红靶标）放进 local/filled_sheets",
        "chars": [
            "a", "b", "c", "d", "e", "g", "h", "i", "k", "l",
            "n", "o", "p", "r", "s", "u", "v", "w", "x", "y",
            "z", "B", "D", "E", "F", "G", "M", "N", "S", "W",
            "X", "Z", "=", "+", "-", "/", "(", ")", "[", "]",
            ".", ",", ":", ";", "%", "°", "→", "∠", "÷", "≤",
        ],
    },
]


_SIMPLE_MACRO_MAP = {
    "\\pi": "π",
    "\\tau": "τ",
    "\\varphi": "φ",
    "\\phi": "φ",
    "\\omega": "ω",
    "\\Omega": "Ω",
    "\\Delta": "Δ",
    "\\mu": "μ",
    "\\alpha": "α",
    "\\beta": "β",
    "\\theta": "θ",
    "\\lambda": "λ",
    "\\max": "max",
    "\\min": "min",
}


@dataclass(frozen=True)
class CompoundSpec:
    """带角标组合变量描述（供动态采字表渲染与 GlyphPool 整块直出共享）。"""
    key: str       # 规范化检索键，如 "f_{c0}" / "U_R" / "R^{2}" / "τ_{RC}"
    base: str      # 基础符号，如 "f", "U", "τ"
    sub: str = ""  # 下标纯文本，如 "c0", "R", "max"
    sup: str = ""  # 上标纯文本，如 "2"
    count: int = 1 # 在输入文档中出现的频次


def _clean_script_text(raw: str) -> str:
    """把 LaTeX 角标内部字符串规整为纯显示文本（如 \\text{RC} -> RC, \\varphi -> φ）。"""
    s = raw.strip()
    # 剥离 \text{...} / \mathrm{...} / \mathbf{...}
    s = re.sub(r"\\(?:text|mathrm|mathbf)\{([^{}]+)\}", r"\1", s)
    for k, v in _SIMPLE_MACRO_MAP.items():
        s = s.replace(k, v)
    s = s.replace("\\,", "").replace("\\;", "").replace(" ", "")
    return s


def canonical_compound_key(base: str, sub: str = "", sup: str = "") -> str:
    """生成跨模块一致的带角标复合符号键（例如 f_{c0}, U_{max}, R^{2}）。"""
    key = base
    if sub:
        key += f"_{{{sub}}}"
    if sup:
        key += f"^{{{sup}}}"
    return key


def extract_frequent_compounds_from_md(
    md_text: str,
    top_k: int = 25,
    min_count: int = 1,
    max_script_len: int = 6,
) -> List[CompoundSpec]:
    """
    自动扫描 Markdown 报告中的所有 $...$ / $$...$$ 数学公式，
    提取出现频率最高的简洁带角标物理变量（如 f_{c0}, U_R, U_{max}, R^2, τ_0），
    用于动态生成「半页/一页带角标补充采字表」，彻底解决组合角标硬拼不协调问题！
    """
    # 提取块级与行内公式内容
    math_blocks = re.findall(r"\$\$(.+?)\$\$|\$([^$\n]+)\$", md_text, flags=re.DOTALL)
    exprs = [a or b for a, b in math_blocks]

    # 匹配：单字母或希腊宏 + 紧跟的下标/上标（不支持括号/分式整块，也不把 10^{-2} 或 45^\circ 算入变量）
    base_pat = r"(?:\\(?:tau|varphi|phi|omega|Omega|Delta|mu|alpha|beta|theta|lambda|pi)|[A-Za-z])"
    grp_pat = r"(?:\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}|\\[A-Za-z]+|[A-Za-z0-9])"
    pattern = re.compile(
        rf"(?<![A-Za-z\\])({base_pat})"
        rf"(?:_({grp_pat}))?"
        rf"(?:\^({grp_pat}))?"
    )

    counter: Counter[Tuple[str, str, str]] = Counter()
    for expr in exprs:
        for m in pattern.finditer(expr):
            raw_base, raw_sub, raw_sup = m.group(1), m.group(2), m.group(3)
            if not raw_sub and not raw_sup:
                continue
            base = _SIMPLE_MACRO_MAP.get(raw_base, raw_base)
            sub = _clean_script_text(raw_sub[1:-1] if raw_sub and raw_sub.startswith("{") else (raw_sub or ""))
            sup = _clean_script_text(raw_sup[1:-1] if raw_sup and raw_sup.startswith("{") else (raw_sup or ""))

            # 跳过纯度号、负指数或含复杂运算/超长角标
            if sup in ("°", "\\circ") or not (sub or sup):
                continue
            if any(bad in (sub + sup) for bad in ("\\", "/", "+", "-", "=", "(", ")", "×")):
                continue
            if len(sub) > max_script_len or len(sup) > 3:
                continue
            counter[(base, sub, sup)] += 1

    specs: List[CompoundSpec] = []
    for (base, sub, sup), cnt in counter.most_common():
        if cnt < min_count:
            continue
        specs.append(
            CompoundSpec(
                key=canonical_compound_key(base, sub, sup),
                base=base,
                sub=sub,
                sup=sup,
                count=cnt,
            )
        )
        if len(specs) >= top_k:
            break
    return specs
