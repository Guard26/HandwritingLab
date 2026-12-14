r"""
轻量 LaTeX 科学公式 AST 解析器。
核心特性：
1. 支持 \frac/\dfrac/\tfrac、\sqrt、嵌套上下标、\text/\mathrm/\mathbf、完整物理/希腊宏；
2. 支持 \left( ... \right) / \left[ ... \right] 弹性自适应高度括号，并允许在右括号外挂上标（如 \left(\frac{a}{b}\right)^2）；
3. `^\circ` / `^{\circ}` 直接转为独立右上角度号 `°`，杜绝双重缩小；
4. `\cdot` 映射为中轴乘点 `·`，`\sim` 映射为 `~`，`\in` 映射为 `∈`；
5. 提供 `split_display_math` 供超宽并排独立公式按顶层 `\quad` 优雅自动折行；
6. 提供 `extract_script_compound_key` 供 GlyphPool 查询用户亲笔整块手写的带角标变量。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from hwlab.data.charsets import canonical_compound_key

LATEX_MACROS: Dict[str, str] = {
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
    "\\Sigma": "Σ",
    "\\sigma": "σ",
    "\\gamma": "γ",
    "\\rho": "ρ",
    "\\pm": "±",
    "\\times": "×",
    "\\approx": "≈",
    "\\leq": "≤",
    "\\le": "≤",
    "\\geq": "≥",
    "\\ge": "≥",
    "\\neq": "≠",
    "\\ne": "≠",
    "\\sim": "~",
    "\\in": "∈",
    "\\div": "÷",
    "\\to": "→",
    "\\rightarrow": "→",
    "\\circ": "°",
    "\\cdot": "·",
    "\\angle": "∠",
    "\\ldots": "...",
    "\\dots": "...",
    "\\,": " ",
    "\\;": " ",
    "\\:": " ",
    "\\quad": "  ",
    "\\qquad": "   ",
    "\\!": "",
    "\\max": "max",
    "\\min": "min",
    "\\ln": "ln",
    "\\lg": "lg",
    "\\log": "log",
    "\\sin": "sin",
    "\\cos": "cos",
    "\\tan": "tan",
    "\\arctan": "arctan",
    "\\arcsin": "arcsin",
    "\\arccos": "arccos",
    "\\exp": "exp",
}


def read_brace_group(s: str, pos: int) -> Tuple[str, int]:
    """读取 {...} 内的完整内容（支持嵌套花括号与无括号单 \\命令）。"""
    n = len(s)
    while pos < n and s[pos] == " ":
        pos += 1
    if pos >= n:
        return "", pos
    if s[pos] != "{":
        if s[pos] == "\\":
            j = pos + 1
            if j < n and not s[j].isalpha():
                return s[pos : j + 1], j + 1
            while j < n and s[j].isalpha():
                j += 1
            return s[pos:j], j
        return s[pos], pos + 1

    depth = 0
    start = pos + 1
    i = pos
    while i < n:
        if s[i] == "{":
            depth += 1
        elif s[i] == "}":
            depth -= 1
            if depth == 0:
                return s[start:i], i + 1
        i += 1
    return s[start:], n


def _read_command(s: str, pos: int) -> Tuple[str, int]:
    n = len(s)
    j = pos + 1
    if j < n and not s[j].isalpha():
        return s[pos : j + 1], j + 1
    while j < n and s[j].isalpha():
        j += 1
    return s[pos:j], j


def _read_delim_token(s: str, pos: int) -> Tuple[str, int]:
    n = len(s)
    while pos < n and s[pos] == " ":
        pos += 1
    if pos >= n:
        return "", pos
    if s[pos] == "\\":
        cmd, nxt = _read_command(s, pos)
        if cmd == r"\|":
            raise ValueError("暂不支持双竖线定界符")
        if cmd in ("\\{", "\\}", "\\|", "\\langle", "\\rangle"):
            return cmd[-1] if len(cmd) == 2 else ("<" if "l" in cmd else ">"), nxt
        return "", nxt
    return s[pos], pos + 1


def _find_matching_right(expr: str, start_pos: int) -> Tuple[str, str, int]:
    """从 \\left<delim> 之后向后扫描，找到与之配对的 \\right<delim>。"""
    n = len(expr)
    depth = 1
    i = start_pos
    while i < n:
        if expr[i] == "\\":
            cmd, nxt = _read_command(expr, i)
            if cmd == "\\left":
                _, nxt2 = _read_delim_token(expr, nxt)
                depth += 1
                i = nxt2
                continue
            if cmd == "\\right":
                rdelim, nxt2 = _read_delim_token(expr, nxt)
                depth -= 1
                if depth == 0:
                    return expr[start_pos:i], rdelim, nxt2
                i = nxt2
                continue
            i = nxt
        else:
            i += 1
    return expr[start_pos:], "", n


_SYMBOLS = {
    "hbar": "ℏ", "partial": "∂", "nabla": "∇", "infty": "∞", "propto": "∝",
    "parallel": "∥", "perp": "⊥", "mp": "∓", "equiv": "≡", "rightarrow": "→",
    "leftarrow": "←", "leftrightarrow": "↔", "cdots": "⋯", "ell": "ℓ",
    "gg": "≫", "ll": "≪", "simeq": "≃", "cong": "≅", "triangleq": "≜", "ast": "∗",
    "varepsilon": "ε", "epsilon": "ϵ", "phi": "ϕ", "varphi": "φ", "vartheta": "ϑ",
    "varrho": "ϱ", "varsigma": "ς", "varpi": "ϖ", "varkappa": "ϰ", "prime": "′",
    "angstrom": "Å", "cdotp": "·", "ldotp": ".", "degree": "°", "pm": "±",
}
for _name, _glyph in zip(
    "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon phi chi psi omega".split(),
    "αβγδεζηθικλμνξοπρστυφχψω",
):
    _SYMBOLS.setdefault(_name, _glyph)
    _SYMBOLS[_name.title()] = _glyph.upper()
LATEX_MACROS.update({"\\" + key: value for key, value in _SYMBOLS.items()})
ACCENTS = {"bar", "overline", "vec", "hat", "widehat", "tilde", "widetilde", "dot", "ddot", "dddot"}
OPERATORS = {"sum": "∑", "prod": "∏", "int": "∫", "oint": "∮", "iint": "∬"}


def parse_math_ast(expr: str, style="italic", depth=0) -> List[Dict[str, Any]]:
    """Preserve groups and reject unsupported notation before committing a report."""
    if depth > 48 or len(expr) > 12000:
        raise ValueError("公式过长或嵌套过深，请拆分")
    nodes = []
    i = 0

    def group(allow_empty=False):
        nonlocal i
        while i < len(expr) and expr[i].isspace():
            i += 1
        start = i
        value, i = read_brace_group(expr, i)
        if start < len(expr) and expr[start] == "{" and i != start + len(value) + 2:
            raise ValueError("公式缺少右花括号")
        if not value.strip() and not allow_empty:
            raise ValueError("公式缺少参数")
        return value

    def parse(value, face=style):
        return parse_math_ast(value, face, depth+1)

    def char(value, face=style):
        return {"type": "char", "val": value, "style": face}

    while i < len(expr):
        ch = expr[i]
        if ch.isspace():
            i += 1
            continue
        if ch == "\\":
            cmd, i = _read_command(expr, i)
            name = cmd[1:]
            if name in ("frac", "dfrac", "tfrac"):
                nodes.append({"type": "frac", "num": parse(group()), "den": parse(group())})
            elif name == "sqrt":
                while i < len(expr) and expr[i].isspace():
                    i += 1
                index = []
                if expr[i:i+1] == "[":
                    end = expr.find("]", i)
                    if end < 0 or not expr[i+1:end].strip():
                        raise ValueError("根指数不完整")
                    index = parse(expr[i+1:end])
                    i = end + 1
                nodes.append({"type": "sqrt", "body": parse(group()), "index": index})
            elif name == "left":
                left, i = _read_delim_token(expr, i)
                inner, right, i = _find_matching_right(expr, i)
                if left not in ("(", "[", "|", ".") or right not in (")", "]", "|", "."):
                    raise ValueError("括号不完整或暂不支持此伸展定界符")
                nodes.append({"type": "delim", "left": left.strip("."), "right": right.strip("."), "body": parse(inner)})
            elif name in ACCENTS:
                nodes.append({"type": "accent", "mark": name, "body": parse(group())})
            elif name in ("overset", "stackrel"):
                top, body = parse(group()), parse(group())
                nodes.append({"type": "stack", "body": body, "sup": top})
            elif name in OPERATORS:
                nodes.append({"type": "operator", "val": OPERATORS[name], "limits": name in ("sum", "prod")})
            elif name in ("limits", "nolimits") and nodes and nodes[-1]["type"] == "operator":
                nodes[-1]["limits"] = name == "limits"
            elif name in ("text", "mathrm", "mathbf", "operatorname", "mathit", "mathsf"):
                raw = group()
                face = "italic" if name == "mathit" else "bold" if name == "mathbf" else "upright"
                if name == "text" and not any(c in raw for c in "\\{}"):
                    body = [char(c, face) for c in raw]
                else:
                    body = parse(raw, face)
                nodes.append({"type": "group", "body": body})
            elif name in ("%", "_", "{", "}", " ", "#", "&", "$"):
                nodes.append(char(name))
            elif cmd in LATEX_MACROS:
                nodes.extend(char(c, "upright" if len(LATEX_MACROS[cmd]) > 1 else style) for c in LATEX_MACROS[cmd])
            else:
                raise ValueError(f"手写暂不支持 {cmd}（公式第 {i-len(cmd)+1} 列），请改写")
        elif ch in "_^":
            i += 1
            kind = "sub" if ch == "_" else "sup"
            token = expr[i:].lstrip()
            if len(token) > 1 and token[0] in "+-0123456789" and token[1].isdigit():
                raise ValueError("多位或带符号角标须用花括号，如 10^{-3}")
            raw = group()
            if kind == "sup" and raw.strip() in ("\\circ", "°"):
                if (nodes and nodes[-1].get("sup")) or expr[i:].lstrip().startswith(("_", "^")):
                    raise ValueError("度号不能与重复上标或后置下标组合")
                nodes.append(char("°"))
                continue
            if not nodes:
                nodes.append({"type": "group", "body": []})
            if nodes[-1]["type"] not in ("script", "operator"):
                nodes.append({"type": "script", "base": nodes.pop(), "sub": None, "sup": None})
            if nodes[-1].get(kind):
                raise ValueError("重复的上标或下标，请用花括号分组")
            nodes[-1][kind] = parse(raw)
        elif ch == "{":
            nodes.append({"type": "group", "body": parse(group(True))})
        elif ch in "}&$#":
            raise ValueError(f"公式第 {i+1} 列出现未转义的 {ch}")
        else:
            nodes.append(char(ch))
            i += 1
    return nodes


def split_display_math(expr: str) -> List[str]:
    """
    在顶层（花括号深度=0 且不在 \\left...\\right 内部）查找 \\quad / \\qquad 分隔点，
    供超宽并排独立公式（如 `f_1 = ..., \\quad f_2 = ...`）优雅拆行。
    """
    parts: List[str] = []
    cur: List[str] = []
    brace_depth = 0
    left_depth = 0
    i = 0
    n = len(expr)

    while i < n:
        ch = expr[i]
        if ch == "{":
            brace_depth += 1
            cur.append(ch)
            i += 1
        elif ch == "}":
            brace_depth = max(0, brace_depth - 1)
            cur.append(ch)
            i += 1
        elif ch == "\\":
            cmd, nxt = _read_command(expr, i)
            if cmd == "\\left":
                left_depth += 1
                cur.append(expr[i:nxt])
            elif cmd == "\\right":
                left_depth = max(0, left_depth - 1)
                cur.append(expr[i:nxt])
            elif cmd in ("\\quad", "\\qquad") and brace_depth == 0 and left_depth == 0:
                seg = "".join(cur).strip()
                if seg:
                    parts.append(seg)
                cur = []
            else:
                cur.append(expr[i:nxt])
            i = nxt
        else:
            cur.append(ch)
            i += 1

    tail = "".join(cur).strip()
    if tail:
        parts.append(tail)
    return parts if parts else [expr]


def _ast_to_plain_text(nodes: Optional[List[Dict[str, Any]]]) -> Optional[str]:
    if not nodes:
        return ""
    chars: List[str] = []
    for nd in nodes:
        if nd["type"] != "char":
            return None
        if nd["val"] != " ":
            chars.append(nd["val"])
    return "".join(chars)


def extract_script_compound_key(script_node: Dict[str, Any]) -> Optional[str]:
    """若 script 节点是简洁单基字符 + 纯字符角标（如 f_{c0}, U_R, R^2），返回规范复合键。"""
    base = script_node.get("base")
    if not base or base.get("type") != "char":
        return None
    base_ch = base.get("val", "")
    if not base_ch or base_ch == " ":
        return None
    sub_txt = _ast_to_plain_text(script_node.get("sub"))
    sup_txt = _ast_to_plain_text(script_node.get("sup"))
    if sub_txt is None or sup_txt is None:
        return None
    if not (sub_txt or sup_txt):
        return None
    return canonical_compound_key(base_ch, sub_txt, sup_txt)


def collect_chars_from_ast(nodes: List[Dict[str, Any]]) -> List[str]:
    chars: List[str] = []
    for nd in nodes:
        t = nd["type"]
        if t == "char":
            chars.append(nd["val"])
        elif t == "frac":
            chars.extend(collect_chars_from_ast(nd["num"]))
            chars.extend(collect_chars_from_ast(nd["den"]))
        elif t in ("group", "accent", "stack", "operator", "sqrt"):
            if t == "operator":
                chars.append(nd["val"])
            for k in ("index", "sub", "sup"):
                if nd.get(k):
                    chars.extend(collect_chars_from_ast(nd[k]))
            chars.extend(collect_chars_from_ast(nd.get("body", [])))
        elif t == "delim":
            if nd.get("left"):
                chars.append(nd["left"])
            if nd.get("right"):
                chars.append(nd["right"])
            chars.extend(collect_chars_from_ast(nd["body"]))
        elif t == "script":
            chars.extend(collect_chars_from_ast([nd["base"]]))
            if nd.get("sub"):
                chars.extend(collect_chars_from_ast(nd["sub"]))
            if nd.get("sup"):
                chars.extend(collect_chars_from_ast(nd["sup"]))
    return chars


def math_diagnostics(text: str) -> list[dict]:
    """Report unsupported expressions with source lines, even before rendering."""
    import re
    problems = []
    pending = None
    parts = []

    def check(expr, line):
        try:
            if not parse_math_ast(expr):
                raise ValueError("公式为空")
        except (ValueError, RecursionError) as error:
            problems.append({"line": line, "expression": expr, "message": str(error)})

    for line, raw in enumerate(text.splitlines(), 1):
        s = raw.strip()
        if pending is not None:
            if s.endswith("$$"):
                check(" ".join(parts+[s[:-2]]), pending)
                pending = None
            else:
                parts.append(s)
        elif s.startswith("$$"):
            if len(s) > 3 and s.endswith("$$"):
                check(s[2:-2], line)
            else:
                pending, parts = line, [s[2:]]
        elif (r"\[" in s or r"\(" in s) or "$$" in s or s.count("$") % 2:
            problems.append({"line": line, "message": "请用配对的 $…$ 或独立行 $$…$$ 标注公式"})
        elif re.match(r"^\|?\s*:?-{3,}:?\s*\|", s):
            problems.append({"line": line, "message": "手写暂不支持管道表格，请使用三线表图片"})
        else:
            for expr in re.findall(r"\$([^$]+)\$", s):
                check(expr, line)
    if pending:
        problems.append({"line": pending, "message": "缺少结束 $$"})
    return problems


def checked_source(text):
    problems = math_diagnostics(text)
    if problems:
        raise ValueError("；".join(f"第 {p['line']} 行：{p['message']}" for p in problems))
    return text
