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


def parse_math_ast(expr: str) -> List[Dict[str, Any]]:
    """将 LaTeX 数学表达式解析为结构化 AST 节点列表。"""
    nodes: List[Dict[str, Any]] = []
    i = 0
    n = len(expr)

    while i < n:
        ch = expr[i]
        if ch == " ":
            i += 1
            continue

        if ch == "\\":
            cmd, i = _read_command(expr, i)
            if cmd in ("\\frac", "\\dfrac", "\\tfrac"):
                num, i = read_brace_group(expr, i)
                den, i = read_brace_group(expr, i)
                nodes.append({"type": "frac", "num": parse_math_ast(num), "den": parse_math_ast(den)})
            elif cmd == "\\sqrt":
                # 兼容可选方括号如 \sqrt[3]{x}
                while i < n and expr[i] == " ":
                    i += 1
                if i < n and expr[i] == "[":
                    end_b = expr.find("]", i)
                    if end_b != -1:
                        i = end_b + 1
                body, i = read_brace_group(expr, i)
                nodes.append({"type": "sqrt", "body": parse_math_ast(body)})
            elif cmd == "\\left":
                ldelim, i = _read_delim_token(expr, i)
                inner, rdelim, i = _find_matching_right(expr, i)
                nodes.append({
                    "type": "delim",
                    "left": "" if ldelim == "." else ldelim,
                    "right": "" if rdelim == "." else rdelim,
                    "body": parse_math_ast(inner),
                })
            elif cmd == "\\right":
                _, i = _read_delim_token(expr, i)
            elif cmd in ("\\text", "\\mathrm", "\\mathbf", "\\operatorname"):
                body, i = read_brace_group(expr, i)
                for c in body:
                    nodes.append({"type": "char", "val": c})
            elif cmd == "\\%":
                nodes.append({"type": "char", "val": "%"})
            elif cmd in LATEX_MACROS:
                for c in LATEX_MACROS[cmd]:
                    nodes.append({"type": "char", "val": c})
            else:
                # 忽略未知格式命令，不崩溃
                pass
            continue

        if ch in ("_", "^"):
            kind = "sub" if ch == "_" else "sup"
            grp, i = read_brace_group(expr, i + 1)
            # ^\circ / ^{\circ} 本身已是右上角度号，严禁再套一层 sup
            if kind == "sup" and grp.strip() in ("\\circ", "°"):
                nodes.append({"type": "char", "val": "°"})
                continue
            sub_ast = parse_math_ast(grp)
            if nodes and nodes[-1]["type"] != "script":
                base = nodes.pop()
                nodes.append({
                    "type": "script",
                    "base": base,
                    "sub": sub_ast if kind == "sub" else None,
                    "sup": sub_ast if kind == "sup" else None,
                })
            elif nodes and nodes[-1]["type"] == "script":
                nodes[-1][kind] = sub_ast
            else:
                nodes.append({
                    "type": "script",
                    "base": {"type": "char", "val": " "},
                    "sub": sub_ast if kind == "sub" else None,
                    "sup": sub_ast if kind == "sup" else None,
                })
            continue

        if ch in ("{", "}"):
            i += 1
            continue

        nodes.append({"type": "char", "val": ch})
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
        elif t == "sqrt":
            chars.extend(collect_chars_from_ast(nd["body"]))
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
