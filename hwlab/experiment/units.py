"""
轻量纯 Python 物理单位换算与 AST 静态量纲引擎 (Units & Dimensional Analysis Engine)

设计目标（零第三方依赖、覆盖 99% 大学物理实验）：
1. 6 维基本量纲向量 (L, M, T, I, Theta, Angle) 精确跟踪物理量量纲；
2. 支持单单位与标准乘除/幂组合解析（如 mm, cm, m/s^2, N/m, GPa, MPa, kΩ, μF, rad/s）；
3. AST 静态量纲检查：捕获加减两端量纲冲突、目标单位量纲不兼容、未换算的同量纲多尺度混用。
"""

from __future__ import annotations

import ast
import math
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

# 6 维基本量纲向量: (Length, Mass, Time, Current, Temperature, Angle)
DimVec = Tuple[int, int, int, int, int, int]

DIM_ZERO: DimVec = (0, 0, 0, 0, 0, 0)
DIM_L: DimVec = (1, 0, 0, 0, 0, 0)
DIM_M: DimVec = (0, 1, 0, 0, 0, 0)
DIM_T: DimVec = (0, 0, 1, 0, 0, 0)
DIM_I: DimVec = (0, 0, 0, 1, 0, 0)
DIM_THETA: DimVec = (0, 0, 0, 0, 1, 0)
DIM_ANGLE: DimVec = (0, 0, 0, 0, 0, 1)


def _dim_add(a: DimVec, b: DimVec) -> DimVec:
    return tuple(a[i] + b[i] for i in range(6))  # type: ignore[return-value]


def _dim_sub(a: DimVec, b: DimVec) -> DimVec:
    return tuple(a[i] - b[i] for i in range(6))  # type: ignore[return-value]


def _dim_mul(a: DimVec, k: int) -> DimVec:
    return tuple(a[i] * k for i in range(6))  # type: ignore[return-value]


def _dim_div(a: DimVec, k: int) -> Optional[DimVec]:
    if k == 0 or any(x % k != 0 for x in a):
        return None
    return tuple(x // k for x in a)  # type: ignore[return-value]


def format_dim(d: DimVec) -> str:
    names = ("L", "M", "T", "I", "Θ", "Angle")
    parts: List[str] = []
    for n, p in zip(names, d):
        if p == 1:
            parts.append(n)
        elif p != 0:
            parts.append(f"{n}^{p}")
    return "·".join(parts) if parts else "1 (无量纲)"


@dataclass(frozen=True)
class UnitSpec:
    raw: str
    scale_to_si: float
    dims: DimVec
    si_symbol: str

    @property
    def is_si(self) -> bool:
        return abs(self.scale_to_si - 1.0) <= 1e-12


# 基础单位表 -> (scale_to_si, dims, si_symbol)
_BASE_UNITS: Dict[str, Tuple[float, DimVec, str]] = {
    # 无量纲与角度
    "": (1.0, DIM_ZERO, ""),
    "1": (1.0, DIM_ZERO, "1"),
    "dimensionless": (1.0, DIM_ZERO, "1"),
    "%": (0.01, DIM_ZERO, "1"),
    "rad": (1.0, DIM_ANGLE, "rad"),
    "mrad": (1e-3, DIM_ANGLE, "rad"),
    "deg": (math.pi / 180.0, DIM_ANGLE, "rad"),
    "°": (math.pi / 180.0, DIM_ANGLE, "rad"),
    "度": (math.pi / 180.0, DIM_ANGLE, "rad"),
    # 长度
    "m": (1.0, DIM_L, "m"),
    "dm": (0.1, DIM_L, "m"),
    "cm": (0.01, DIM_L, "m"),
    "mm": (1e-3, DIM_L, "m"),
    "um": (1e-6, DIM_L, "m"),
    "μm": (1e-6, DIM_L, "m"),
    "nm": (1e-9, DIM_L, "m"),
    "pm": (1e-12, DIM_L, "m"),
    "km": (1e3, DIM_L, "m"),
    "Å": (1e-10, DIM_L, "m"),
    # 质量
    "kg": (1.0, DIM_M, "kg"),
    "g": (1e-3, DIM_M, "kg"),
    "mg": (1e-6, DIM_M, "kg"),
    "ug": (1e-9, DIM_M, "kg"),
    "μg": (1e-9, DIM_M, "kg"),
    # 时间
    "s": (1.0, DIM_T, "s"),
    "ms": (1e-3, DIM_T, "s"),
    "us": (1e-6, DIM_T, "s"),
    "μs": (1e-6, DIM_T, "s"),
    "ns": (1e-9, DIM_T, "s"),
    "min": (60.0, DIM_T, "s"),
    "h": (3600.0, DIM_T, "s"),
    # 频率 (T^-1)
    "Hz": (1.0, (0, 0, -1, 0, 0, 0), "Hz"),
    "kHz": (1e3, (0, 0, -1, 0, 0, 0), "Hz"),
    "MHz": (1e6, (0, 0, -1, 0, 0, 0), "Hz"),
    "GHz": (1e9, (0, 0, -1, 0, 0, 0), "Hz"),
    # 力 (L M T^-2)
    "N": (1.0, (1, 1, -2, 0, 0, 0), "N"),
    "mN": (1e-3, (1, 1, -2, 0, 0, 0), "N"),
    "kN": (1e3, (1, 1, -2, 0, 0, 0), "N"),
    # 压强/模量 (L^-1 M T^-2)
    "Pa": (1.0, (-1, 1, -2, 0, 0, 0), "Pa"),
    "hPa": (1e2, (-1, 1, -2, 0, 0, 0), "Pa"),
    "kPa": (1e3, (-1, 1, -2, 0, 0, 0), "Pa"),
    "MPa": (1e6, (-1, 1, -2, 0, 0, 0), "Pa"),
    "GPa": (1e9, (-1, 1, -2, 0, 0, 0), "Pa"),
    # 能量与功 (L^2 M T^-2)
    "J": (1.0, (2, 1, -2, 0, 0, 0), "J"),
    "mJ": (1e-3, (2, 1, -2, 0, 0, 0), "J"),
    "kJ": (1e3, (2, 1, -2, 0, 0, 0), "J"),
    # 功率 (L^2 M T^-3)
    "W": (1.0, (2, 1, -3, 0, 0, 0), "W"),
    "mW": (1e-3, (2, 1, -3, 0, 0, 0), "W"),
    "uW": (1e-6, (2, 1, -3, 0, 0, 0), "W"),
    "μW": (1e-6, (2, 1, -3, 0, 0, 0), "W"),
    "kW": (1e3, (2, 1, -3, 0, 0, 0), "W"),
    # 温度 (线性温差尺度)
    "K": (1.0, DIM_THETA, "K"),
    "℃": (1.0, DIM_THETA, "K"),
    "°C": (1.0, DIM_THETA, "K"),
    # 电学与磁学
    "A": (1.0, DIM_I, "A"),
    "mA": (1e-3, DIM_I, "A"),
    "uA": (1e-6, DIM_I, "A"),
    "μA": (1e-6, DIM_I, "A"),
    "C": (1.0, (0, 0, 1, 1, 0, 0), "C"),
    "mC": (1e-3, (0, 0, 1, 1, 0, 0), "C"),
    "uC": (1e-6, (0, 0, 1, 1, 0, 0), "C"),
    "μC": (1e-6, (0, 0, 1, 1, 0, 0), "C"),
    "V": (1.0, (2, 1, -3, -1, 0, 0), "V"),
    "mV": (1e-3, (2, 1, -3, -1, 0, 0), "V"),
    "uV": (1e-6, (2, 1, -3, -1, 0, 0), "V"),
    "μV": (1e-6, (2, 1, -3, -1, 0, 0), "V"),
    "kV": (1e3, (2, 1, -3, -1, 0, 0), "V"),
    "Ω": (1.0, (2, 1, -3, -2, 0, 0), "Ω"),
    "ohm": (1.0, (2, 1, -3, -2, 0, 0), "Ω"),
    "kΩ": (1e3, (2, 1, -3, -2, 0, 0), "Ω"),
    "kohm": (1e3, (2, 1, -3, -2, 0, 0), "Ω"),
    "MΩ": (1e6, (2, 1, -3, -2, 0, 0), "Ω"),
    "Mohm": (1e6, (2, 1, -3, -2, 0, 0), "Ω"),
    "F": (1.0, (-2, -1, 4, 2, 0, 0), "F"),
    "mF": (1e-3, (-2, -1, 4, 2, 0, 0), "F"),
    "uF": (1e-6, (-2, -1, 4, 2, 0, 0), "F"),
    "μF": (1e-6, (-2, -1, 4, 2, 0, 0), "F"),
    "nF": (1e-9, (-2, -1, 4, 2, 0, 0), "F"),
    "pF": (1e-12, (-2, -1, 4, 2, 0, 0), "F"),
    "H": (1.0, (2, 1, -2, -2, 0, 0), "H"),
    "mH": (1e-3, (2, 1, -2, -2, 0, 0), "H"),
    "uH": (1e-6, (2, 1, -2, -2, 0, 0), "H"),
    "μH": (1e-6, (2, 1, -2, -2, 0, 0), "H"),
    "T": (1.0, (0, 1, -2, -1, 0, 0), "T"),
    "mT": (1e-3, (0, 1, -2, -1, 0, 0), "T"),
    "Wb": (1.0, (2, 1, -2, -1, 0, 0), "Wb"),
}

_SUP_MAP = {"²": "^2", "³": "^3", "¹": "^1", "⁻¹": "^-1", "⁻²": "^-2", "⁻³": "^-3", "·": "*", "×": "*"}


def _normalize_unit_expr(u: str) -> str:
    s = str(u or "").strip()
    if s.startswith("(") and s.endswith(")"):
        s = s[1:-1].strip()
    for k, v in _SUP_MAP.items():
        s = s.replace(k, v)
    s = re.sub(r"\s+", "", s)
    return s


def _lookup_atom(atom: str) -> Optional[Tuple[float, DimVec, str]]:
    if atom in _BASE_UNITS:
        return _BASE_UNITS[atom]
    # 处理希腊 mu 两种编码 U+03BC (μ) vs U+00B5 (µ)
    alt = atom.replace("\u00b5", "\u03bc")
    if alt in _BASE_UNITS:
        return _BASE_UNITS[alt]
    return None


def parse_unit(unit_str: Optional[str]) -> Optional[UnitSpec]:
    """解析常见大学物理单单位及乘除/幂组合单位，未知单位返回 None。"""
    if unit_str is None:
        return UnitSpec(raw="", scale_to_si=1.0, dims=DIM_ZERO, si_symbol="")
    norm = _normalize_unit_expr(unit_str)
    direct = _lookup_atom(norm)
    if direct is not None:
        return UnitSpec(raw=str(unit_str).strip(), scale_to_si=direct[0], dims=direct[1], si_symbol=direct[2])

    # 按单层或多层 `/` 拆分分子分母，支持 `m/s^2`, `kg/m^3`, `1/s`, `m/kg` 等
    if "/" in norm:
        parts = norm.split("/")
        num_str = parts[0]
        den_parts = parts[1:]
    else:
        num_str = norm
        den_parts = []

    def _eval_product(prod_str: str, sign: int) -> Optional[Tuple[float, DimVec, List[str]]]:
        if not prod_str or prod_str == "1":
            return (1.0, DIM_ZERO, [])
        scale = 1.0
        dims = DIM_ZERO
        si_parts: List[str] = []
        tokens = [t for t in prod_str.split("*") if t]
        for tok in tokens:
            m = re.match(r"^([^\^]+)(?:\^(-?\d+))?$", tok)
            if not m:
                return None
            base_s = m.group(1)
            power = int(m.group(2)) if m.group(2) is not None else 1
            atom = _lookup_atom(base_s)
            if atom is None:
                return None
            eff_pow = power * sign
            scale *= atom[0] ** eff_pow
            dims = _dim_add(dims, _dim_mul(atom[1], eff_pow))
            si_base = atom[2] or "1"
            if si_base != "1":
                p_abs = abs(power)
                si_parts.append(f"{si_base}^{p_abs}" if p_abs != 1 else si_base)
        return (scale, dims, si_parts)

    num_res = _eval_product(num_str, 1)
    if num_res is None:
        return None
    total_scale, total_dims, num_si = num_res
    den_si: List[str] = []
    for dp in den_parts:
        dr = _eval_product(dp, -1)
        if dr is None:
            return None
        total_scale *= dr[0]
        total_dims = _dim_add(total_dims, dr[1])
        den_si.extend(dr[2])

    num_txt = "·".join(num_si) if num_si else ("1" if den_si else "")
    si_sym = f"{num_txt}/{'·'.join(den_si)}" if den_si else num_txt
    return UnitSpec(raw=str(unit_str).strip(), scale_to_si=float(total_scale), dims=total_dims, si_symbol=si_sym)


def convert_value_to_si(value: float, unit_str: Optional[str]) -> Tuple[float, str]:
    """将给定数值从原单位换算为对应 SI 基本/导出单位；未知单位则原样返回。"""
    spec = parse_unit(unit_str)
    if spec is None:
        return float(value), str(unit_str or "")
    return float(value) * spec.scale_to_si, spec.si_symbol


def dimensions_compatible(dim_a: DimVec, dim_b: DimVec, allow_angle_as_dimensionless: bool = True) -> bool:
    if dim_a == dim_b:
        return True
    if allow_angle_as_dimensionless and dim_a[:5] == dim_b[:5] and (dim_a[5] == 0 or dim_b[5] == 0):
        return True
    return False


_SCALING_LITERAL_VALUES = (1e-9, 1e-6, 1e-4, 1e-3, 1e-2, 0.1, 10.0, 100.0, 1000.0, 1e4, 1e6, 1e9)


def _expr_contains_explicit_scale_factor(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            v = abs(float(node.value))
            for sc in _SCALING_LITERAL_VALUES:
                if abs(v - sc) <= 1e-12 * max(1.0, sc):
                    return True
    return False


def evaluate_expr_dimensions(
    expr: str,
    var_units: Dict[str, str],
    target_unit: Optional[str] = None,
) -> Dict[str, Any]:
    """
    对物理计算表达式进行 AST 静态量纲推导与一致性校验：
    - 拦截异量纲相加减 (L + T 等)；
    - 检查推断结果量纲与 target_unit 的量纲是否兼容；
    - 检测同量纲变量使用不同尺度（例如 L 用 cm、d 用 mm）却未做显式倍比/SI 换算。
    """
    tree = ast.parse(expr.strip(), mode="eval")
    unit_specs: Dict[str, Optional[UnitSpec]] = {k: parse_unit(v) for k, v in var_units.items()}
    known_dim_vars = {k for k, sp in unit_specs.items() if sp is not None and sp.raw != ""}
    unknown_units = {k: v for k, v in var_units.items() if v and unit_specs.get(k) is None}

    dim_errors: List[str] = []
    warnings: List[str] = []

    def _infer(node: ast.AST) -> Optional[DimVec]:
        if isinstance(node, ast.Expression):
            return _infer(node.body)
        if isinstance(node, ast.Constant):
            return DIM_ZERO
        if isinstance(node, ast.Name):
            if node.id in ("pi", "e"):
                return DIM_ZERO
            if node.id not in known_dim_vars:
                return None
            sp = unit_specs.get(node.id)
            return sp.dims if sp is not None else None
        if isinstance(node, ast.UnaryOp):
            return _infer(node.operand)
        if isinstance(node, ast.BinOp):
            ld = _infer(node.left)
            rd = _infer(node.right)
            if isinstance(node.op, (ast.Add, ast.Sub)):
                if ld is not None and rd is not None and not dimensions_compatible(ld, rd, allow_angle_as_dimensionless=False):
                    dim_errors.append(f"加减运算两侧物理量纲冲突: [{format_dim(ld)}] 与 [{format_dim(rd)}]")
                    return None
                return ld if ld is not None else rd
            if isinstance(node.op, ast.Mult):
                if ld is not None and rd is not None:
                    return _dim_add(ld, rd)
                return None
            if isinstance(node.op, ast.Div):
                if ld is not None and rd is not None:
                    return _dim_sub(ld, rd)
                return None
            if isinstance(node.op, ast.Pow):
                if ld is None:
                    return None
                if isinstance(node.right, ast.Constant) and isinstance(node.right.value, int):
                    return _dim_mul(ld, int(node.right.value))
                if isinstance(node.right, ast.UnaryOp) and isinstance(node.right.op, ast.USub) and isinstance(node.right.operand, ast.Constant) and isinstance(node.right.operand.value, int):
                    return _dim_mul(ld, -int(node.right.operand.value))
                if isinstance(node.right, ast.Constant) and isinstance(node.right.value, float):
                    exp_v = float(node.right.value)
                    if abs(exp_v - 0.5) < 1e-9:
                        sub = _dim_div(ld, 2)
                        if sub is None:
                            dim_errors.append(f"对量纲 [{format_dim(ld)}] 开平方根产生非整数次幂")
                        return sub
                if ld != DIM_ZERO:
                    warnings.append(f"含非整数/非常数指数幂，无法静态确认量纲 [{format_dim(ld)}]")
                return DIM_ZERO if ld == DIM_ZERO else None
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fn = node.func.id
            ad = _infer(node.args[0])
            if fn == "sqrt":
                if ad is None:
                    return None
                sub = _dim_div(ad, 2)
                if sub is None:
                    dim_errors.append(f"sqrt(...) 内部量纲 [{format_dim(ad)}] 各维指数必须为偶数")
                return sub
            if fn == "abs":
                return ad
            if fn in ("sin", "cos", "tan"):
                if ad is not None and not dimensions_compatible(ad, DIM_ANGLE, allow_angle_as_dimensionless=True):
                    dim_errors.append(f"三角函数 {fn}(...) 自变量量纲应为角度或无量纲，实际为 [{format_dim(ad)}]")
                return DIM_ZERO
            if fn in ("asin", "acos", "atan", "exp", "log", "log10"):
                if ad is not None and ad != DIM_ZERO:
                    dim_errors.append(f"超越函数 {fn}(...) 自变量应无量纲，实际为 [{format_dim(ad)}]")
                return DIM_ANGLE if fn in ("asin", "acos", "atan") else DIM_ZERO
        return None

    inferred_dim = _infer(tree)

    # 比对目标单位量纲
    target_spec = parse_unit(target_unit) if target_unit else None
    if target_unit and target_spec is None:
        warnings.append(f"目标单位 '{target_unit}' 暂未纳入内置 SI 词表，已跳过目标量纲比对。")
    elif inferred_dim is not None and target_spec is not None and target_spec.raw:
        if not dimensions_compatible(inferred_dim, target_spec.dims):
            dim_errors.append(
                f"计算表达式量纲 [{format_dim(inferred_dim)}] 与目标单位 '{target_spec.raw}' ([{format_dim(target_spec.dims)}]) 不一致"
            )

    # 检查未换算的非 SI 变量混用不同尺度（例如一个变量 cm，一个变量 mm 或 m）
    mixed_scale_issues: List[str] = []
    by_dim: Dict[DimVec, List[Tuple[str, UnitSpec]]] = {}
    non_si_vars: List[Tuple[str, UnitSpec]] = []
    for k, sp in unit_specs.items():
        if sp is None or not sp.raw or sp.dims == DIM_ZERO:
            continue
        by_dim.setdefault(sp.dims, []).append((k, sp))
        if not sp.is_si:
            non_si_vars.append((k, sp))

    has_scale_lit = _expr_contains_explicit_scale_factor(tree)
    for d_vec, items in by_dim.items():
        scales = {round(sp.scale_to_si, 12) for _, sp in items}
        if len(scales) > 1 and not has_scale_lit:
            desc = ", ".join(f"{name}({sp.raw})" for name, sp in items)
            mixed_scale_issues.append(
                f"同量纲 [{format_dim(d_vec)}] 输入量混用了不同尺度单位 ({desc}) 且公式中未见显式换算系数"
            )

    if (
        not mixed_scale_issues
        and non_si_vars
        and target_spec is not None
        and target_spec.is_si
        and target_spec.dims != DIM_ZERO
        and not has_scale_lit
    ):
        desc = ", ".join(f"{name}({sp.raw})" for name, sp in non_si_vars)
        mixed_scale_issues.append(
            f"输入量使用了非 SI 单位 ({desc}) 而目标单位为 SI ({target_spec.raw})，且公式中未见显式换算系数"
        )

    return {
        "inferred_dim": list(inferred_dim) if inferred_dim is not None else None,
        "inferred_dim_str": format_dim(inferred_dim) if inferred_dim is not None else "unknown",
        "target_unit": target_unit or "",
        "target_dim": list(target_spec.dims) if target_spec is not None else None,
        "dimension_errors": dim_errors,
        "mixed_scale_errors": mixed_scale_issues,
        "unknown_units": unknown_units,
        "warnings": warnings,
        "compatible": len(dim_errors) == 0,
    }
