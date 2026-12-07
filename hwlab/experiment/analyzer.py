"""
确定性物理实验数据分析、不确定度传递与数据体检引擎 (Experimental Data Analyzer)

设计原则：
1. 纯 NumPy / SciPy 确定性数值计算，绝不依赖 LLM 心算；
2. 遇到缺测数据（null / "" / "MISSING" / "?" / NaN）严格标记 `MISSING`，绝不伪造/插值脑补；
3. 公式计算采用白名单 AST 沙箱（严禁原生 eval），防止恶意表达式或注入攻击；
4. 完整保留公式、输入来源、自由度、残差与误差贡献占比，生成可追溯的 `analysis_summary.json`。
"""

from __future__ import annotations

import ast
import json
import math
import operator
import re
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
from scipy import stats

# ===================== 安全 AST 数学表达式沙箱 =====================

_SAFE_BIN_OPS: Dict[type, Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}

_SAFE_UNARY_OPS: Dict[type, Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_FUNCS: Dict[str, Callable[[float], float]] = {
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "sqrt": math.sqrt,
    "exp": math.exp,
    "log": math.log,
    "log10": math.log10,
    "abs": abs,
}

_SAFE_CONSTANTS: Dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}


def extract_expr_variables(expr: str) -> Set[str]:
    """解析数学表达式所需的变量名（排除白名单数学函数与常数 pi/e）。"""
    tree = _parse_safe_ast(expr)
    names: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            if node.id.startswith("_"):
                raise ValueError(f"不安全的表达式标识符: {node.id}")
            if node.id not in _SAFE_FUNCS and node.id not in _SAFE_CONSTANTS:
                names.add(node.id)
    return names


def _parse_safe_ast(expr: str) -> ast.Expression:
    if not isinstance(expr, str) or not expr.strip():
        raise ValueError("表达式不能为空")
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"表达式语法错误: {exc}") from exc

    allowed_nodes = (
        ast.Expression,
        ast.BinOp,
        ast.UnaryOp,
        ast.Call,
        ast.Name,
        ast.Constant,
        ast.Load,
        *tuple(_SAFE_BIN_OPS.keys()),
        *tuple(_SAFE_UNARY_OPS.keys()),
    )
    for node in ast.walk(tree):
        if not isinstance(node, allowed_nodes):
            raise ValueError(f"不安全的表达式语法元素: {type(node).__name__}")
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise ValueError(f"不安全的常量类型: {type(node.value).__name__}")
        elif isinstance(node, ast.Name):
            if node.id.startswith("_"):
                raise ValueError(f"不安全的表达式标识符: {node.id}")
        elif isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _SAFE_FUNCS:
                raise ValueError("不允许调用未在数学白名单中的函数")
            if node.keywords or len(node.args) != 1:
                raise ValueError("数学函数仅支持单位置参数")
    return tree


def _eval_ast_node(node: ast.AST, env: Dict[str, float]) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body, env)
    if isinstance(node, ast.Constant):
        return float(node.value)
    if isinstance(node, ast.Name):
        if node.id in _SAFE_CONSTANTS:
            return float(_SAFE_CONSTANTS[node.id])
        if node.id in env:
            return float(env[node.id])
        raise ValueError(f"表达式引用了未定义变量: {node.id}")
    if isinstance(node, ast.UnaryOp):
        fn = _SAFE_UNARY_OPS.get(type(node.op))
        if fn is None:
            raise ValueError(f"不支持的一元运算: {type(node.op).__name__}")
        return float(fn(_eval_ast_node(node.operand, env)))
    if isinstance(node, ast.BinOp):
        fn = _SAFE_BIN_OPS.get(type(node.op))
        if fn is None:
            raise ValueError(f"不支持的二元运算: {type(node.op).__name__}")
        lhs = _eval_ast_node(node.left, env)
        rhs = _eval_ast_node(node.right, env)
        return float(fn(lhs, rhs))
    if isinstance(node, ast.Call):
        assert isinstance(node.func, ast.Name)
        fn = _SAFE_FUNCS[node.func.id]
        arg_v = _eval_ast_node(node.args[0], env)
        return float(fn(arg_v))
    raise ValueError(f"不安全的表达式节点: {type(node).__name__}")


def _safe_eval_expr(expr: str, env: Dict[str, float]) -> float:
    """在严格白名单 AST 沙箱中求值物理公式。"""
    tree = _parse_safe_ast(expr)
    val = _eval_ast_node(tree, env)
    if not math.isfinite(val):
        raise ValueError(f"表达式求值产生非有限结果 ({val}): {expr}")
    return float(val)


# ===================== 物理有效数字修约 =====================

def format_value_with_uncertainty(value: float, unc: float) -> Dict[str, Any]:
    """
    按大学物理实验规范修约测量值与不确定度：
    - 不确定度首位有效数字为 1 或 2 时保留 2 位有效数字；首位 3~9 时保留 1 位有效数字；
    - 若不确定度 <= 0，默认保留 4 位有效数字；
    - 测量值末位与不确定度末位严格对齐。
    """
    if not math.isfinite(value):
        return {"value_str": "NaN", "unc_str": "NaN", "decimals": 0, "formatted": "NaN"}
    if not math.isfinite(unc) or unc <= 0.0:
        s = f"{value:.4g}"
        return {"value_str": s, "unc_str": "0", "decimals": 0, "formatted": s}

    exp = math.floor(math.log10(abs(unc)))
    lead = int(math.floor(abs(unc) / (10.0 ** exp) + 1e-12))
    sig_digits = 2 if lead in (1, 2) else 1
    decimals = max(0, sig_digits - 1 - exp)

    factor = 10.0 ** (exp - sig_digits + 1)
    # 不确定度习惯只入不舍或四舍五入后对齐末位，此处采用标准四舍五入至有效位（并防 9.95 进位跨数量级）
    rounded_unc = round(unc / factor) * factor
    new_exp = math.floor(math.log10(abs(rounded_unc)))
    new_lead = int(math.floor(abs(rounded_unc) / (10.0 ** new_exp) + 1e-12))
    if new_exp > exp:
        sig_digits = 2 if new_lead in (1, 2) else 1
        decimals = max(0, sig_digits - 1 - new_exp)

    if decimals > 0:
        val_str = f"{round(value, decimals):.{decimals}f}"
        unc_str = f"{round(rounded_unc, decimals):.{decimals}f}"
    else:
        step = 10.0 ** (-decimals) if False else factor
        val_r = round(value / (10.0 ** (new_exp - sig_digits + 1))) * (10.0 ** (new_exp - sig_digits + 1))
        val_str = f"{int(round(val_r))}"
        unc_str = f"{int(round(rounded_unc))}"

    return {
        "value_str": val_str,
        "unc_str": unc_str,
        "decimals": int(decimals),
        "formatted": f"{val_str} ± {unc_str}",
    }


def _parse_optional_float(raw: Any) -> Optional[float]:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        v = float(raw)
        return v if math.isfinite(v) else None
    if isinstance(raw, str):
        s = raw.strip()
        if not s or s.upper() in ("MISSING", "NA", "N/A", "NAN", "NULL", "NONE", "?", "-", "--"):
            return None
        try:
            v = float(s)
            return v if math.isfinite(v) else None
        except ValueError:
            return None
    return None


# ===================== 直接测量量分析 =====================

_DIST_DIVISORS = {
    "uniform": math.sqrt(3.0),
    "rectangular": math.sqrt(3.0),
    "normal": 3.0,
    "triangular": math.sqrt(6.0),
}


def _detect_grubbs_outliers(vals: List[float], alpha: float = 0.05) -> List[int]:
    """双向 Grubbs 检验（支持迭代检出单点离群），返回原始列表中的 0-based 异常索引。"""
    remaining = list(enumerate(vals))
    outliers: List[int] = []
    while len(remaining) >= 3:
        arr = np.array([v for _, v in remaining], dtype=np.float64)
        n = len(arr)
        mean = float(np.mean(arr))
        sd = float(np.std(arr, ddof=1))
        if sd <= 1e-15:
            break
        devs = np.abs(arr - mean)
        max_pos = int(np.argmax(devs))
        g_stat = float(devs[max_pos] / sd)
        t_crit = float(stats.t.ppf(1.0 - alpha / (2.0 * n), n - 2))
        g_crit = ((n - 1) / math.sqrt(n)) * math.sqrt((t_crit ** 2) / (n - 2.0 + t_crit ** 2))
        if g_stat > g_crit:
            outliers.append(remaining[max_pos][0])
            remaining.pop(max_pos)
        else:
            break
    return outliers


def _analyze_measurement(spec: Dict[str, Any]) -> Dict[str, Any]:
    name = str(spec.get("name") or spec.get("symbol") or "测量量")
    symbol = str(spec.get("symbol") or name)
    unit = str(spec.get("unit") or "")
    raw_values = list(spec.get("values") or [])

    parsed_valid: List[Tuple[int, float]] = []
    missing_indices: List[int] = []
    for idx, rv in enumerate(raw_values):
        pv = _parse_optional_float(rv)
        if pv is None:
            missing_indices.append(idx)
        else:
            parsed_valid.append((idx, pv))

    diagnostics: List[str] = []
    if missing_indices:
        diagnostics.append(f"原始数据共发现 {len(missing_indices)} 处缺测（位置 {missing_indices}），未做插值或编造。")

    if not parsed_valid:
        return {
            "name": name,
            "symbol": symbol,
            "unit": unit,
            "status": "MISSING",
            "n_total": len(raw_values),
            "n_valid": 0,
            "missing_indices": missing_indices,
            "outliers": [],
            "mean": None,
            "u_a": None,
            "u_b": None,
            "u_c": None,
            "formatted": "MISSING",
            "diagnostics": diagnostics or ["全部测量数据缺失"],
        }

    valid_vals = [v for _, v in parsed_valid]
    raw_mean = float(np.mean(valid_vals))
    raw_std = float(np.std(valid_vals, ddof=1)) if len(valid_vals) >= 2 else 0.0

    # 仪器 B 类不确定度
    inst_err = _parse_optional_float(spec.get("instrument_error"))
    resolution = _parse_optional_float(spec.get("resolution"))
    if inst_err is not None:
        delta_inst = abs(inst_err)
        inst_source = f"直接给定仪器极限误差 Δ_仪 = {delta_inst}"
    elif resolution is not None:
        delta_inst = abs(resolution) / 2.0
        inst_source = f"按最小分度值一半估算 Δ_仪 = {abs(resolution)} / 2 = {delta_inst}"
    else:
        delta_inst = 0.0
        inst_source = "未提供仪器误差或分度值，暂记 Δ_仪 = 0"
        diagnostics.append(f"{symbol} 未提供 instrument_error 或 resolution，B 类不确定度按 0 处理。")

    dist_name = str(spec.get("distribution") or "uniform").strip().lower()
    divisor = _DIST_DIVISORS.get(dist_name, math.sqrt(3.0))
    u_b = delta_inst / divisor

    # 异常点与物理量程检查
    outlier_method = str(spec.get("outlier_method") or "grubbs").strip().lower()
    outlier_valid_pos: List[int] = []
    if outlier_method == "grubbs" and len(valid_vals) >= 3:
        outlier_valid_pos = _detect_grubbs_outliers(valid_vals)
    elif outlier_method == "3sigma" and len(valid_vals) >= 4 and raw_std > 1e-15:
        outlier_valid_pos = [i for i, v in enumerate(valid_vals) if abs(v - raw_mean) > 3.0 * raw_std]

    outliers_detail: List[Dict[str, Any]] = []
    kept_vals: List[float] = []
    out_set = set(outlier_valid_pos)
    for pos, (orig_idx, val) in enumerate(parsed_valid):
        if pos in out_set:
            outliers_detail.append({"index": orig_idx, "value": val, "reason": f"{outlier_method} 离群点"})
        else:
            kept_vals.append(val)

    if outliers_detail:
        diagnostics.append(
            f"{symbol} 经 {outlier_method} 检出异常点: "
            + ", ".join(f"#{o['index']}={o['value']}" for o in outliers_detail)
            + "（已在最终统计中剔除并保留原始均值对照）"
        )

    exp_range = spec.get("expected_range")
    if isinstance(exp_range, (list, tuple)) and len(exp_range) == 2:
        lo, hi = _parse_optional_float(exp_range[0]), _parse_optional_float(exp_range[1])
        for orig_idx, val in parsed_valid:
            if (lo is not None and val < lo) or (hi is not None and val > hi):
                diagnostics.append(f"{symbol}[{orig_idx}]={val} 超出物理合理量程 [{lo}, {hi}]")

    clean_vals = kept_vals if kept_vals else valid_vals
    n_eff = len(clean_vals)
    mean_val = float(np.mean(clean_vals))
    if n_eff >= 2:
        std_val = float(np.std(clean_vals, ddof=1))
        u_a = std_val / math.sqrt(n_eff)
    else:
        std_val = 0.0
        u_a = 0.0
        if len(raw_values) == 1:
            diagnostics.append(f"{symbol} 为单次测量 (n=1)，A 类不确定度 u_A = 0，总不确定度等于 u_B。")

    u_c = math.hypot(u_a, u_b)
    rel_u = (u_c / abs(mean_val)) if abs(mean_val) > 1e-15 else None
    fmt = format_value_with_uncertainty(mean_val, u_c)
    status = "incomplete" if missing_indices else ("warning" if outliers_detail else "ok")

    return {
        "name": name,
        "symbol": symbol,
        "unit": unit,
        "status": status,
        "n_total": len(raw_values),
        "n_valid": len(parsed_valid),
        "n_used": n_eff,
        "missing_indices": missing_indices,
        "outliers": outliers_detail,
        "raw_mean": raw_mean,
        "raw_std": raw_std,
        "mean": mean_val,
        "std_sample": std_val,
        "u_a": u_a,
        "u_b": u_b,
        "u_c": u_c,
        "rel_uncertainty": rel_u,
        "delta_inst": delta_inst,
        "distribution": dist_name,
        "value_str": fmt["value_str"],
        "unc_str": fmt["unc_str"],
        "decimals": fmt["decimals"],
        "formatted": fmt["formatted"],
        "provenance": {
            "inst_source": inst_source,
            "formula_u_a": "s / sqrt(n)" if n_eff >= 2 else "0 (single measurement)",
            "formula_u_b": f"Δ_仪 / {divisor:.4f} ({dist_name})",
            "formula_u_c": "sqrt(u_A^2 + u_B^2)",
        },
        "diagnostics": diagnostics,
    }


# ===================== 拟合分析 =====================

def _analyze_fit(spec: Dict[str, Any]) -> Dict[str, Any]:
    name = str(spec.get("name") or "实验拟合")
    kind = str(spec.get("kind") or "linear").strip().lower()
    x_name = str(spec.get("x_name") or "x")
    y_name = str(spec.get("y_name") or "y")
    x_unit = str(spec.get("x_unit") or "")
    y_unit = str(spec.get("y_unit") or "")

    raw_x = list(spec.get("x_values") or [])
    raw_y = list(spec.get("y_values") or [])
    raw_ye = list(spec.get("y_errors") or []) if spec.get("y_errors") is not None else []
    excl_set = {int(i) for i in (spec.get("exclude_indices") or [])}

    n_pairs = min(len(raw_x), len(raw_y))
    missing_idx: List[int] = []
    valid_x: List[float] = []
    valid_y: List[float] = []
    valid_ye: List[float] = []
    used_indices: List[int] = []
    excluded_pts: List[Dict[str, Any]] = []

    for i in range(n_pairs):
        xv = _parse_optional_float(raw_x[i])
        yv = _parse_optional_float(raw_y[i])
        ye = _parse_optional_float(raw_ye[i]) if i < len(raw_ye) else None
        if xv is None or yv is None:
            missing_idx.append(i)
            continue
        if i in excl_set:
            excluded_pts.append({"index": i, "x": xv, "y": yv})
            continue
        used_indices.append(i)
        valid_x.append(xv)
        valid_y.append(yv)
        if ye is not None and ye > 0:
            valid_ye.append(ye)

    min_pts = 3 if kind in ("linear", "weighted_linear", "poly2") else 2
    diagnostics: List[str] = []
    if missing_idx:
        diagnostics.append(f"拟合 {name} 存在 {len(missing_idx)} 组缺失数据点（索引 {missing_idx}）。")

    if len(valid_x) < min_pts:
        return {
            "name": name,
            "kind": kind,
            "status": "MISSING",
            "x_name": x_name,
            "y_name": y_name,
            "x_unit": x_unit,
            "y_unit": y_unit,
            "n_used": len(valid_x),
            "missing_indices": missing_idx,
            "excluded_points": excluded_pts,
            "diagnostics": diagnostics or [f"有效数据点不足 {min_pts} 组，无法执行 {kind} 拟合"],
        }

    xs = np.array(valid_x, dtype=np.float64)
    ys = np.array(valid_y, dtype=np.float64)
    n = len(xs)

    slope: Optional[float] = None
    slope_err: Optional[float] = None
    intercept: Optional[float] = None
    intercept_err: Optional[float] = None
    quad_a: Optional[float] = None
    y_pred: np.ndarray

    if kind == "weighted_linear" and len(valid_ye) == n:
        w = 1.0 / (np.array(valid_ye, dtype=np.float64) ** 2)
        S = float(np.sum(w))
        Sx = float(np.sum(w * xs))
        Sy = float(np.sum(w * ys))
        Sxx = float(np.sum(w * xs * xs))
        Sxy = float(np.sum(w * xs * ys))
        Delta = S * Sxx - Sx * Sx
        if abs(Delta) <= 1e-18:
            raise ValueError(f"拟合 {name} 自变量全部相等，无法求斜率")
        slope = (S * Sxy - Sx * Sy) / Delta
        intercept = (Sxx * Sy - Sx * Sxy) / Delta
        slope_err = math.sqrt(S / Delta)
        intercept_err = math.sqrt(Sxx / Delta)
        y_pred = slope * xs + intercept
        eq_text = f"y = {slope:.5g}x + {intercept:.5g}"
    elif kind == "proportional":
        denom = float(np.sum(xs * xs))
        if denom <= 1e-18:
            raise ValueError(f"拟合 {name} x 平方和为 0")
        slope = float(np.sum(xs * ys) / denom)
        intercept = 0.0
        y_pred = slope * xs
        res = ys - y_pred
        s_yx = math.sqrt(float(np.sum(res ** 2)) / max(1, n - 1))
        slope_err = s_yx / math.sqrt(denom)
        intercept_err = 0.0
        eq_text = f"y = {slope:.5g}x"
    elif kind == "poly2":
        coeffs, cov = np.polyfit(xs, ys, 2, cov=True)
        quad_a, slope, intercept = float(coeffs[0]), float(coeffs[1]), float(coeffs[2])
        slope_err = float(math.sqrt(max(0.0, cov[1, 1])))
        intercept_err = float(math.sqrt(max(0.0, cov[2, 2])))
        y_pred = quad_a * xs * xs + slope * xs + intercept
        eq_text = f"y = {quad_a:.4g}x^2 + {slope:.4g}x + {intercept:.4g}"
    else:
        # 标准 OLS 线性拟合
        lr = stats.linregress(xs, ys)
        slope = float(lr.slope)
        intercept = float(lr.intercept)
        slope_err = float(lr.stderr)
        intercept_err = float(lr.intercept_stderr)
        y_pred = slope * xs + intercept
        sign = "+" if intercept >= 0 else "-"
        eq_text = f"y = {slope:.5g}x {sign} {abs(intercept):.5g}"

    residuals = ys - y_pred
    ss_res = float(np.sum(residuals ** 2))
    ss_tot = float(np.sum((ys - np.mean(ys)) ** 2))
    r_squared = (1.0 - ss_res / ss_tot) if ss_tot > 1e-18 else 1.0
    rmse = math.sqrt(ss_res / max(1, n))

    if r_squared < 0.95:
        diagnostics.append(f"拟合 {name} 的 R² = {r_squared:.4f} 偏低，请检查实验数据是否存在粗大误差或非线性。")
    if rmse > 0:
        bad_res = [used_indices[i] for i, r in enumerate(residuals) if abs(r) > 2.5 * rmse]
        if bad_res:
            diagnostics.append(f"拟合 {name} 中索引 {bad_res} 残差超过 2.5·RMSE，建议复核原始读数。")

    fmt_slope = format_value_with_uncertainty(slope, slope_err or 0.0)
    fmt_inter = format_value_with_uncertainty(intercept, intercept_err or 0.0)
    fmt_r2 = f"{r_squared:.5f}"

    return {
        "name": name,
        "kind": kind,
        "status": "incomplete" if missing_idx else ("warning" if diagnostics else "ok"),
        "x_name": x_name,
        "y_name": y_name,
        "x_unit": x_unit,
        "y_unit": y_unit,
        "x_values": [float(v) for v in xs],
        "y_values": [float(v) for v in ys],
        "y_errors": valid_ye if len(valid_ye) == n else None,
        "y_pred": [float(v) for v in y_pred],
        "residuals": [float(v) for v in residuals],
        "used_indices": used_indices,
        "missing_indices": missing_idx,
        "excluded_points": excluded_pts,
        "n_used": n,
        "slope": slope,
        "slope_err": slope_err,
        "intercept": intercept,
        "intercept_err": intercept_err,
        "quad_a": quad_a,
        "r_squared": r_squared,
        "r_squared_str": fmt_r2,
        "rmse": rmse,
        "equation_text": eq_text,
        "slope_value_str": fmt_slope["value_str"],
        "slope_unc_str": fmt_slope["unc_str"],
        "formatted_slope": fmt_slope["formatted"],
        "formatted_intercept": fmt_inter["formatted"],
        "diagnostics": diagnostics,
    }


# ===================== 间接测量量中心差分误差传递 =====================

def _analyze_derived(
    spec: Dict[str, Any],
    env_vals: Dict[str, float],
    env_uncs: Dict[str, float],
    missing_vars: Set[str],
) -> Dict[str, Any]:
    name = str(spec.get("name") or spec.get("symbol") or "间接测量量")
    symbol = str(spec.get("symbol") or name)
    unit = str(spec.get("unit") or "")
    expr = str(spec.get("expr") or "")

    # 解析所需变量（先校验语法安全性，再提取变量）
    req_vars = extract_expr_variables(expr)

    local_vals = dict(env_vals)
    local_uncs = dict(env_uncs)
    for ck, cv in (spec.get("constants") or {}).items():
        if isinstance(cv, dict):
            local_vals[str(ck)] = float(cv["value"])
            local_uncs[str(ck)] = float(cv.get("uncertainty", 0.0))
        else:
            local_vals[str(ck)] = float(cv)
            local_uncs[str(ck)] = 0.0

    missing_deps = sorted(v for v in req_vars if v in missing_vars or v not in local_vals)
    if missing_deps:
        return {
            "name": name,
            "symbol": symbol,
            "unit": unit,
            "expr": expr,
            "status": "MISSING",
            "missing_dependencies": missing_deps,
            "value": None,
            "u_c": None,
            "formatted": "MISSING",
            "contributions": [],
            "diagnostics": [f"计算 {symbol} 所需的变量缺失: {', '.join(missing_deps)}（拒绝编造结果）"],
        }

    val = _safe_eval_expr(expr, local_vals)

    # 对每个带非零不确定度的变量用中心差分求偏导 ∂f/∂x_i
    var_sq_terms: List[Tuple[str, float, float, float]] = []
    sum_sq = 0.0
    for v in sorted(req_vars):
        u_v = float(local_uncs.get(v, 0.0))
        if u_v <= 0.0:
            continue
        x0 = local_vals[v]
        h = max(1e-6 * abs(x0), 1e-9)
        env_hi = dict(local_vals)
        env_lo = dict(local_vals)
        env_hi[v] = x0 + h
        env_lo[v] = x0 - h
        df_dx = (_safe_eval_expr(expr, env_hi) - _safe_eval_expr(expr, env_lo)) / (2.0 * h)
        comp = abs(df_dx) * u_v
        sum_sq += comp * comp
        var_sq_terms.append((v, df_dx, u_v, comp))

    u_c = math.sqrt(sum_sq)
    rel_u = (u_c / abs(val)) if abs(val) > 1e-15 else None
    fmt = format_value_with_uncertainty(val, u_c)

    contributions = []
    for v, df_dx, u_v, comp in sorted(var_sq_terms, key=lambda t: t[3], reverse=True):
        share = (comp * comp / sum_sq) if sum_sq > 1e-30 else 0.0
        contributions.append({
            "var": v,
            "partial_deriv": df_dx,
            "input_val": local_vals[v],
            "input_unc": u_v,
            "component_unc": comp,
            "variance_share": round(share, 4),
        })

    ref_val = _parse_optional_float(spec.get("reference_value"))
    rel_diff = ((val - ref_val) / abs(ref_val)) if (ref_val is not None and abs(ref_val) > 1e-15) else None

    return {
        "name": name,
        "symbol": symbol,
        "unit": unit,
        "expr": expr,
        "status": "ok",
        "value": val,
        "u_c": u_c,
        "rel_uncertainty": rel_u,
        "reference_value": ref_val,
        "relative_error_vs_ref": rel_diff,
        "value_str": fmt["value_str"],
        "unc_str": fmt["unc_str"],
        "decimals": fmt["decimals"],
        "formatted": fmt["formatted"],
        "contributions": contributions,
        "provenance": {
            "formula": expr,
            "inputs": {v: {"value": local_vals[v], "unc": local_uncs.get(v, 0.0)} for v in sorted(req_vars)},
            "propagation_method": "numerical_central_difference_quadrature",
        },
        "diagnostics": [],
    }


def load_experiment_spec(spec_or_path: Union[Dict[str, Any], str, Path]) -> Dict[str, Any]:
    """从字典或 JSON/CSV/XLSX 路径加载结构化实验数据规格。"""
    if isinstance(spec_or_path, dict):
        return spec_or_path
    p = Path(spec_or_path).resolve()
    if not p.exists():
        raise FileNotFoundError(f"找不到实验数据规格文件: {p}")
    return json.loads(p.read_text(encoding="utf-8-sig"))


def analyze_experiment(
    spec_or_path: Union[Dict[str, Any], str, Path],
    out_json: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    物理实验确定性数据计算总入口：
    依次计算直接测量量（含离群与缺测体检）-> 线性/加权拟合 -> 间接测量量误差传递，
    返回并可选落盘唯一数值真理源 `analysis_summary.json`。
    """
    spec = load_experiment_spec(spec_or_path)
    title = str(spec.get("title") or "大学物理实验")

    env_vals: Dict[str, float] = {}
    env_uncs: Dict[str, float] = {}
    missing_vars: Set[str] = set()

    # 全局常量也可直接加入环境
    for ck, cv in (spec.get("constants") or {}).items():
        if isinstance(cv, dict):
            env_vals[str(ck)] = float(cv["value"])
            env_uncs[str(ck)] = float(cv.get("uncertainty", 0.0))
        else:
            env_vals[str(ck)] = float(cv)
            env_uncs[str(ck)] = 0.0

    measurements_out: List[Dict[str, Any]] = []
    for m_spec in (spec.get("measurements") or []):
        m_res = _analyze_measurement(m_spec)
        measurements_out.append(m_res)
        sym = m_res["symbol"]
        if m_res["status"] == "MISSING" or m_res["mean"] is None:
            missing_vars.add(sym)
        else:
            env_vals[sym] = float(m_res["mean"])
            env_uncs[sym] = float(m_res["u_c"] or 0.0)

    fits_out: List[Dict[str, Any]] = []
    for f_idx, f_spec in enumerate(spec.get("fits") or [], 1):
        f_res = _analyze_fit(f_spec)
        fits_out.append(f_res)
        # 自动把拟合斜率/截距暴露给后续间接计算引用（如 fit_slope / slope / <symbol>）
        alias_prefix = str(f_spec.get("alias") or (f"fit{f_idx}" if len(spec.get("fits") or []) > 1 else "fit"))
        if f_res["status"] == "MISSING":
            missing_vars.add(f"{alias_prefix}_slope")
            missing_vars.add("slope")
        else:
            s_val = float(f_res["slope"])
            s_err = float(f_res["slope_err"] or 0.0)
            i_val = float(f_res["intercept"] or 0.0)
            i_err = float(f_res["intercept_err"] or 0.0)
            env_vals[f"{alias_prefix}_slope"] = s_val
            env_uncs[f"{alias_prefix}_slope"] = s_err
            env_vals[f"{alias_prefix}_intercept"] = i_val
            env_uncs[f"{alias_prefix}_intercept"] = i_err
            if f_idx == 1:
                env_vals.setdefault("slope", s_val)
                env_uncs.setdefault("slope", s_err)
                env_vals.setdefault("intercept", i_val)
                env_uncs.setdefault("intercept", i_err)

    derived_out: List[Dict[str, Any]] = []
    for d_spec in (spec.get("derived") or []):
        d_res = _analyze_derived(d_spec, env_vals, env_uncs, missing_vars)
        derived_out.append(d_res)
        sym = d_res["symbol"]
        if d_res["status"] == "MISSING" or d_res["value"] is None:
            missing_vars.add(sym)
        else:
            # 链式衍生量也允许被后续衍生量继续引用
            env_vals[sym] = float(d_res["value"])
            env_uncs[sym] = float(d_res["u_c"] or 0.0)

    all_diags: List[str] = []
    missing_items: List[str] = []
    for bucket in (measurements_out, fits_out, derived_out):
        for item in bucket:
            all_diags.extend(item.get("diagnostics") or [])
            if item.get("status") == "MISSING":
                missing_items.append(item.get("symbol") or item.get("name"))
            elif item.get("missing_indices"):
                missing_items.append(f"{item.get('symbol') or item.get('name')} (部分缺测)")

    overall_status = "incomplete" if missing_items else ("warning" if all_diags else "ok")
    summary: Dict[str, Any] = {
        "title": title,
        "status": overall_status,
        "missing_items": missing_items,
        "diagnostics": all_diags,
        "measurements": measurements_out,
        "fits": fits_out,
        "derived": derived_out,
    }

    if out_json is not None:
        out_p = Path(out_json).resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        summary["summary_path"] = str(out_p)

    return summary
