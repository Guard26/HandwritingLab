"""
确定性物理实验数据分析、不确定度传递与数据体检引擎 (Experimental Data Analyzer)

设计原则（v0.5.0）：
1. 纯 NumPy / SciPy 确定性数值计算，绝不依赖 LLM 心算；
2. 遇到缺测数据（null / "" / "MISSING" / "?" / NaN）严格标记 `MISSING`，提交 Blocker 绝不脑补；
3. 缺少仪器依据时保留读数和均值，不用零代替未知的 B 类或合成不确定度；
4. 异常值默认只标记不自动剔除，同步输出「保留 vs 剔除」完整对比结果交由学生确认；
5. 严格自由度与方法守护：`poly2` 至少 4 点 (`df >= 1`)；`weighted_linear` 缺误差棒禁止静默退化为普通 OLS；
6. 集成轻量 SI 换算、AST 静态量纲分析、协方差误差传递、定义域/非物理值诊断与 OCR 数据溯源。
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import operator
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
from scipy import stats

from hwlab.experiment.issues import (
    SEVERITY_BLOCKER,
    SEVERITY_CONFIRMATION,
    SEVERITY_SUGGESTION,
    IssueManager,
)
from hwlab.experiment.units import (
    convert_value_to_si,
    evaluate_expr_dimensions,
    parse_unit,
)
from hwlab.experiment.uncertainty import CovarianceModel, UNCERTAINTY_MODEL_VERSION, UncertaintySource
from hwlab.storage import atomic_write_json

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


def compute_spec_hash(spec: Dict[str, Any]) -> str:
    """对规范化后的实验规格生成稳定 SHA-256 哈希，用于检测上游修改导致的下游产物失效。"""
    payload = json.dumps(spec, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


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
        result = fn(lhs, rhs)
        if isinstance(result, complex):
            raise ValueError("表达式结果超出实数域")
        return float(result)
    if isinstance(node, ast.Call):
        assert isinstance(node.func, ast.Name)
        fn = _SAFE_FUNCS[node.func.id]
        arg_v = _eval_ast_node(node.args[0], env)
        return float(fn(arg_v))
    raise ValueError(f"不安全的表达式节点: {type(node).__name__}")


def _depends_on(node: ast.AST, variable: str) -> bool:
    return any(isinstance(part, ast.Name) and part.id == variable for part in ast.walk(node))


def _value_and_partial(node: ast.AST, env: Dict[str, float], variable: str) -> Tuple[float, float]:
    """Forward differentiation on the validated expression, avoiding scale-dependent steps."""
    if isinstance(node, (ast.Constant, ast.Name)):
        return _eval_ast_node(node, env), float(isinstance(node, ast.Name) and node.id == variable)
    if isinstance(node, ast.UnaryOp):
        x, dx = _value_and_partial(node.operand, env, variable)
        op = _SAFE_UNARY_OPS[type(node.op)]
        return op(x), op(dx)
    if isinstance(node, ast.BinOp):
        x, dx = _value_and_partial(node.left, env, variable)
        y, dy = _value_and_partial(node.right, env, variable)
        value = float(_SAFE_BIN_OPS[type(node.op)](x, y))
        if isinstance(node.op, (ast.Add, ast.Sub)):
            return value, _SAFE_BIN_OPS[type(node.op)](dx, dy)
        if isinstance(node.op, ast.Mult):
            return value, dx * y + x * dy
        if isinstance(node.op, ast.Div):
            return value, (dx - value * dy) / y
        if isinstance(node.op, ast.Pow):
            if x <= 0 and _depends_on(node.right, variable):
                raise ValueError("非正底数的变指数无法使用实数链式求导")
            if x == 0 and not y.is_integer() and _depends_on(node.left, variable):
                raise ValueError("零底数的非整数幂处无法直接应用一阶链式法则")
            # Avoid log(x) for constant integer powers of nonpositive bases.
            base = dx * y * math.pow(x, y - 1) if dx and y else 0.0
            exponent = dy * value * math.log(x) if dy else 0.0
            return value, base + exponent
    if isinstance(node, ast.Call):
        name = node.func.id
        x, dx = _value_and_partial(node.args[0], env, variable)
        value = _SAFE_FUNCS[name](x)
        # An inner zero derivative cannot cancel an undefined outer derivative.
        singular = ((name in ("abs", "sqrt") and x == 0)
                    or (name in ("asin", "acos") and abs(x) == 1))
        if singular and _depends_on(node.args[0], variable):
            raise ValueError(f"{name} 在 {x} 处无法直接应用一阶链式法则")
        if not dx:
            return value, 0.0
        factor = {
            "sin": lambda: math.cos(x), "cos": lambda: -math.sin(x),
            "tan": lambda: 1.0 + value * value,
            "asin": lambda: 1.0 / math.sqrt(1.0 - x*x),
            "acos": lambda: -1.0 / math.sqrt(1.0 - x*x),
            "atan": lambda: 1.0 / (1.0 + x*x),
            "sqrt": lambda: 0.5 / value, "exp": lambda: value,
            "log": lambda: 1.0 / x, "log10": lambda: 1.0 / x / math.log(10),
            "abs": lambda: math.copysign(1.0, x),
        }[name]()
        return value, dx * factor
    raise ValueError("无法计算表达式的偏导数")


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
        step = 10.0 ** (new_exp - sig_digits + 1)
        val_r = round(value / step) * step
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


def _summarize_sample(vals: List[float], u_b: Optional[float]) -> Dict[str, Any]:
    n_eff = len(vals)
    mean_v = float(np.mean(vals))
    if n_eff >= 2:
        std_v = float(np.std(vals, ddof=1))
        u_a = std_v / math.sqrt(n_eff)
    else:
        std_v = None
        u_a = None
    u_c = math.hypot(u_a if u_a is not None else 0.0, u_b) if u_b is not None else None
    fmt = format_value_with_uncertainty(mean_v, u_c) if u_c is not None else {
        "value_str": f"{mean_v:.10g}", "unc_str": None, "decimals": None, "formatted": f"{mean_v:.10g}",
    }
    return {
        "n": n_eff,
        "mean": mean_v,
        "std_sample": std_v,
        "u_a": u_a,
        "u_b": u_b,
        "u_c": u_c,
        "value_str": fmt["value_str"],
        "unc_str": fmt["unc_str"],
        "decimals": fmt["decimals"],
        "formatted": fmt["formatted"],
    }


def _analyze_measurement(
    spec: Dict[str, Any],
    issue_mgr: IssueManager,
    auto_convert_si: bool = False,
    global_require_inst_err: bool = False,
) -> Dict[str, Any]:
    name = str(spec.get("name") or spec.get("symbol") or "测量量")
    symbol = str(spec.get("symbol") or name)
    orig_unit = str(spec.get("unit") or "")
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
        msg = f"{symbol} 在索引 {missing_indices} 处缺少测量读数（未做插值或补造）。"
        diagnostics.append(msg)
        issue_mgr.add(
            stage="analyze",
            code="MISSING_MEASUREMENT_DATA",
            severity=SEVERITY_BLOCKER,
            title=f"{name} ({symbol}) 存在缺测数据",
            message=msg,
            evidence={"symbol": symbol, "missing_indices": missing_indices, "n_total": len(raw_values)},
            suggested_action=f"请核对原始实验记录，补充 {symbol} 第 {missing_indices} 项读数后重算。",
            source_reference=f"measurement:{symbol}",
        )

    if not parsed_valid:
        return {
            "name": name,
            "symbol": symbol,
            "unit": orig_unit,
            "orig_unit": orig_unit,
            "status": "MISSING",
            "n_total": len(raw_values),
            "n_valid": 0,
            "n_used": 0,
            "missing_indices": missing_indices,
            "outliers": [],
            "outlier_policy": str(spec.get("outlier_policy") or "flag_only"),
            "outlier_comparison": None,
            "mean": None,
            "u_a": None,
            "u_b": None,
            "u_c": None,
            "formatted": "MISSING",
            "diagnostics": diagnostics or ["全部测量数据缺失"],
        }

    # 可选自动 SI 单位换算
    eff_unit = orig_unit
    scale_factor = 1.0
    if auto_convert_si and orig_unit:
        u_spec = parse_unit(orig_unit)
        if u_spec is not None and not u_spec.is_si:
            scale_factor = u_spec.scale_to_si
            eff_unit = u_spec.si_symbol or orig_unit
            parsed_valid = [(idx, val * scale_factor) for idx, val in parsed_valid]

    valid_vals = [v for _, v in parsed_valid]
    raw_mean = float(np.mean(valid_vals))
    raw_std = float(np.std(valid_vals, ddof=1)) if len(valid_vals) >= 2 else 0.0

    # 未知与按课程明确忽略的 B 类分量使用不同的值和溯源。
    inst_err = _parse_optional_float(spec.get("instrument_error"))
    resolution = _parse_optional_float(spec.get("resolution"))
    require_inst = bool(spec.get("require_instrument_error", global_require_inst_err))
    omitted_b = inst_err is None and resolution is None and spec.get("ignore_instrument_error") is True and not require_inst
    if inst_err is not None:
        delta_inst = abs(inst_err) * scale_factor
        inst_source = f"直接给定仪器极限误差 Δ_仪 = {delta_inst:g}"
    elif resolution is not None:
        delta_inst = (abs(resolution) * scale_factor) / 2.0
        inst_source = f"按最小分度值一半估算 Δ_仪 = {abs(resolution)*scale_factor:g} / 2 = {delta_inst:g}"
    elif omitted_b:
        delta_inst = 0.0
        inst_source = "根据实验规格明确忽略 B 类不确定度"
    else:
        delta_inst = None
        inst_source = "缺少仪器误差或分度值，B 类不确定度未知"
        tip = "B 类及合成不确定度待补充。已知读数与均值仍保留。"
        diagnostics.append(tip)
        issue_mgr.add(
            stage="analyze",
            code="INSTRUMENT_ERROR_REQUIRED" if require_inst else "INSTRUMENT_ERROR_MISSING",
            severity=SEVERITY_CONFIRMATION,
            title=f"{name} ({symbol}) 未提供仪器误差信息",
            message=tip,
            evidence={"symbol": symbol, "n_valid": len(valid_vals)},
            suggested_action="请补充 instrument_error 或 resolution；如课程明确忽略，可在非严格模式显式设置 ignore_instrument_error。",
            requires_user=True,
            source_reference=f"measurement:{symbol}",
        )

    dist_name = str(spec.get("distribution") or "uniform").strip().lower()
    divisor = _DIST_DIVISORS.get(dist_name, math.sqrt(3.0))
    u_b = delta_inst / divisor if delta_inst is not None else None

    # 异常点检测（v0.5.0：默认 flag_only 只标记不自动剔除，并提供「保留 vs 剔除」完整对比）
    outlier_method = str(spec.get("outlier_method") or "grubbs").strip().lower()
    outlier_policy = str(spec.get("outlier_policy") or "flag_only").strip().lower()
    confirmed_excl = {int(i) for i in (spec.get("confirmed_exclude_indices") or [])}

    outlier_valid_pos: List[int] = []
    if outlier_method == "grubbs" and len(valid_vals) >= 3:
        outlier_valid_pos = _detect_grubbs_outliers(valid_vals)
    elif outlier_method == "3sigma" and len(valid_vals) >= 4 and raw_std > 1e-15:
        outlier_valid_pos = [i for i, v in enumerate(valid_vals) if abs(v - raw_mean) > 3.0 * raw_std]

    outliers_detail: List[Dict[str, Any]] = []
    kept_without_outliers: List[float] = []
    kept_final: List[float] = []
    out_set = set(outlier_valid_pos)

    for pos, (orig_idx, val) in enumerate(parsed_valid):
        is_flagged = pos in out_set
        is_manual_excl = orig_idx in confirmed_excl
        if is_flagged:
            outliers_detail.append({"index": orig_idx, "value": val, "reason": f"{outlier_method} 离群点"})
        else:
            kept_without_outliers.append(val)

        if is_manual_excl or (outlier_policy == "exclude" and is_flagged):
            continue
        kept_final.append(val)

    outlier_comparison: Optional[Dict[str, Any]] = None
    applied_exclusion = False
    if outliers_detail:
        with_stats = _summarize_sample(valid_vals, u_b)
        wo_vals = kept_without_outliers if kept_without_outliers else valid_vals
        without_stats = _summarize_sample(wo_vals, u_b)
        applied_exclusion = (outlier_policy == "exclude") or any(
            o["index"] in confirmed_excl for o in outliers_detail
        )
        outlier_comparison = {
            "with_outliers": with_stats,
            "without_outliers": without_stats,
            "outlier_indices": [o["index"] for o in outliers_detail],
            "active_choice": "without_outliers" if applied_exclusion else "with_outliers",
        }
        idx_desc = ", ".join(f"#{o['index']}={o['value']:.5g}" for o in outliers_detail)
        if applied_exclusion:
            diagnostics.append(
                f"{symbol} 疑似异常点 {idx_desc} 已按确认决定剔除"
                f"（剔除后 {without_stats['formatted']} vs 保留全部 {with_stats['formatted']}）。"
            )
        else:
            msg = (
                f"{symbol} 经 {outlier_method} 检出疑似异常点 {idx_desc}（当前默认保留全部点，"
                f"保留均值 {with_stats['formatted']} vs 剔除后 {without_stats['formatted']}）。"
            )
            diagnostics.append(msg)
            if outlier_policy == "flag_only":
                issue_mgr.add(
                    stage="analyze",
                    code="OUTLIER_DETECTED",
                    severity=SEVERITY_CONFIRMATION,
                    title=f"{name} ({symbol}) 发现疑似异常读数",
                    message=msg,
                    evidence={
                        "symbol": symbol,
                        "outliers": outliers_detail,
                        "comparison": outlier_comparison,
                        "options": ["keep", "exclude"],
                    },
                    suggested_action="请核对原始记录并选择保留 (keep) 或剔除 (exclude) 异常点。",
                    requires_user=True,
                    source_reference=f"measurement:{symbol}",
                )

    # 物理合理量程诊断
    exp_range = spec.get("expected_range")
    if isinstance(exp_range, (list, tuple)) and len(exp_range) == 2:
        lo, hi = _parse_optional_float(exp_range[0]), _parse_optional_float(exp_range[1])
        bad_range_pts: List[str] = []
        for orig_idx, val in parsed_valid:
            if (lo is not None and val < lo) or (hi is not None and val > hi):
                bad_range_pts.append(f"[{orig_idx}]={val}")
        if bad_range_pts:
            msg = f"{symbol} 数据点 {', '.join(bad_range_pts)} 超出物理合理量程 [{lo}, {hi}]"
            diagnostics.append(msg)
            issue_mgr.add(
                stage="analyze",
                code="OUT_OF_PHYSICAL_RANGE",
                severity=SEVERITY_CONFIRMATION,
                title=f"{name} ({symbol}) 存在超物理量程读数",
                message=msg,
                evidence={"symbol": symbol, "points": bad_range_pts, "expected_range": [lo, hi]},
                suggested_action="请确认原始读数及单位是否正确。",
                requires_user=True,
                source_reference=f"measurement:{symbol}",
            )

    clean_vals = kept_final if kept_final else valid_vals
    no_available_component = omitted_b and len(clean_vals) == 1
    active_stats = _summarize_sample(clean_vals, None if no_available_component else u_b)
    if no_available_component:
        issue_mgr.add(
            stage="analyze", code="SINGLE_READING_NO_UNCERTAINTY", severity=SEVERITY_BLOCKER,
            title=f"{name} ({symbol}) 缺少可用的不确定度分量",
            message="单次读数不能估计 A 类分量；明确忽略 B 类后也没有可用于合成的分量。",
            suggested_action="请增加独立读数，或使用有依据的仪器误差或分度值。",
            source_reference=f"measurement:{symbol}",
        )
    mean_val = active_stats["mean"]
    std_val = active_stats["std_sample"]
    u_a = active_stats["u_a"]
    u_c = active_stats["u_c"]
    rel_u = u_c / abs(mean_val) if u_c is not None and abs(mean_val) > 1e-15 else None

    if active_stats["n"] == 1:
        diagnostics.append(f"{symbol} 只有一次有效读数，A 类不确定度无法由样本估计；可报告有依据的 B 类分量。")
    elif active_stats["n"] >= 2 and active_stats["std_sample"] <= 1e-15:
        same_tip = (
            f"{symbol} 多次重复读数完全相同导致样本 A 类不确定度 u_A = 0，"
            "但这不代表仪器真实误差为零，请确认是否受限于最小分度值。"
        )
        diagnostics.append(same_tip)
        issue_mgr.add(
            stage="analyze",
            code="IDENTICAL_REPEATED_READINGS",
            severity=SEVERITY_SUGGESTION,
            title=f"{name} ({symbol}) 多次读数完全相同",
            message=same_tip,
            evidence={"symbol": symbol, "n_used": active_stats["n"], "value": mean_val},
            suggested_action="若需反映仪器测量极限误差，请提供仪器精度或分度值 resolution。",
            requires_user=False,
            source_reference=f"measurement:{symbol}",
        )

    status = "incomplete" if missing_indices else (
        "incomplete_uncertainty" if u_c is None else ("warning" if outliers_detail else "ok")
    )

    return {
        "name": name,
        "symbol": symbol,
        "unit": eff_unit,
        "orig_unit": orig_unit,
        "status": status,
        "n_total": len(raw_values),
        "n_valid": len(parsed_valid),
        "n_used": active_stats["n"],
        "missing_indices": missing_indices,
        "outliers": outliers_detail,
        "outlier_policy": outlier_policy,
        "outlier_excluded": applied_exclusion,
        "outlier_comparison": outlier_comparison,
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
        "value_str": active_stats["value_str"],
        "unc_str": active_stats["unc_str"],
        "decimals": active_stats["decimals"],
        "formatted": active_stats["formatted"],
        "provenance": {
            "inst_source": inst_source,
            "formula_u_a": "s / sqrt(n)" if active_stats["n"] >= 2 else "not estimable (single measurement)",
            "formula_u_b": f"Δ_仪 / {divisor:.4f} ({dist_name})",
            "formula_u_c": "sqrt(u_A^2 + u_B^2)" if u_a is not None else "u_B (Type A unavailable)",
            "unit_conversion": {
                "converted": abs(scale_factor - 1.0) > 1e-12,
                "orig_unit": orig_unit,
                "eff_unit": eff_unit,
                "scale_factor": scale_factor,
            },
        },
        "diagnostics": diagnostics,
    }


# ===================== 拟合分析 =====================

def _derive_slope_unit(x_unit: str, y_unit: str) -> str:
    if not y_unit and not x_unit:
        return ""
    if not x_unit:
        return y_unit
    yu = y_unit or "1"
    return f"{yu}/{x_unit}"


def _analyze_fit(
    spec: Dict[str, Any],
    issue_mgr: IssueManager,
    auto_convert_si: bool = False,
) -> Dict[str, Any]:
    name = str(spec.get("name") or "实验拟合")
    kind = str(spec.get("kind") or "linear").strip().lower()
    x_name = str(spec.get("x_name") or "x")
    y_name = str(spec.get("y_name") or "y")
    orig_x_unit = str(spec.get("x_unit") or "")
    orig_y_unit = str(spec.get("y_unit") or "")
    x_unit, y_unit = orig_x_unit, orig_y_unit

    raw_x = list(spec.get("x_values") or [])
    raw_y = list(spec.get("y_values") or [])
    raw_ye = list(spec.get("y_errors") or []) if spec.get("y_errors") is not None else []
    excl_set = {int(i) for i in (spec.get("exclude_indices") or [])}

    x_scale, y_scale = 1.0, 1.0
    if auto_convert_si:
        if orig_x_unit:
            xs_u = parse_unit(orig_x_unit)
            if xs_u is not None and not xs_u.is_si:
                x_scale = xs_u.scale_to_si
                x_unit = xs_u.si_symbol or orig_x_unit
        if orig_y_unit:
            ys_u = parse_unit(orig_y_unit)
            if ys_u is not None and not ys_u.is_si:
                y_scale = ys_u.scale_to_si
                y_unit = ys_u.si_symbol or orig_y_unit

    n_pairs = min(len(raw_x), len(raw_y))
    missing_idx: List[int] = []
    bad_yerr_idx: List[int] = []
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
        xv_s, yv_s = xv * x_scale, yv * y_scale
        if i in excl_set:
            excluded_pts.append({"index": i, "x": xv_s, "y": yv_s})
            continue
        used_indices.append(i)
        valid_x.append(xv_s)
        valid_y.append(yv_s)
        if ye is not None and ye > 0.0:
            valid_ye.append(ye * y_scale)
        else:
            bad_yerr_idx.append(i)

    # 自由度硬保护：poly2 需 >= 4 点 (df=n-3>=1)；线性拟合需 >= 3 点 (df=n-2>=1)；过原点需 >= 2 点 (df=n-1>=1)
    if kind == "poly2":
        min_pts, n_params = 4, 3
    elif kind in ("linear", "weighted_linear"):
        min_pts, n_params = 3, 2
    else:
        min_pts, n_params = 2, 1

    diagnostics: List[str] = []
    if missing_idx:
        msg = f"拟合 {name} 存在 {len(missing_idx)} 组缺失数据点（索引 {missing_idx}）。"
        diagnostics.append(msg)
        issue_mgr.add(
            stage="fit",
            code="MISSING_FIT_DATA",
            severity=SEVERITY_BLOCKER,
            title=f"拟合 {name} 存在缺失数据点",
            message=msg,
            evidence={"fit_name": name, "missing_indices": missing_idx},
            suggested_action="请补全缺失数据点或确认排除位置后重跑分析。",
            source_reference=f"fit:{name}",
        )

    if len(valid_x) < min_pts:
        msg = f"{kind} 拟合至少需要 {min_pts} 组有效点以保证残差自由度 (n - {n_params} >= 1)，当前仅 {len(valid_x)} 组。"
        diagnostics.append(msg)
        issue_mgr.add(
            stage="fit",
            code="INSUFFICIENT_DOF",
            severity=SEVERITY_BLOCKER,
            title=f"拟合 {name} 自由度不足",
            message=msg,
            evidence={"fit_name": name, "kind": kind, "n_used": len(valid_x), "required": min_pts},
            suggested_action="请补充有效测量组数或改用更低阶拟合模型。",
            source_reference=f"fit:{name}",
        )
        return {
            "name": name,
            "kind": kind,
            "status": "ERROR",
            "x_name": x_name,
            "y_name": y_name,
            "x_unit": x_unit,
            "y_unit": y_unit,
            "n_used": len(valid_x),
            "dof": max(0, len(valid_x) - n_params),
            "missing_indices": missing_idx,
            "excluded_points": excluded_pts,
            "diagnostics": diagnostics,
        }

    # 严格禁止 weighted_linear 缺误差棒时静默降级为普通 OLS
    if kind == "weighted_linear" and (len(valid_ye) != len(valid_x)):
        msg = f"加权线性拟合 (weighted_linear) 要求每个有效点均提供正误差棒，当前索引 {bad_yerr_idx} 缺失或 <= 0，严禁静默退化为普通最小二乘。"
        diagnostics.append(msg)
        issue_mgr.add(
            stage="fit",
            code="WEIGHTED_FIT_MISSING_ERRORS",
            severity=SEVERITY_BLOCKER,
            title=f"加权拟合 {name} 缺少误差棒",
            message=msg,
            evidence={"fit_name": name, "bad_y_error_indices": bad_yerr_idx, "n_used": len(valid_x)},
            suggested_action="请补全全部 y_errors 正数，或显式将拟合 kind 设为 'linear'。",
            source_reference=f"fit:{name}",
        )
        return {
            "name": name,
            "kind": kind,
            "status": "ERROR",
            "x_name": x_name,
            "y_name": y_name,
            "x_unit": x_unit,
            "y_unit": y_unit,
            "n_used": len(valid_x),
            "dof": len(valid_x) - n_params,
            "missing_indices": missing_idx,
            "excluded_points": excluded_pts,
            "diagnostics": diagnostics,
        }

    xs = np.array(valid_x, dtype=np.float64)
    ys = np.array(valid_y, dtype=np.float64)
    n = len(xs)
    dof = n - n_params

    slope: float = 0.0
    slope_err: float = 0.0
    intercept: float = 0.0
    intercept_err: float = 0.0
    quad_a: Optional[float] = None
    quad_a_err: Optional[float] = None
    cov_slope_intercept: float = 0.0
    param_cov: Optional[List[List[float]]] = None
    y_pred: np.ndarray

    if kind == "weighted_linear":
        w = 1.0 / (np.array(valid_ye, dtype=np.float64) ** 2)
        S = float(np.sum(w))
        Sx = float(np.sum(w * xs))
        Sy = float(np.sum(w * ys))
        Sxx = float(np.sum(w * xs * xs))
        Sxy = float(np.sum(w * xs * ys))
        Delta = S * Sxx - Sx * Sx
        if abs(Delta) <= 1e-18:
            msg = f"拟合 {name} 自变量全部相等，无法求斜率"
            issue_mgr.add(
                stage="fit",
                code="SINGULAR_FIT_MATRIX",
                severity=SEVERITY_BLOCKER,
                title=f"拟合 {name} 自变量退化",
                message=msg,
                source_reference=f"fit:{name}",
            )
            return {"name": name, "kind": kind, "status": "ERROR", "n_used": n, "diagnostics": [msg]}
        slope = (S * Sxy - Sx * Sy) / Delta
        intercept = (Sxx * Sy - Sx * Sxy) / Delta
        slope_err = math.sqrt(S / Delta)
        intercept_err = math.sqrt(Sxx / Delta)
        cov_slope_intercept = -Sx / Delta
        param_cov = [[S / Delta, cov_slope_intercept], [cov_slope_intercept, Sxx / Delta]]
        y_pred = slope * xs + intercept
        sign = "+" if intercept >= 0 else "-"
        eq_text = f"y = {slope:.5g}x {sign} {abs(intercept):.5g}"
    elif kind == "proportional":
        denom = float(np.sum(xs * xs))
        if denom <= 1e-18:
            msg = f"拟合 {name} x 平方和为 0，无法过原点拟合"
            issue_mgr.add(
                stage="fit",
                code="SINGULAR_FIT_MATRIX",
                severity=SEVERITY_BLOCKER,
                title=f"拟合 {name} 自变量全为零",
                message=msg,
                source_reference=f"fit:{name}",
            )
            return {"name": name, "kind": kind, "status": "ERROR", "n_used": n, "diagnostics": [msg]}
        slope = float(np.sum(xs * ys) / denom)
        intercept = 0.0
        y_pred = slope * xs
        res = ys - y_pred
        s_yx = math.sqrt(float(np.sum(res ** 2)) / max(1, dof))
        slope_err = s_yx / math.sqrt(denom)
        intercept_err = 0.0
        param_cov = [[slope_err ** 2, 0.0], [0.0, 0.0]]
        eq_text = f"y = {slope:.5g}x"
    elif kind == "poly2":
        if float(np.ptp(xs)) <= 1e-15 or len(np.unique(xs)) < 3:
            msg = f"二次拟合 {name} 不同 x 取值少于 3 个，无法唯一确定抛物线系数"
            issue_mgr.add(
                stage="fit",
                code="SINGULAR_FIT_MATRIX",
                severity=SEVERITY_BLOCKER,
                title=f"二次拟合 {name} 自变量列秩不足",
                message=msg,
                source_reference=f"fit:{name}",
            )
            return {"name": name, "kind": kind, "status": "ERROR", "n_used": n, "diagnostics": [msg]}
        coeffs, cov = np.polyfit(xs, ys, 2, cov=True)
        quad_a, slope, intercept = float(coeffs[0]), float(coeffs[1]), float(coeffs[2])
        quad_a_err = float(math.sqrt(max(0.0, cov[0, 0])))
        slope_err = float(math.sqrt(max(0.0, cov[1, 1])))
        intercept_err = float(math.sqrt(max(0.0, cov[2, 2])))
        cov_slope_intercept = float(cov[1, 2])
        param_cov = [[float(v) for v in row] for row in cov]
        y_pred = quad_a * xs * xs + slope * xs + intercept
        eq_text = f"y = {quad_a:.4g}x^2 + {slope:.4g}x + {intercept:.4g}"
    else:
        if float(np.ptp(xs)) <= 1e-15:
            msg = f"拟合 {name} 自变量全部相等，无法求斜率"
            issue_mgr.add(
                stage="fit",
                code="SINGULAR_FIT_MATRIX",
                severity=SEVERITY_BLOCKER,
                title=f"拟合 {name} 自变量退化",
                message=msg,
                source_reference=f"fit:{name}",
            )
            return {"name": name, "kind": kind, "status": "ERROR", "n_used": n, "diagnostics": [msg]}
        lr = stats.linregress(xs, ys)
        slope = float(lr.slope)
        intercept = float(lr.intercept)
        slope_err = float(lr.stderr)
        intercept_err = float(lr.intercept_stderr)
        y_pred = slope * xs + intercept
        x_mean = float(np.mean(xs))
        cov_slope_intercept = -(slope_err ** 2) * x_mean
        param_cov = [[slope_err ** 2, cov_slope_intercept], [cov_slope_intercept, intercept_err ** 2]]
        sign = "+" if intercept >= 0 else "-"
        eq_text = f"y = {slope:.5g}x {sign} {abs(intercept):.5g}"

    residuals = ys - y_pred
    ss_res = float(np.sum(residuals ** 2))
    ss_tot = float(np.sum((ys - np.mean(ys)) ** 2))
    r_squared = (1.0 - ss_res / ss_tot) if ss_tot > 1e-18 else 1.0
    rmse = math.sqrt(ss_res / max(1, dof))

    if r_squared < 0.95:
        msg = f"拟合 {name} 的 R² = {r_squared:.4f} 偏低，请检查实验数据是否存在粗大误差或非线性。"
        diagnostics.append(msg)
        issue_mgr.add(
            stage="fit",
            code="LOW_FIT_R2",
            severity=SEVERITY_SUGGESTION,
            title=f"拟合 {name} 线性度/决定系数偏低",
            message=msg,
            evidence={"fit_name": name, "r_squared": r_squared},
            suggested_action="可检查高残差数据点并在报告第 5 节讨论误差或非线性来源。",
            source_reference=f"fit:{name}",
        )
    if rmse > 0:
        bad_res = [used_indices[i] for i, r in enumerate(residuals) if abs(r) > 2.5 * rmse]
        if bad_res:
            msg = f"拟合 {name} 中索引 {bad_res} 残差超过 2.5·RMSE，建议复核原始读数。"
            diagnostics.append(msg)
            issue_mgr.add(
                stage="fit",
                code="FIT_HIGH_RESIDUAL",
                severity=SEVERITY_SUGGESTION,
                title=f"拟合 {name} 存在高残差数据点",
                message=msg,
                evidence={"fit_name": name, "high_residual_indices": bad_res, "rmse": rmse},
                suggested_action="可在报告中讨论这些点的读数误差原因，或确认是否误读。",
                source_reference=f"fit:{name}",
            )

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
        "orig_x_unit": orig_x_unit,
        "orig_y_unit": orig_y_unit,
        "slope_unit": _derive_slope_unit(x_unit, y_unit),
        "intercept_unit": y_unit,
        "x_values": [float(v) for v in xs],
        "y_values": [float(v) for v in ys],
        "y_errors": valid_ye if len(valid_ye) == n else None,
        "y_pred": [float(v) for v in y_pred],
        "residuals": [float(v) for v in residuals],
        "used_indices": used_indices,
        "missing_indices": missing_idx,
        "excluded_points": excluded_pts,
        "n_used": n,
        "dof": dof,
        "slope": slope,
        "slope_err": slope_err,
        "intercept": intercept,
        "intercept_err": intercept_err,
        "quad_a": quad_a,
        "quad_a_err": quad_a_err,
        "cov_slope_intercept": cov_slope_intercept,
        "param_cov": param_cov,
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


# ===================== 间接测量量前向自动微分误差传递与量纲分析 =====================

def _analyze_derived(
    spec: Dict[str, Any],
    env_vals: Dict[str, float],
    env_uncs: Dict[str, Optional[float]],
    env_units: Dict[str, str],
    missing_vars: Set[str],
    gradients: Dict[str, Dict[str, float]],
    covariance: Optional[CovarianceModel],
    constant_sources: Dict[str, str],
    issue_mgr: IssueManager,
) -> Dict[str, Any]:
    name = str(spec.get("name") or spec.get("symbol") or "间接测量量")
    symbol = str(spec.get("symbol") or name)
    unit = str(spec.get("unit") or "")
    expr = str(spec.get("expr") or "")

    try:
        req_vars = extract_expr_variables(expr)
    except ValueError as exc:
        msg = f"间接测量量 {symbol} 公式解析失败: {exc}"
        issue_mgr.add(
            stage="derived",
            code="INVALID_FORMULA",
            severity=SEVERITY_BLOCKER,
            title=f"{name} ({symbol}) 计算公式不合法",
            message=msg,
            evidence={"symbol": symbol, "expr": expr},
            source_reference=f"derived:{symbol}",
        )
        raise

    local_vals = dict(env_vals)
    local_uncs = dict(env_uncs)
    local_units = dict(env_units)
    local_gradients = dict(gradients)
    for ck, cv in (spec.get("constants") or {}).items():
        key = str(ck)
        local_gradients[key] = {constant_sources[key]: 1.0}
        local_units[key] = ""
        if isinstance(cv, dict):
            local_vals[key] = float(cv["value"])
            local_uncs[key] = float(cv.get("uncertainty", 0.0))
            if cv.get("unit") is not None:
                local_units[key] = str(cv.get("unit") or "")
        else:
            local_vals[key] = float(cv)
            local_uncs[key] = 0.0

    missing_deps = sorted(v for v in req_vars if v in missing_vars or v not in local_vals)
    if missing_deps:
        msg = f"计算 {symbol} 所需的上游变量不可用: {', '.join(missing_deps)}（拒绝编造结果）"
        issue_mgr.add(
            stage="derived",
            code="MISSING_DERIVED_DEPENDENCY",
            severity=SEVERITY_BLOCKER,
            title=f"{name} ({symbol}) 缺少依赖输入",
            message=msg,
            evidence={"symbol": symbol, "missing_dependencies": missing_deps},
            suggested_action="请先解决上述依赖量的缺测或计算错误。",
            source_reference=f"derived:{symbol}",
        )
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
            "diagnostics": [msg],
        }

    # 量纲与多尺度单位一致性静态检查
    var_units = {v: local_units.get(v, "") for v in req_vars}
    dim_info = evaluate_expr_dimensions(expr, var_units, target_unit=unit or None)
    diags: List[str] = list(dim_info.get("warnings") or [])
    if dim_info["dimension_errors"]:
        msg = f"{symbol} 量纲校验失败: " + "；".join(dim_info["dimension_errors"])
        diags.append(msg)
        issue_mgr.add(
            stage="units",
            code="DIMENSION_MISMATCH",
            severity=SEVERITY_BLOCKER,
            title=f"{name} ({symbol}) 物理量纲不匹配",
            message=msg,
            evidence={"symbol": symbol, "expr": expr, "var_units": var_units, "dim_info": dim_info},
            suggested_action="请核对公式写法、各输入量单位及目标单位。",
            source_reference=f"derived:{symbol}",
        )
        return {
            "name": name,
            "symbol": symbol,
            "unit": unit,
            "expr": expr,
            "status": "ERROR",
            "value": None,
            "u_c": None,
            "formatted": "ERROR",
            "dimension_check": dim_info,
            "contributions": [],
            "diagnostics": diags,
        }

    if dim_info["mixed_scale_errors"]:
        msg = f"{symbol} 单位尺度不统一: " + "；".join(dim_info["mixed_scale_errors"])
        diags.append(msg)
        issue_mgr.add(
            stage="units",
            code="UNIT_MIXED_SCALE",
            severity=SEVERITY_BLOCKER,
            title=f"{name} ({symbol}) 存在未换算混用单位",
            message=msg,
            evidence={"symbol": symbol, "expr": expr, "var_units": var_units},
            suggested_action="请在规格中开启 auto_convert_si=true，或在公式中显式写入单位换算倍数。",
            source_reference=f"derived:{symbol}",
        )
        return {
            "name": name,
            "symbol": symbol,
            "unit": unit,
            "expr": expr,
            "status": "ERROR",
            "value": None,
            "u_c": None,
            "formatted": "ERROR",
            "dimension_check": dim_info,
            "contributions": [],
            "diagnostics": diags,
        }

    # 在沙箱中安全求值，捕获零除/负平方根/对数定义域错误
    try:
        val = _safe_eval_expr(expr, local_vals)
    except (ZeroDivisionError, ValueError, OverflowError) as exc:
        msg = f"{symbol} 数值计算遇到定义域或算术错误 ({exc})"
        diags.append(msg)
        issue_mgr.add(
            stage="derived",
            code="MATH_DOMAIN_ERROR",
            severity=SEVERITY_BLOCKER,
            title=f"{name} ({symbol}) 数学定义域错误",
            message=msg,
            evidence={"symbol": symbol, "expr": expr, "inputs": {v: local_vals[v] for v in sorted(req_vars)}},
            suggested_action="请检查分母是否为零或根号/对数内部是否出现非正数。",
            source_reference=f"derived:{symbol}",
        )
        return {
            "name": name,
            "symbol": symbol,
            "unit": unit,
            "expr": expr,
            "status": "ERROR",
            "value": None,
            "u_c": None,
            "formatted": "ERROR",
            "dimension_check": dim_info,
            "contributions": [],
            "diagnostics": diags,
        }

    # 非物理值校验
    must_pos = bool(spec.get("must_be_positive", False))
    exp_range = spec.get("expected_range")
    non_phys_msg: Optional[str] = None
    if must_pos and val <= 0.0:
        non_phys_msg = f"{symbol} 计算结果 {val:.6g} <= 0，违背物理正定要求"
    elif isinstance(exp_range, (list, tuple)) and len(exp_range) == 2:
        lo, hi = _parse_optional_float(exp_range[0]), _parse_optional_float(exp_range[1])
        if (lo is not None and val < lo) or (hi is not None and val > hi):
            non_phys_msg = f"{symbol} = {val:.6g} 超出合理物理量程 [{lo}, {hi}]"
    if non_phys_msg:
        diags.append(non_phys_msg)
        issue_mgr.add(
            stage="derived",
            code="NON_PHYSICAL_VALUE",
            severity=SEVERITY_BLOCKER,
            title=f"{name} ({symbol}) 结果超出物理合理范围",
            message=non_phys_msg,
            evidence={"symbol": symbol, "value": val, "expected_range": exp_range},
            suggested_action="请核查公式符号、实验数据或单位换算是否正确。",
            source_reference=f"derived:{symbol}",
        )

    # 前向自动微分计算偏导 ∂f/∂x_i 与误差传递（支持输入量协方差）
    partials: Dict[str, float] = {}
    var_sq_terms: List[Tuple[str, float, float, float]] = []
    sum_sq = 0.0
    tree = _parse_safe_ast(expr)
    for v in sorted(req_vars):
        u_v = local_uncs.get(v)
        try:
            _, df_dx = _value_and_partial(tree.body, local_vals, v)
            if not math.isfinite(df_dx):
                raise ValueError("偏导数不是有限数值")
        except (ZeroDivisionError, ValueError, OverflowError) as exc:
            msg = f"计算 {symbol} 对 {v} 的偏导数失败 ({exc})"
            issue_mgr.add(
                stage="derived",
                code="MATH_DOMAIN_ERROR",
                severity=SEVERITY_BLOCKER,
                title=f"{name} ({symbol}) 误差传递求导异常",
                message=msg,
                source_reference=f"derived:{symbol}",
            )
            return {
                "name": name,
                "symbol": symbol,
                "unit": unit,
                "expr": expr,
                "status": "ERROR",
                "value": val,
                "u_c": None,
                "formatted": "ERROR",
                "contributions": [],
                "diagnostics": diags + [msg],
            }
        partials[v] = df_dx
        if u_v is not None and u_v > 0.0:
            comp = abs(df_dx) * u_v
            sum_sq += comp * comp
            var_sq_terms.append((v, df_dx, u_v, comp))

    gradient_terms: Dict[str, List[float]] = {}
    for variable, partial in partials.items():
        for source, sensitivity in local_gradients[variable].items():
            gradient_terms.setdefault(source, []).append(partial * sensitivity)
    gradient = {source: math.fsum(terms) for source, terms in gradient_terms.items()}
    cov_terms: List[Dict[str, Any]] = []
    req_sorted = sorted(req_vars)
    unknown = [var for var in req_sorted if local_uncs.get(var) is None]
    u_c = None
    if covariance is not None and not unknown:
        try:
            u_c = covariance.standard(gradient)
            for i, left in enumerate(req_sorted):
                for right in req_sorted[i + 1:]:
                    cov = math.fsum(covariance.cross_terms(local_gradients[left], local_gradients[right]))
                    if cov:
                        cov_terms.append({"vars": [left, right], "cov": cov,
                                          "variance_term": 2 * partials[left] * partials[right] * cov})
        except (ValueError, OverflowError) as exc:
            u_c = None
            diags.append(str(exc))
            issue_mgr.add(stage="derived", code="INVALID_PROPAGATION", severity=SEVERITY_BLOCKER,
                          title=f"{symbol} 的不确定度传播失败", message=str(exc), source_reference=f"derived:{symbol}")
    elif unknown:
        msg = f"{symbol} 的输入量 {', '.join(unknown)} 缺少不确定度依据"
        diags.append(msg)
        issue_mgr.add(stage="derived", code="UNCERTAINTY_DEPENDENCY", severity=SEVERITY_BLOCKER,
                      title=f"{symbol} 的不确定度待补充", message=msg, source_reference=f"derived:{symbol}")
    rel_u = u_c / abs(val) if u_c is not None and abs(val) > 1e-15 else None
    fmt = format_value_with_uncertainty(val, u_c) if u_c is not None else {
        "value_str": f"{val:.10g}", "unc_str": None, "decimals": None, "formatted": f"{val:.10g}",
    }

    contributions = []
    for v, df_dx, u_v, comp in sorted(var_sq_terms, key=lambda t: t[3], reverse=True):
        share = comp * comp / sum_sq if u_c is not None and not cov_terms and sum_sq else None
        contributions.append({
            "var": v,
            "partial_deriv": df_dx,
            "input_val": local_vals[v],
            "input_unc": u_v,
            "input_unit": local_units.get(v, ""),
            "component_unc": comp,
            "variance_share": round(share, 4) if share is not None else None,
        })

    ref_val = _parse_optional_float(spec.get("reference_value"))
    rel_diff = ((val - ref_val) / abs(ref_val)) if (ref_val is not None and abs(ref_val) > 1e-15) else None

    return {
        "name": name,
        "symbol": symbol,
        "unit": unit,
        "expr": expr,
        "status": "incomplete_uncertainty" if u_c is None else ("warning" if non_phys_msg else "ok"),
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
        "dimension_check": dim_info,
        "provenance": {
            "formula": expr,
            "inputs": {
                v: {"value": local_vals[v], "unc": local_uncs.get(v, 0.0), "unit": local_units.get(v, "")}
                for v in req_sorted
            },
            "propagation_method": "forward_ad_chain_rule_covariance",
            "sensitivity_by_source": gradient,
            "independence_assumed": not cov_terms if u_c is not None else None,
            "independence_note": (
                "不确定度待补充或协方差校验未通过" if u_c is None else
                ("已计入输入量协方差交叉项" if cov_terms else "未声明的基础输入协方差按零处理")
            ),
            "covariance_terms": cov_terms,
        },
        "diagnostics": diags,
    }


def _collect_ocr_provenance(spec: Dict[str, Any], issue_mgr: IssueManager) -> List[Dict[str, Any]]:
    """收集并校验全部 OCR 提取数据的溯源记录，低置信度未确认项自动进入 Confirmation。"""
    threshold = float(spec.get("ocr_confidence_threshold", 0.85))
    records: List[Dict[str, Any]] = []

    raw_records: List[Dict[str, Any]] = list(spec.get("ocr_records") or [])
    for m_spec in (spec.get("measurements") or []):
        for rec in (m_spec.get("ocr_provenance") or []):
            item = dict(rec)
            item.setdefault("target_symbol", m_spec.get("symbol") or m_spec.get("name") or "")
            item.setdefault("unit", m_spec.get("unit") or "")
            raw_records.append(item)

    for idx, rec in enumerate(raw_records):
        if not isinstance(rec, dict):
            continue
        conf = _parse_optional_float(rec.get("confidence"))
        confirmed = bool(rec.get("confirmed", False))
        norm_rec = {
            "index": rec.get("index", idx),
            "source_file": str(rec.get("source_file") or ""),
            "location": str(rec.get("location") or ""),
            "target_symbol": str(rec.get("target_symbol") or ""),
            "raw_text": str(rec.get("raw_text") or rec.get("value") or ""),
            "value": rec.get("value"),
            "unit": str(rec.get("unit") or ""),
            "confidence": conf if conf is not None else 1.0,
            "confirmed": confirmed,
            "final_value": rec.get("final_value", rec.get("value")),
        }
        records.append(norm_rec)

        if norm_rec["confidence"] < threshold and not confirmed:
            sym = norm_rec["target_symbol"] or f"项#{norm_rec['index']}"
            loc_str = f"{norm_rec['source_file']} ({norm_rec['location']})".strip(" ()")
            issue_mgr.add(
                stage="ocr",
                code="OCR_LOW_CONFIDENCE",
                severity=SEVERITY_CONFIRMATION,
                title=f"OCR 识别结果置信度偏低：{sym}",
                message=(
                    f"{loc_str or '原始记录'} 识别到 {sym} = {norm_rec['raw_text']} "
                    f"(置信度 {norm_rec['confidence']:.2f} < {threshold:.2f})，请核对原图确认读数。"
                ),
                evidence=norm_rec,
                suggested_action="请查看原始记录图像并确认正确读数（confirm 或填入修正值）。",
                requires_user=True,
                source_reference=f"ocr:{sym}:{norm_rec['index']}",
            )
    return records


def load_experiment_spec(spec_or_path: Union[Dict[str, Any], str, Path]) -> Dict[str, Any]:
    """从字典或 JSON 路径加载结构化实验数据规格。"""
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
    依次检查 OCR 溯源 -> 计算直接测量量 -> 拟合 -> 间接测量量（含单位量纲与协方差传递），
    返回并可选落盘唯一数值真理源 `analysis_summary.json`。
    """
    spec = load_experiment_spec(spec_or_path)
    title = str(spec.get("title") or "大学物理实验")
    auto_convert_si = bool(spec.get("auto_convert_si", False))
    global_req_inst = bool(spec.get("require_instrument_error", False))

    issue_mgr = IssueManager()
    ocr_records = _collect_ocr_provenance(spec, issue_mgr)

    env_vals: Dict[str, float] = {}
    env_uncs: Dict[str, Optional[float]] = {}
    env_units: Dict[str, str] = {}
    missing_vars: Set[str] = set()
    covariance = CovarianceModel()
    base_names: Dict[str, str] = {}
    fitted_pairs = []

    def add_input(name: str, value: float, uncertainty: Optional[float], unit: str, scale: float = 1.0):
        env_vals[name] = value
        env_uncs[name] = uncertainty
        env_units[name] = unit
        base_names[name] = name
        covariance.sources[name] = UncertaintySource(uncertainty, unit, scale)

    for ck, cv in (spec.get("constants") or {}).items():
        if isinstance(cv, dict):
            val_c = float(cv["value"])
            unc_c = float(cv.get("uncertainty", 0.0))
            u_c_str = str(cv.get("unit") or "")
            scale = 1.0
            if auto_convert_si and u_c_str:
                sp_u = parse_unit(u_c_str)
                if sp_u is not None and not sp_u.is_si:
                    scale = sp_u.scale_to_si
                    val_c *= scale
                    unc_c *= scale
                    u_c_str = sp_u.si_symbol or u_c_str
            add_input(str(ck), val_c, unc_c, u_c_str, scale)
        else:
            add_input(str(ck), float(cv), 0.0, "")

    measurements_out: List[Dict[str, Any]] = []
    for m_spec in (spec.get("measurements") or []):
        m_res = _analyze_measurement(
            m_spec,
            issue_mgr=issue_mgr,
            auto_convert_si=auto_convert_si,
            global_require_inst_err=global_req_inst,
        )
        measurements_out.append(m_res)
        sym = m_res["symbol"]
        if m_res["status"] == "MISSING" or m_res["mean"] is None:
            missing_vars.add(sym)
        else:
            scale = m_res["provenance"]["unit_conversion"]["scale_factor"]
            add_input(sym, float(m_res["mean"]), m_res["u_c"], str(m_res.get("unit") or ""), scale)

    fits_out: List[Dict[str, Any]] = []
    for f_idx, f_spec in enumerate(spec.get("fits") or [], 1):
        f_res = _analyze_fit(f_spec, issue_mgr=issue_mgr, auto_convert_si=auto_convert_si)
        fits_out.append(f_res)
        alias_prefix = str(f_spec.get("alias") or (f"fit{f_idx}" if len(spec.get("fits") or []) > 1 else "fit"))
        if f_res["status"] in ("MISSING", "ERROR"):
            missing_vars.update({f"{alias_prefix}_slope", f"{alias_prefix}_intercept"})
            if f_idx == 1:
                missing_vars.update({"slope", "intercept"})
        else:
            s_val = float(f_res["slope"])
            s_err = float(f_res["slope_err"] or 0.0)
            i_val = float(f_res["intercept"] or 0.0)
            i_err = float(f_res["intercept_err"] or 0.0)
            s_unit = str(f_res.get("slope_unit") or "")
            i_unit = str(f_res.get("intercept_unit") or "")
            cov_si = float(f_res.get("cov_slope_intercept") or 0.0)

            slope_key, intercept_key = f"{alias_prefix}_slope", f"{alias_prefix}_intercept"
            orig_x, eff_x = parse_unit(f_res["orig_x_unit"]), parse_unit(f_res["x_unit"])
            orig_y, eff_y = parse_unit(f_res["orig_y_unit"]), parse_unit(f_res["y_unit"])
            x_scale = orig_x.scale_to_si / eff_x.scale_to_si if orig_x and eff_x else 1.0
            y_scale = orig_y.scale_to_si / eff_y.scale_to_si if orig_y and eff_y else 1.0
            add_input(slope_key, s_val, s_err, s_unit, y_scale / x_scale)
            add_input(intercept_key, i_val, i_err, i_unit, y_scale)
            fitted_pairs.append((slope_key, intercept_key, cov_si))

            if f_idx == 1:
                for alias, key in (("slope", slope_key), ("intercept", intercept_key)):
                    if alias not in env_vals:
                        env_vals[alias] = env_vals[key]
                        env_uncs[alias] = env_uncs[key]
                        env_units[alias] = env_units[key]
                        base_names[alias] = key

    derived_specs = spec.get("derived") or []
    local_sources = []
    for index, node in enumerate(derived_specs, 1):
        names = {}
        for name, value in (node.get("constants") or {}).items():
            key = f"derived[{index}].{name}"
            names[name] = key
            covariance.sources[key] = UncertaintySource(
                float(value.get("uncertainty", 0.0)) if isinstance(value, dict) else 0.0,
                str(value.get("unit") or "") if isinstance(value, dict) else "",
            )
        local_sources.append(names)
    valid_covariance = covariance
    try:
        for a, b, cov in fitted_pairs:
            covariance.set_pair(a, b, cov)
        covariance.add_declared(spec.get("covariances") or {}, base_names)
        for node, names in zip(derived_specs, local_sources):
            covariance.add_declared(node.get("covariances") or {}, {**base_names, **names})
        covariance.validate()
    except (ValueError, np.linalg.LinAlgError) as exc:
        valid_covariance = None
        issue_mgr.add(
            stage="derived", code="INVALID_COVARIANCE", severity=SEVERITY_BLOCKER,
            title="协方差模型不合法", message=str(exc),
            suggested_action="核对单位、协方差矩阵和各基础输入的标准不确定度。",
            source_reference="covariances",
        )

    derived_out: List[Dict[str, Any]] = []
    gradients = {name: {key: 1.0} for name, key in base_names.items()}
    for d_spec, names in zip(derived_specs, local_sources):
        d_res = _analyze_derived(
            d_spec,
            env_vals=env_vals,
            env_uncs=env_uncs,
            env_units=env_units,
            missing_vars=missing_vars,
            gradients=gradients,
            covariance=valid_covariance,
            constant_sources=names,
            issue_mgr=issue_mgr,
        )
        derived_out.append(d_res)
        sym = d_res["symbol"]
        if d_res["status"] in ("MISSING", "ERROR") or d_res["value"] is None:
            missing_vars.add(sym)
        else:
            env_vals[sym] = float(d_res["value"])
            env_uncs[sym] = d_res["u_c"]
            env_units[sym] = str(d_res.get("unit") or "")
            gradients[sym] = d_res["provenance"]["sensitivity_by_source"]

    all_diags: List[str] = []
    missing_items: List[str] = []
    for bucket in (measurements_out, fits_out, derived_out):
        for item in bucket:
            all_diags.extend(item.get("diagnostics") or [])
            if item.get("status") == "MISSING":
                missing_items.append(item.get("symbol") or item.get("name"))
            elif item.get("missing_indices"):
                missing_items.append(f"{item.get('symbol') or item.get('name')} (部分缺测)")

    counts = issue_mgr.summary_counts()
    if issue_mgr.has_open_blockers():
        overall_status = "error" if any(
            it.get("status") == "ERROR" for b in (fits_out, derived_out) for it in b
        ) else "incomplete"
    elif issue_mgr.has_open_confirmations():
        overall_status = "needs_confirmation"
    elif all_diags:
        overall_status = "warning"
    else:
        overall_status = "ok"

    summary: Dict[str, Any] = {
        "title": title,
        "spec_hash": compute_spec_hash(spec),
        "uncertainty_model_version": UNCERTAINTY_MODEL_VERSION,
        "status": overall_status,
        "can_render": issue_mgr.can_render(),
        "missing_items": missing_items,
        "diagnostics": all_diags,
        "issue_counts": counts,
        "issues": issue_mgr.to_dicts(),
        "ocr_provenance": ocr_records,
        "measurements": measurements_out,
        "fits": fits_out,
        "derived": derived_out,
    }

    if out_json is not None:
        out_p = Path(out_json).resolve()
        atomic_write_json(out_p, summary)
        summary["summary_path"] = str(out_p)

    return summary
