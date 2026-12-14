"""First-order uncertainty in the coordinates of the independent input estimates."""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass

import numpy as np

from hwlab.experiment.units import parse_unit


_ROUNDING_TOL = 64 * sys.float_info.epsilon
UNCERTAINTY_MODEL_VERSION = 3


@dataclass(frozen=True)
class UncertaintySource:
    standard: float | None
    unit: str = ""
    input_scale: float = 1.0


class CovarianceModel:
    def __init__(self):
        self.sources: dict[str, UncertaintySource] = {}
        self.pairs: dict[tuple[str, str], float] = {}

    def set_pair(self, a: str, b: str, cov: float) -> None:
        key = tuple(sorted((a, b)))
        if not math.isfinite(cov):
            raise ValueError(f"{a}、{b} 的协方差必须为有限数值")
        if key in self.pairs and not math.isclose(self.pairs[key], cov, rel_tol=_ROUNDING_TOL):
            raise ValueError(f"{a}、{b} 的协方差声明冲突，矩阵必须对称")
        self.pairs[key] = cov

    def add_declared(self, entries: dict, names: dict[str, str]) -> None:
        if not isinstance(entries, dict):
            raise ValueError("协方差应为以“变量:变量”为键的字典")
        for pair, given in entries.items():
            symbols = [part.strip() for part in str(pair).replace(",", ":").split(":")]
            if len(symbols) != 2 or any(symbol not in names for symbol in symbols):
                raise ValueError(f"协方差 {pair} 必须引用已知的基础测量、常量或拟合参数")
            a, b = (names[symbol] for symbol in symbols)
            left, right = self.sources[a], self.sources[b]
            try:
                if isinstance(given, dict):
                    explicit = parse_unit(str(given["unit"]))
                    u_left, u_right = parse_unit(left.unit), parse_unit(right.unit)
                    if not explicit or not u_left or not u_right or explicit.dims != tuple(
                        x + y for x, y in zip(u_left.dims, u_right.dims)
                    ):
                        raise ValueError("单位须为两个变量的单位乘积")
                    scale = explicit.scale_to_si / (u_left.scale_to_si * u_right.scale_to_si)
                    cov = float(given["value"]) * scale
                else:
                    cov = float(given) * left.input_scale * right.input_scale
            except (TypeError, ValueError, KeyError, OverflowError) as exc:
                raise ValueError(f"协方差 {pair} 的数值或单位无效：{exc}") from exc
            self.set_pair(a, b, cov)

    def validate(self) -> None:
        for name, source in self.sources.items():
            if source.standard is not None and (not math.isfinite(source.standard) or source.standard < 0):
                raise ValueError(f"{name} 的标准不确定度必须为有限非负数")
        involved = sorted({name for pair in self.pairs for name in pair
                           if (self.sources[name].standard or 0) > 0})
        indices = {name: i for i, name in enumerate(involved)}
        correlation = np.eye(len(involved))
        for (a, b), cov in self.pairs.items():
            ua, ub = self.sources[a].standard, self.sources[b].standard
            if ua is None or ub is None:
                raise ValueError(f"{a}、{b} 的协方差缺少标准不确定度依据")
            if not ua or not ub:
                if cov:
                    raise ValueError(f"{a}、{b} 中有零方差量，其协方差必须为零")
                continue
            rho = (cov / ua) / ub
            if not math.isfinite(rho) or abs(rho) > 1 + _ROUNDING_TOL:
                raise ValueError(f"{a}、{b} 的协方差超过标准不确定度乘积")
            if a == b and not math.isclose(rho, 1, rel_tol=_ROUNDING_TOL):
                raise ValueError(f"{a} 的协方差对角项必须等于其方差")
            correlation[indices[a], indices[b]] = correlation[indices[b], indices[a]] = rho
        if len(involved):
            eig = np.linalg.eigvalsh(correlation)
            if eig[0] < -_ROUNDING_TOL * max(1, len(involved), float(eig[-1])):
                raise ValueError("相关矩阵不为半正定，请核对全部协方差")

    def cross_terms(self, left: dict[str, float], right: dict[str, float]) -> list[float]:
        def term(a: str, x: float, b: str, y: float) -> float:
            if a == b:
                sigma = float(self.sources[a].standard)
                return (x * sigma) * (y * sigma)
            return x * self.pairs.get(tuple(sorted((a, b))), 0.0) * y

        return [term(a, x, b, y) for a, x in left.items() for b, y in right.items() if x and y]

    def standard(self, gradient: dict[str, float]) -> float:
        terms = self.cross_terms(gradient, gradient)
        if any(not math.isfinite(term) for term in terms):
            raise ValueError("合成方差出现非有限项")
        variance = math.fsum(terms)
        if variance < -_ROUNDING_TOL * max(1, len(gradient)) * math.fsum(map(abs, terms)):
            raise ValueError("合成方差为负，请核对协方差")
        return math.sqrt(max(0.0, variance))
