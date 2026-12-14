"""
结构化实验报告 Markdown 草稿生成与渲染前铁面一致性审计闸门 (Report Builder & Validator)

核心职责（v0.5.0）：
1. generate_report_draft():
   直接读取确定性的 `analysis_summary.json` 生成精简 Markdown（附不可见 `<!-- hwlab:val ... -->` 溯源锚点）：
   - 精简 1–3 部分；4–6 部分严格呈现代入数值、不确定度合成占比与图表贴图位；
   - 如实写明异常值处理方式、未知的不确定度和课程明确忽略的 B 类分量；
   - 严禁脑补：任何 `MISSING` 数据显式插入 `【数据缺失待补充：...】` 并阻止误交付。
2. validate_report():
   在渲染手写 PDF 前执行结构化一致性和质量审计（返回向后兼容字段 + 统一 IssueManager 输出）：
   - 缺测/未填占位符拦截；
   - 结构化正文数值+单位解析与 `analysis_summary.json` 一致性核对（拒绝简单子串假阳性）；
   - `experiment_state.json` 过期产物（上游修改未重算）与未解决 Blocker/Confirmation 阻断；
   - 引用图表 PNG 真实存在且非空检查；
   - LaTeX 公式配对与内部中文违禁检查；
   - 渲染前亲笔/AI 缓存字形覆盖率与未收录符号 `missing_symbols` 预检（严禁静默吞异常）。
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from hwlab.config import ProfileConfig, is_cjk
from hwlab.experiment.issues import (
    SEVERITY_BLOCKER,
    SEVERITY_CONFIRMATION,
    SEVERITY_SUGGESTION,
    IssueManager,
)
from hwlab.experiment.units import dimensions_compatible, parse_unit
from hwlab.experiment.uncertainty import UNCERTAINTY_MODEL_VERSION
from hwlab.glyph.pool import GlyphPool


def _safe_html_attr(val: Any) -> str:
    return str(val or "").replace("--", "-").replace(">", "").replace('"', "'").strip()


def generate_report_draft(
    summary_or_path: Union[Dict[str, Any], str, Path],
    out_md: Union[str, Path],
    figures: Optional[Sequence[Dict[str, str]]] = None,
    experiment_meta: Optional[Dict[str, Any]] = None,
    include_sections_1_to_3: bool = True,
) -> Dict[str, Any]:
    """基于 analysis_summary.json 生成可编辑、数值可追溯的标准实验报告 Markdown 草稿。"""
    if isinstance(summary_or_path, dict):
        summary = summary_or_path
    else:
        summary = json.loads(Path(summary_or_path).resolve().read_text(encoding="utf-8-sig"))

    meta = dict(experiment_meta or {})
    title = str(meta.get("title") or summary.get("title") or "大学物理实验")
    spec_hash = _safe_html_attr(summary.get("spec_hash") or "")
    lines: List[str] = [f"# {title}\n"]
    if spec_hash:
        lines.append(f"<!-- hwlab:meta spec_hash={spec_hash} -->\n")

    if include_sections_1_to_3:
        purpose = str(meta.get("purpose") or "").strip() or "【待补充：用 2–3 句写明本实验测量对象与验证的物理规律】"
        principle = str(meta.get("principle") or "").strip() or "【待补充：核心实验模型与关键物理公式（1–3 句）】"
        instruments = str(meta.get("instruments") or "").strip() or "【待补充：核心仪器名称与最小分度值/精度】"
        steps = meta.get("steps") or ["【待补充：提炼 3–5 条关键测量步骤与核心参数范围】"]

        lines.append("## 一、实验目的\n")
        lines.append(f"{purpose}\n")
        lines.append("## 二、实验原理\n")
        lines.append(f"{principle}\n")
        lines.append("## 三、实验仪器与简明内容\n")
        lines.append(f"- **主要仪器**：{instruments}")
        for idx, st in enumerate(steps, 1):
            lines.append(f"- **步骤 {idx}**：{st}")
        lines.append("")

    # 四、数据记录与处理
    lines.append("## 四、数据记录与处理\n")

    fig_list = list(figures or [])
    if fig_list:
        fig_tags = "、".join(f"`{f['name']}`" for f in fig_list if f.get("name"))
        if fig_tags:
            lines.append(f"> 【贴图位置】{fig_tags}。\n")
        for f in fig_list:
            if f.get("name"):
                lines.append(f"![{f.get('caption') or f['name']}]({f['name']})\n")

    if summary.get("measurements"):
        lines.append("### 1. 直接测量量与不确定度\n")
        for m in summary["measurements"]:
            sym, unit = m["symbol"], m.get("unit") or ""
            if m.get("status") == "MISSING":
                lines.append(f"- **{m['name']} ${sym}$**：【数据缺失待补充：{sym} 原始测量值缺失（MISSING）】")
            else:
                out_note = ""
                if m.get("outliers"):
                    comp = m.get("outlier_comparison") or {}
                    wo_fmt = (comp.get("without_outliers") or {}).get("formatted")
                    if m.get("outlier_excluded"):
                        out_note = f"（已按确认决定剔除 {len(m['outliers'])} 个异常点，原始全样本均值={m['raw_mean']:.5g}）"
                    else:
                        out_note = (
                            f"（检测到 {len(m['outliers'])} 个疑似异常点，当前保留全部数据；"
                            + (f"若剔除则为 {wo_fmt}" if wo_fmt else "待确认是否剔除")
                            + "）"
                        )
                part_note = f"（存在 {len(m['missing_indices'])} 处缺测）" if m.get("missing_indices") else ""
                unit_tex = f"\\text{{ {unit}}}" if unit else ""
                if m.get("u_c") is None:
                    reason = "缺少可用分量" if m.get("u_b") is not None else "缺少仪器误差或分度值"
                    lines.append(
                        f"- **{m['name']} ${sym}$**：均值 ${m['mean']:.10g}{unit_tex}$。"
                        f"【不确定度待补充：{reason}】。{out_note}{part_note}"
                    )
                    continue
                type_a = f"$u_A={m['u_a']:.4g}$" if m.get("u_a") is not None else "单次读数，A 类无法由样本估计"
                source = (m.get("provenance") or {}).get("inst_source", "")
                inst_note = f"（{source}）" if "明确忽略" in source else ""
                lines.append(
                    f"- **{m['name']} ${sym}$**：有效测量 $n={m['n_used']}$ 次，"
                    f"均值与不确定度为 ${sym} = {m['formatted']}{unit_tex}$"
                    f"（{type_a}，$u_B={m['u_b']:.4g}$，$u_c={m['u_c']:.4g}$）。{inst_note}{out_note}{part_note}"
                )
                lines.append(
                    f"<!-- hwlab:val symbol=\"{_safe_html_attr(sym)}\" value={m['mean']:.10g} "
                    f"unc={m['u_c']:.10g} unit=\"{_safe_html_attr(unit)}\" -->"
                )
        lines.append("")

    if summary.get("fits"):
        lines.append("### 2. 曲线拟合结果\n")
        for f_res in summary["fits"]:
            st = f_res.get("status")
            if st in ("MISSING", "ERROR"):
                lines.append(f"- **{f_res['name']}**：【数据缺失待补充：{f_res['name']} 拟合未完成（{st}）】")
            else:
                lines.append(
                    f"- **{f_res['name']}**：拟合方程 ${f_res['equation_text']}$，"
                    f"相关系数平方 $R^2 = {f_res['r_squared_str']}$，"
                    f"斜率 $k = {f_res['formatted_slope']}$，截距 $b = {f_res['formatted_intercept']}$。"
                )
                lines.append(
                    f"<!-- hwlab:val symbol=\"{_safe_html_attr('fit:' + f_res['name'])}\" value={f_res['slope']:.10g} "
                    f"unc={float(f_res.get('slope_err') or 0.0):.10g} unit=\"{_safe_html_attr(f_res.get('slope_unit') or '')}\" -->"
                )
        lines.append("")

    if summary.get("derived"):
        lines.append("### 3. 间接测量结果与不确定度传递\n")
        for d in summary["derived"]:
            sym, unit = d["symbol"], d.get("unit") or ""
            st = d.get("status")
            if st in ("MISSING", "ERROR"):
                deps = "、".join(d.get("missing_dependencies") or [])
                detail = f"缺少依赖量 {deps}" if deps else "计算或量纲检查异常"
                lines.append(f"- **{d['name']} ${sym}$**：【数据缺失待补充：{detail}（{st}）】")
            elif d.get("u_c") is None:
                unit_tex = f"\\text{{ {unit}}}" if unit else ""
                lines.append(
                    f"- **{d['name']} ${sym}$**：公式 `{d['expr']}` 给出名义值 ${d['value']:.10g}{unit_tex}$。"
                    "【不确定度待补充：检查输入依据与协方差】。"
                )
            else:
                rel_s = f"{d['rel_uncertainty']*100:.2f}%" if d.get("rel_uncertainty") is not None else "-"
                contrib_s = "，".join(
                    f"${c['var']}$ 贡献 {c['variance_share']*100:.1f}%"
                    for c in (d.get("contributions") or [])[:3]
                    if c.get("variance_share") is not None
                )
                unit_tex = f"\\text{{ {unit}}}" if unit else ""
                lines.append(f"- 计算公式：`{d['expr']}`")
                lines.append(
                    f"- 最终结果：${sym} = {d['formatted']}{unit_tex}$，相对不确定度 $E = {rel_s}$。"
                )
                lines.append(
                    f"<!-- hwlab:val symbol=\"{_safe_html_attr(sym)}\" value={d['value']:.10g} "
                    f"unc={d['u_c']:.10g} unit=\"{_safe_html_attr(unit)}\" -->"
                )
                if contrib_s:
                    lines.append(f"- 不确定度来源占比：{contrib_s}。")
                elif (d.get("provenance") or {}).get("covariance_terms"):
                    lines.append("- 合成方差已计入相关输入的协方差交叉项。")
                if d.get("relative_error_vs_ref") is not None:
                    lines.append(
                        f"- 与参考值 ${d['reference_value']}$ 相比，相对偏差为 ${abs(d['relative_error_vs_ref'])*100:.2f}\\%$。"
                    )
        lines.append("")

    # 五、结果分析与拓展讨论
    lines.append("## 五、结果分析与拓展讨论\n")
    analysis_notes = meta.get("analysis_notes") or []
    if analysis_notes:
        for n in analysis_notes:
            lines.append(f"- {n}")
    else:
        top_errs = []
        for d in summary.get("derived") or []:
            c0 = next((c for c in d.get("contributions") or [] if c.get("variance_share") is not None), None)
            if c0 is not None:
                top_errs.append(f"{d['symbol']} 的最主要误差源为 {c0['var']}（方差贡献 {c0['variance_share']*100:.1f}%）")
        hint = "；".join(top_errs) if top_errs else "结合主要误差贡献分量分析物理原因与操作改进措施"
        lines.append(f"- **误差分析与改进**：{hint}。")
    lines.append("")

    # 六、思考题
    questions = meta.get("questions") or []
    if questions:
        lines.append("## 六、思考题\n")
        for q in questions:
            lines.append(f"- {q}")
        lines.append("")

    out_p = Path(out_md).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines)
    out_p.write_text(text, encoding="utf-8")
    return {
        "md_path": str(out_p),
        "title": title,
        "spec_hash": spec_hash or None,
        "summary_status": summary.get("status"),
        "missing_items": summary.get("missing_items") or [],
        "bytes": out_p.stat().st_size,
    }


# ===================== 结构化正文赋值与溯源锚点解析 =====================

def _normalize_math_tokens(text: str) -> str:
    from hwlab.render.math_ast import LATEX_MACROS

    def greek(match: re.Match) -> str:
        macro = match[0]
        char = LATEX_MACROS.get(macro, "")
        return char if re.fullmatch(r"[Α-Ωα-ωϕϵϑϱϖϰ]", char) else macro

    # Keep distinct glyphs while matching legacy names in numerical claims.
    text = text.replace(r"\,", " ")
    unit = r"\\(?:mathrm|text)\s*\{([^{}]+)\}(?:\s*\^\s*(?:\{([-+]?\d+)\}|(\d)))?"

    def join_units(match):
        factors = []
        for label, power, digit in re.findall(unit, match[0]):
            factors.append(label.strip() + ("^" + (power or digit) if power or digit else ""))
        return r"\text{" + "*".join(factors) + "}"

    text = re.sub(r"(?:" + unit + r"(?:[ \t]*(?=\\(?:mathrm|text))|))+", join_units, text)
    text = re.sub(r"\\[A-Za-z]+", greek, text)
    text = text.translate(str.maketrans("ϕϵϑϱϖϰ", "φεθρπκ"))
    text = re.sub(r"Δ[ \t]+(?=[Α-Ωα-ω])", "Δ", text)
    text = re.sub(r"_\{(\d+)\}", r"_\1", text)
    return re.sub(r"\^\s*(?:\{\s*\\circ\s*\}|\\circ(?![A-Za-z]))", "°", text)


def _parse_report_claims(text: str) -> Dict[str, List[Dict[str, Any]]]:
    """
    从 Markdown 中结构化提取两类声明：
    1) prose 声明：`E = (2.01 ± 0.04) × 10^11 Pa` / `$d = 0.502 ± 0.003\\text{ mm}$` / `k = 0.000212`
    2) meta_anchor 声明：`<!-- hwlab:val symbol="E" value=... unc=... unit="Pa" -->`
    返回 symbol -> list of claims。
    """
    claims: Dict[str, List[Dict[str, Any]]] = {}

    def _add(sym: str, val: float, unit: str, source: str, line_no: int) -> None:
        claims.setdefault(_normalize_math_tokens(sym), []).append(
            {"symbol": sym, "value": float(val), "unit": unit.strip(), "source": source, "line": line_no}
        )

    # 先提取 HTML 结构化锚点
    anchor_re = re.compile(
        r'<!--\s*hwlab:val\s+symbol="([^"]+)"\s+value=([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)'
        r'(?:\s+unc=([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?))?(?:\s+unit="([^"]*)")?\s*-->'
    )
    meta_hash_match = re.search(r'<!--\s*hwlab:meta\s+spec_hash=([A-Za-z0-9]+)\s*-->', text)
    if meta_hash_match:
        claims.setdefault("__meta_spec_hash__", []).append({"spec_hash": meta_hash_match.group(1)})

    for line_no, raw_ln in enumerate(text.splitlines(), 1):
        for am in anchor_re.finditer(raw_ln):
            _add(am.group(1), float(am.group(2)), am.group(4) or "", "anchor", line_no)

        clean_ln = _normalize_math_tokens(anchor_re.sub("", raw_ln).strip())
        if not clean_ln or clean_ln.startswith("<!--"):
            continue
        # 仅解析声明物理结果行的赋值形式，避开数学通用表达式 (如 y = kx + b)
        # 匹配形如：E = (1.99 ± 0.04) × 10^{11} \text{ Pa} 或 T = 2.005 \pm 0.001 s 或 k = 0.0002122
        assign_pat = re.compile(
            r"(?<![A-Za-zΑ-Ωα-ω0-9_\\])([A-Za-zΑ-Ωα-ω][A-Za-zΑ-Ωα-ω0-9_]{0,31})\s*=\s*"
            r"\(?\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"
            r"(?:\s*(?:±|\\pm)\s*\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)?\s*\)?"
            r"(?:\s*(?:×|x|\\times|\*)\s*10\^\{?([+-]?\d+)\}?)?"
            r"(?:\s*\\text\{\s*([^}]+)\s*\}|\s*(?:\\,\s*)?([A-Za-zΩμ°/][A-Za-z0-9Ωμ°/\^\-·]{0,10})(?![A-Za-z0-9_]|\s*=))?"
        )
        for m in assign_pat.finditer(clean_ln):
            sym = m.group(1)
            # 排除常见无关缩写与普通函数变量 y/x 通用方程或相对误差 E = xx%
            after_pos = m.end(2)
            tail_slice = clean_ln[after_pos : after_pos + 4]
            if tail_slice.lstrip().startswith(("%", r"\%", "x", "X", "*x")):
                continue
            if sym in ("n", "x", "y", "a", "b") and clean_ln[m.start() :].startswith(f"{sym} =") and ("次" in clean_ln[m.end(2):m.end(2)+4]):
                continue
            try:
                base_val = float(m.group(2))
                exp_10 = int(m.group(3)) if m.group(3) else 0
                val = base_val * (10.0 ** exp_10)
            except ValueError:
                continue
            unit = (m.group(4) or m.group(5) or "").strip()
            # 忽略如 "n = 5 次" 这类非物理量赋值的中文后缀
            if not unit and re.match(r"^\s*(?:次|组|个|点|页)", clean_ln[m.end(2) :]):
                continue
            if math.isfinite(val):
                _add(sym, val, unit, "prose", line_no)

    return claims


def _numbers_consistent(claimed: float, target: float, decimals: int = 0) -> bool:
    if not (math.isfinite(claimed) and math.isfinite(target)):
        return False
    abs_diff = abs(claimed - target)
    round_tol = 1.6 * (10.0 ** (-decimals)) if decimals > 0 else 0.0
    rel_tol = 0.02 * max(abs(target), 1e-15)
    # 兼容直接按 .4g 科学计数展示时的修约
    return abs_diff <= max(round_tol, rel_tol, 1e-9)


def _units_consistent(claimed_unit: str, expected_unit: str) -> bool:
    if not claimed_unit or not expected_unit:
        return True
    claimed_unit = _normalize_math_tokens(claimed_unit).strip()
    expected_unit = _normalize_math_tokens(expected_unit).strip()
    if claimed_unit == expected_unit:
        return True
    u1 = parse_unit(claimed_unit)
    u2 = parse_unit(expected_unit)
    if u1 is None or u2 is None:
        return claimed_unit.strip().lower() == expected_unit.strip().lower()
    if {claimed_unit, expected_unit} & {"°", "deg", "度"}:
        return {claimed_unit, expected_unit} <= {"°", "deg", "度"}
    return dimensions_compatible(u1.dims, u2.dims) and math.isclose(u1.scale_to_si, u2.scale_to_si)


# ===================== 渲染前铁面一致性审计闸门 =====================

def _find_existing_figure(ref_name: str, search_dirs: Sequence[Path]) -> Optional[Path]:
    raw = Path(ref_name)
    if raw.is_absolute() and raw.exists() and raw.is_file():
        return raw
    for d in search_dirs:
        cand = (d / ref_name).resolve()
        if cand.exists() and cand.is_file() and cand.stat().st_size > 100:
            return cand
        cand2 = (d / raw.name).resolve()
        if cand2.exists() and cand2.is_file() and cand2.stat().st_size > 100:
            return cand2
    return None


def validate_report(
    md_path: Union[str, Path],
    summary_path: Optional[Union[str, Path]] = None,
    profile_path: Optional[Union[str, Path]] = None,
    images_dir: Optional[Union[str, Path]] = None,
    state_path: Optional[Union[str, Path]] = None,
    include_workflow_issues: bool = True,
) -> Dict[str, Any]:
    """
    手写渲染前的铁面一致性与质量审计闸门（v0.5.0）：
    1. 拦截残留 `MISSING` / `待补充` / `TODO` / `FIXME` 占位符；
    2. 结构化提取正文物理量数值与单位，核对与 `analysis_summary.json` 真理源的一致性（拒绝简单子串假阳性）；
    3. 检查上游 `experiment_state.json` 是否存在过期分析产物或未解决的 Blocker / Confirmation；
    4. 核对正文引用的图表 PNG 是否全部真实存在且非空；
    5. 检查 LaTeX `$...$` 配对与是否误含裸中文；
    6. 预检文档全部字符的字库覆盖率（严禁静默吞异常：配置或字库加载失败直接判定 Blocker）。
    """
    from hwlab.render.engine import collect_document_chars
    from hwlab.render.markdown_parser import parse_markdown

    mp = Path(md_path).resolve()
    if not mp.exists():
        raise FileNotFoundError(f"未找到待检查的 Markdown 报告: {mp}")
    text = mp.read_text(encoding="utf-8-sig")

    issue_mgr = IssueManager()
    errors: List[str] = []
    warnings: List[str] = []

    def _add_err(code: str, title: str, msg: str, stage: str = "validate", evidence: Optional[Dict[str, Any]] = None, ref: str = "") -> None:
        errors.append(msg)
        issue_mgr.add(
            stage=stage,
            code=code,
            severity=SEVERITY_BLOCKER,
            title=title,
            message=msg,
            evidence=evidence,
            suggested_action="请修复该阻塞问题并重新校验后再执行手写渲染。",
            requires_user=True,
            source_reference=ref or f"validate:{code}",
        )

    def _add_warn(
        code: str,
        title: str,
        msg: str,
        stage: str = "validate",
        severity: str = SEVERITY_SUGGESTION,
        evidence: Optional[Dict[str, Any]] = None,
        ref: str = "",
    ) -> None:
        warnings.append(msg)
        issue_mgr.add(
            stage=stage,
            code=code,
            severity=severity,
            title=title,
            message=msg,
            evidence=evidence,
            requires_user=(severity == SEVERITY_CONFIRMATION),
            source_reference=ref or f"validate:{code}",
        )

    from hwlab.render.math_ast import math_diagnostics
    for problem in math_diagnostics(text):
        _add_err("UNSUPPORTED_MATH", "手写排版需要调整", f"第 {problem['line']} 行：{problem['message']}",
                 evidence=problem, ref=f"math:{problem['line']}")

    # 1. 缺测与未填占位符检查
    placeholders = re.findall(r"(MISSING|待补充|TODO|FIXME)", text)
    if placeholders:
        _add_err(
            code="UNRESOLVED_PLACEHOLDERS",
            title="报告包含未处理的缺测或待补充标记",
            msg=f"报告中仍包含未处理的缺测/占位标记 ({len(placeholders)} 处): {', '.join(sorted(set(placeholders)))}",
            evidence={"markers": sorted(set(placeholders)), "count": len(placeholders)},
        )

    # 2. 结构化真理源与状态文件一致性校验
    summary_matched: List[str] = []
    summary_missing: List[str] = []
    claims = _parse_report_claims(text)
    loaded_summary: Optional[Dict[str, Any]] = None

    # 自动发现同工作区下的 experiment_state.json（由 Workflow 自身调用时显式关闭，避免读到更新前旧状态）
    eff_state_path: Optional[Path] = Path(state_path).resolve() if state_path else None
    if include_workflow_issues and eff_state_path is None:
        for cand in (mp.parent / "experiment_state.json", mp.parent / "output" / "experiment_state.json", mp.parent.parent / "experiment_state.json"):
            if cand.exists():
                eff_state_path = cand
                break

    if include_workflow_issues and eff_state_path is not None and eff_state_path.exists():
        try:
            st_data = json.loads(eff_state_path.read_text(encoding="utf-8-sig"))
            # 仅继承上游采集/分析阶段未决的 blocker / confirmation，避免把本轮即将重算的校验 stage 旧问题回环锁定
            wf_mgr = IssueManager(st_data.get("issues") or [])
            for it in wf_mgr.sorted_issues(only_open=True):
                if it.stage in ("validate", "report", "plot", "glyphs", "render"):
                    continue
                if it.severity == SEVERITY_BLOCKER:
                    _add_err(
                        code=it.code,
                        title=it.title,
                        msg=f"上游工作流存在未解决的阻断问题 [{it.id}]: {it.message}",
                        stage=it.stage,
                        evidence=it.evidence,
                        ref=it.source_reference or it.id,
                    )
                elif it.severity == SEVERITY_CONFIRMATION:
                    _add_err(
                        code=it.code,
                        title=it.title,
                        msg=f"上游存在待学生确认事项 [{it.id}]: {it.message}",
                        stage=it.stage,
                        evidence=it.evidence,
                        ref=it.source_reference or it.id,
                    )
            arts = st_data.get("artifacts") or {}
            if (arts.get("summary") or {}).get("stale") or (arts.get("report") or {}).get("stale"):
                _add_err(
                    code="STALE_ANALYSIS_ARTIFACT",
                    title="实验数据已修改，分析结果或报告已过期",
                    msg="检测到原始规格变更后尚未完成最新重算或重新生成报告，禁止使用过期产物渲染 PDF。",
                    stage="validate",
                    evidence={"spec_hash": st_data.get("spec_hash")},
                    ref="state:stale",
                )
        except Exception as exc:
            _add_err(
                code="STATE_FILE_CORRUPTED",
                title="工作流状态文件读取失败",
                msg=f"无法读取工作流状态文件 {eff_state_path}: {exc}",
                ref="state:load",
            )

    if summary_path is not None:
        sp = Path(summary_path).resolve()
        if not sp.exists():
            _add_err(
                code="MISSING_ANALYSIS_SUMMARY",
                title="缺失数值真理源文件",
                msg=f"找不到关联的 analysis_summary.json: {sp}",
                ref="summary:missing",
            )
        else:
            loaded_summary = json.loads(sp.read_text(encoding="utf-8-sig"))
            if loaded_summary.get("spec_hash") and loaded_summary.get("uncertainty_model_version") != UNCERTAINTY_MODEL_VERSION:
                _add_err("OUTDATED_UNCERTAINTY_MODEL", "分析摘要需要重新计算",
                         "计算模型已更新，请重新分析并核对报告，再重新定稿。")
            if any(item.get("status") == "incomplete_uncertainty"
                   for key in ("measurements", "derived") for item in loaded_summary.get(key, [])):
                _add_err("INCOMPLETE_UNCERTAINTY", "分析结果缺少不确定度依据",
                         "请补充已测得的仪器依据或明确课程约定，然后重新分析。")
            # 若草稿中带有 meta spec_hash 锚点，校验是否与当前 summary 一致
            meta_claims = claims.get("__meta_spec_hash__") or []
            if meta_claims and loaded_summary.get("spec_hash"):
                md_hash = meta_claims[0].get("spec_hash")
                if md_hash != loaded_summary["spec_hash"]:
                    _add_err(
                        code="STALE_REPORT_SPEC_HASH",
                        title="报告草稿与最新分析摘要版本不一致",
                        msg=f"报告标注的数据哈希 ({md_hash[:10]}...) 已过期，最新 analysis_summary.json 为 ({loaded_summary['spec_hash'][:10]}...)。",
                        ref="summary:hash_mismatch",
                    )

            # 继承 summary 中的 blocker / confirmation（若尚无 state 文件覆盖已决状态）
            if eff_state_path is None or not eff_state_path.exists():
                sum_mgr = IssueManager(loaded_summary.get("issues") or [])
                for it in sum_mgr.sorted_issues(only_open=True):
                    if it.severity in (SEVERITY_BLOCKER, SEVERITY_CONFIRMATION):
                        _add_err(
                            code=it.code,
                            title=it.title,
                            msg=f"数据分析阶段存在未解决项 [{it.code}]: {it.message}",
                            stage=it.stage,
                            evidence=it.evidence,
                            ref=it.source_reference or it.id,
                        )
            if loaded_summary.get("status") in ("incomplete", "error"):
                _add_err(
                    code="INCOMPLETE_ANALYSIS_SUMMARY",
                    title="数据分析未就绪",
                    msg=f"数据源处于 {loaded_summary.get('status')} 状态: {loaded_summary.get('missing_items') or loaded_summary.get('diagnostics')[:2]}",
                    ref="summary:status",
                )

            # 核对直接测量量（结构化赋值校验，非简单子串）
            for item in (loaded_summary.get("measurements") or []):
                sym = str(item.get("symbol") or "")
                if item.get("status") == "MISSING" or item.get("mean") is None:
                    continue
                target_v = float(item["mean"])
                decimals = int(item.get("decimals") or 0)
                exp_unit = str(item.get("unit") or "")
                sym_claims = claims.get(_normalize_math_tokens(sym)) or []
                prose_claims = [c for c in sym_claims if c["source"] == "prose"]
                check_pool = prose_claims if prose_claims else sym_claims
                if check_pool:
                    bad = [c for c in check_pool if not _numbers_consistent(c["value"], target_v, decimals)]
                    unit_bad = [c for c in check_pool if c.get("unit") and not _units_consistent(c["unit"], exp_unit)]
                    if bad:
                        _add_err(
                            code="REPORT_VALUE_MISMATCH",
                            title=f"测量量 {sym} 正文数值与计算结果不一致",
                            msg=f"报告中 {sym} 声明为 {bad[0]['value']:g}，与真理源修约值 {item['value_str']} ({target_v:g}) 冲突。",
                            stage="report",
                            evidence={"symbol": sym, "claimed": bad[0]["value"], "expected": target_v},
                            ref=f"report:meas:{sym}",
                        )
                        summary_missing.append(f"{sym}={item['value_str']}")
                    elif unit_bad:
                        _add_err(
                            code="REPORT_UNIT_MISMATCH",
                            title=f"测量量 {sym} 单位与计算结果不一致",
                            msg=f"报告中 {sym} 单位写为 '{unit_bad[0]['unit']}'，与计算单位 '{exp_unit}' 量纲不兼容。",
                            stage="report",
                            ref=f"report:unit:{sym}",
                        )
                    else:
                        summary_matched.append(f"{sym}={item['value_str']}")
                elif str(item.get("value_str") or "") in text:
                    summary_matched.append(f"{sym}={item['value_str']}")
                else:
                    _add_warn(
                        code="MEASUREMENT_OMITTED",
                        title=f"直接测量量 {sym} 未在正文中明确写出",
                        msg=f"直接测量量 {sym} 的修约值 {item.get('value_str')} 未在报告正文出现",
                        ref=f"report:meas:{sym}",
                    )

            # 核对拟合项（斜率）
            for f_res in (loaded_summary.get("fits") or []):
                if f_res.get("status") in ("MISSING", "ERROR"):
                    continue
                fname = str(f_res["name"])
                sv = str(f_res.get("slope_value_str") or "")
                target_k = float(f_res["slope"])
                k_claims = (claims.get(f"fit:{fname}") or []) + [c for c in (claims.get("k") or []) if c["source"] == "prose"]
                prose_k = [c for c in (claims.get("k") or []) if c["source"] == "prose"]
                pool_k = prose_k if prose_k else k_claims
                if pool_k and any(_numbers_consistent(c["value"], target_k, 0) for c in pool_k):
                    summary_matched.append(f"fit:{fname}")
                elif sv and sv in text:
                    summary_matched.append(f"fit:{fname}")
                else:
                    _add_warn(
                        code="FIT_OMITTED",
                        title=f"拟合斜率未在正文中体现",
                        msg=f"拟合项 {fname} 的斜率值 {sv} 未在报告正文出现",
                        ref=f"report:fit:{fname}",
                    )

            # 核对核心间接导出量（强制检查，不允许假阳性子串放水！）
            for d in (loaded_summary.get("derived") or []):
                if d.get("status") in ("MISSING", "ERROR") or d.get("value") is None:
                    continue
                sym = str(d["symbol"])
                target_v = float(d["value"])
                decimals = int(d.get("decimals") or 0)
                exp_unit = str(d.get("unit") or "")
                sym_claims = claims.get(_normalize_math_tokens(sym)) or []
                prose_claims = [c for c in sym_claims if c["source"] == "prose"]
                # 只要正文中出现了该符号的赋值声明，就绝不参考注释锚点放水，严格按正文校验！
                check_pool = prose_claims if prose_claims else sym_claims
                if not check_pool:
                    _add_err(
                        code="REPORT_VALUE_MISSING",
                        title=f"核心间接结果 {sym} 缺失",
                        msg=f"核心间接结果 {sym} = {d.get('formatted')} 未在报告正文中结构化体现。",
                        stage="report",
                        evidence={"symbol": sym, "expected": d.get("formatted")},
                        ref=f"report:derived:{sym}",
                    )
                    summary_missing.append(f"{sym}={d.get('value_str')}")
                    continue

                bad = [c for c in check_pool if not _numbers_consistent(c["value"], target_v, decimals)]
                unit_bad = [c for c in check_pool if c.get("unit") and not _units_consistent(c["unit"], exp_unit)]
                if bad:
                    _add_err(
                        code="REPORT_VALUE_MISMATCH",
                        title=f"核心间接结果 {sym} 正文数值冲突",
                        msg=f"报告正文中 {sym} 写为 {bad[0]['value']:g}，与最新计算真理源 {d.get('formatted')} ({target_v:g}) 不一致！",
                        stage="report",
                        evidence={"symbol": sym, "claimed": bad[0]["value"], "expected": target_v},
                        ref=f"report:derived:{sym}",
                    )
                    summary_missing.append(f"{sym}={d.get('value_str')}")
                elif unit_bad:
                    _add_err(
                        code="REPORT_UNIT_MISMATCH",
                        title=f"核心间接结果 {sym} 单位冲突",
                        msg=f"报告正文中 {sym} 单位写为 '{unit_bad[0]['unit']}'，与期望单位 '{exp_unit}' 量纲不兼容！",
                        stage="report",
                        ref=f"report:derived_unit:{sym}",
                    )
                    summary_missing.append(f"{sym}={d.get('value_str')}")
                else:
                    summary_matched.append(f"{sym}={d.get('value_str')}")

    # 3. 引用图表存在性检查
    search_dirs: List[Path] = []
    if images_dir:
        search_dirs.append(Path(images_dir).resolve())
    search_dirs.extend([mp.parent, mp.parent / "figures", mp.parent / "output", mp.parent.parent / "figures"])
    img_refs = re.findall(r"!\[[^\]]*\]\(([^)\n]+)\)", text)
    missing_imgs: List[str] = []
    verified_imgs: List[str] = []
    for ref in img_refs:
        r_clean = ref.strip()
        if r_clean.startswith(("http://", "https://")):
            continue
        if _find_existing_figure(r_clean, search_dirs) is None:
            missing_imgs.append(r_clean)
        else:
            verified_imgs.append(r_clean)
    if missing_imgs:
        _add_err(
            code="MISSING_FIGURE_FILE",
            title="嵌入图表文件缺失或为空",
            msg=f"以下嵌入图片文件不存在或为空: {', '.join(missing_imgs)}",
            stage="plot",
            evidence={"missing_images": missing_imgs},
            ref="report:images",
        )

    # 4. LaTeX 公式配对与裸中文检查
    for line_no, raw_ln in enumerate(text.splitlines(), 1):
        stripped = raw_ln.strip()
        if stripped.startswith(("```", "<!--")):
            continue
        cleaned_ln = stripped.replace(r"\$", "").replace("$$", "")
        if cleaned_ln.count("$") % 2 != 0:
            _add_err(
                code="UNPAIRED_LATEX_DOLLAR",
                title="数学公式分隔符未成对",
                msg=f"第 {line_no} 行存在未成对的 `$` 数学分隔符",
                stage="validate",
                ref=f"latex:line:{line_no}",
            )
        for m in re.finditer(r"\$([^$\n]+)\$", cleaned_ln):
            inner = m.group(1)
            without_text = re.sub(r"\\text\{[^}]*\}", "", inner)
            if re.search(r"[\u4e00-\u9fff]", without_text):
                _add_warn(
                    code="LATEX_RAW_CJK",
                    title="公式内包含裸中文字符",
                    msg=f"第 {line_no} 行数学式 `${inner}$` 含裸中文，建议放入 \\text{{...}} 或使用英文下标",
                    ref=f"latex:cjk:{line_no}",
                )

    # 5. 渲染前字形覆盖率与缺失字符预检（严禁 try/except pass 静默吞异常！）
    blocks = parse_markdown(text, md_dir=mp.parent, embed_images=False)
    try:
        doc_chars = collect_document_chars(blocks, {})
    except (ValueError, RecursionError) as error:
        _add_err("MATH_PREFLIGHT_FAILED", "手写公式预检失败", str(error))
        doc_chars = []
    unique_cjk = sorted({c for c in doc_chars if is_cjk(c)})
    unique_other = sorted({c for c in doc_chars if not is_cjk(c) and not c.isspace()})

    glyph_cov: Dict[str, Any] = {
        "total_chars": len(doc_chars),
        "unique_cjk": len(unique_cjk),
        "unique_non_cjk": len(unique_other),
        "natural_available": False,
        "cached_cjk": 0,
        "missing_cjk_count": len(unique_cjk),
        "missing_symbols": [],
        "preflight_error": None,
    }
    try:
        profile = ProfileConfig.load(str(profile_path) if profile_path else None)
        if profile.paths.natural_index_path.exists():
            pool = GlyphPool(profile.paths, profile.model, stroke_weight=profile.render.stroke_weight)
            glyph_cov["natural_available"] = True
            _, tasks = pool.compute_variant_tasks(doc_chars)
            need_ai_cjk = {ch for ch, _ in tasks}
            glyph_cov["cached_cjk"] = len(unique_cjk) - len(need_ai_cjk)
            glyph_cov["missing_cjk_count"] = len(need_ai_cjk)
            miss_syms: List[str] = []
            for ch in unique_other:
                mapped = pool.CHAR_ALIAS.get(ch, ch)
                if ch in ("。", "、", "·", "•"):
                    continue
                if mapped not in pool.natural_chars and mapped not in pool.ai_cache:
                    miss_syms.append(ch)
            glyph_cov["missing_symbols"] = miss_syms
            if miss_syms:
                _add_warn(
                    code="MISSING_HANDWRITING_SYMBOLS",
                    title="存在未录入符号将触发楷体兜底",
                    msg=f"检测到 {len(miss_syms)} 个未收录非汉字/符号将使用系统楷体兜底: {''.join(miss_syms[:20])}",
                    stage="glyphs",
                    ref="glyphs:missing_symbols",
                )
        else:
            _add_warn(
                code="NATURAL_INDEX_NOT_FOUND",
                title="未找到个人亲笔字库索引",
                msg=f"当前配置下未检测到亲笔字库索引 ({profile.paths.natural_index_path})，渲染前请先采字。",
                stage="glyphs",
                ref="glyphs:natural_missing",
            )
    except Exception as exc:
        glyph_cov["preflight_error"] = str(exc)
        _add_err(
            code="GLYPH_PREFLIGHT_ERROR",
            title="手写字库预检失败",
            msg=f"手写字库或配置文件加载异常，已阻止继续渲染: {exc}",
            stage="glyphs",
            evidence={"exception": type(exc).__name__, "detail": str(exc)},
            ref="glyphs:preflight",
        )

    counts = issue_mgr.summary_counts()
    passed = (len(errors) == 0) and issue_mgr.can_render()

    return {
        "passed": passed,
        "can_render": passed,
        "md_path": str(mp),
        "errors": errors,
        "warnings": warnings,
        "issue_counts": counts,
        "issues": issue_mgr.to_dicts(),
        "checks": {
            "summary_matched": summary_matched,
            "summary_missing": summary_missing,
            "verified_images": verified_imgs,
            "missing_images": missing_imgs,
        },
        "glyph_coverage": glyph_cov,
    }
