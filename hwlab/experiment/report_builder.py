"""
结构化实验报告 Markdown 草稿生成与渲染前铁面一致性审计闸门 (Report Builder & Validator)

核心职责：
1. generate_report_draft():
   直接读取确定性的 `analysis_summary.json` 生成符合《线上提交报告一点通》规范的精简 Markdown：
   - 精简 1–3 部分；4–7 部分严格呈现代入数值、不确定度合成占比与图表贴图位；
   - 严禁脑补：任何 `MISSING` 数据显式插入 `【数据缺失待补充：...】` 并阻止误交付！
2. validate_report():
   在渲染手写 PDF 前执行五重确定性检查：
   - 缺测/未填占位符拦截；
   - Markdown 正文核心数值与 `analysis_summary.json` 一致性核对；
   - 引用图表 PNG 真实存在且非空检查；
   - LaTeX 公式配对与内部中文违禁检查；
   - 渲染前亲笔/AI 缓存字形覆盖率与未收录符号 `missing_symbols` 预检。
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Union

from hwlab.config import ProfileConfig, is_cjk
from hwlab.glyph.pool import GlyphPool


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
    lines: List[str] = [f"# {title}\n"]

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
                out_note = (
                    f"（已按离群准则剔除 {len(m['outliers'])} 个异常点，原始均值={m['raw_mean']:.5g}）"
                    if m.get("outliers") else ""
                )
                part_note = f"（存在 {len(m['missing_indices'])} 处缺测）" if m.get("missing_indices") else ""
                lines.append(
                    f"- **{m['name']} ${sym}$**：有效测量 $n={m['n_used']}$ 次，"
                    f"均值与不确定度为 ${sym} = {m['formatted']}\\text{{ {unit}}}$"
                    f"（$u_A={m['u_a']:.4g}$，$u_B={m['u_b']:.4g}$，$u_c={m['u_c']:.4g}$）。{out_note}{part_note}"
                )
        lines.append("")

    if summary.get("fits"):
        lines.append("### 2. 曲线拟合结果\n")
        for f_res in summary["fits"]:
            if f_res.get("status") == "MISSING":
                lines.append(f"- **{f_res['name']}**：【数据缺失待补充：拟合点不足（MISSING）】")
            else:
                lines.append(
                    f"- **{f_res['name']}**：线性拟合方程 ${f_res['equation_text']}$，"
                    f"相关系数平方 $R^2 = {f_res['r_squared_str']}$，"
                    f"斜率 $k = {f_res['formatted_slope']}$，截距 $b = {f_res['formatted_intercept']}$。"
                )
        lines.append("")

    if summary.get("derived"):
        lines.append("### 3. 间接测量结果与不确定度传递\n")
        for d in summary["derived"]:
            sym, unit = d["symbol"], d.get("unit") or ""
            if d.get("status") == "MISSING":
                deps = "、".join(d.get("missing_dependencies") or [])
                lines.append(f"- **{d['name']} ${sym}$**：【数据缺失待补充：缺少依赖量 {deps}（MISSING）】")
            else:
                rel_s = f"{d['rel_uncertainty']*100:.2f}%" if d.get("rel_uncertainty") is not None else "-"
                contrib_s = "，".join(
                    f"${c['var']}$ 贡献 {c['variance_share']*100:.1f}%"
                    for c in (d.get("contributions") or [])[:3]
                )
                lines.append(f"- 计算公式：`{d['expr']}`")
                lines.append(
                    f"- 最终结果：${sym} = {d['formatted']}\\text{{ {unit}}}$，相对不确定度 $E = {rel_s}$。"
                )
                if contrib_s:
                    lines.append(f"- 不确定度来源占比：{contrib_s}。")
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
            if d.get("contributions"):
                c0 = d["contributions"][0]
                top_errs.append(f"{d['symbol']} 的最主要误差源为 {c0['var']}（方差贡献 {c0['variance_share']*100:.1f}%）")
        hint = "；".join(top_errs) if top_errs else "结合主要误差贡献分量分析物理原因与操作改进措施"
        lines.append(f"- **误差分析与改进**：{hint}。")
    lines.append("")

    # 六、思考题 & 七、附件
    questions = meta.get("questions") or []
    if questions:
        lines.append("## 六、思考题\n")
        for q in questions:
            lines.append(f"- {q}")
        lines.append("")

    lines.append("## 七、附件\n")
    lines.append("- 附原始实验测量数据及教师签字记录。\n")

    out_p = Path(out_md).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines)
    out_p.write_text(text, encoding="utf-8")
    return {
        "md_path": str(out_p),
        "title": title,
        "summary_status": summary.get("status"),
        "missing_items": summary.get("missing_items") or [],
        "bytes": out_p.stat().st_size,
    }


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
) -> Dict[str, Any]:
    """
    手写渲染前的铁面一致性与字形覆盖率审计闸门：
    1. 拦截残留 `MISSING` / `待补充` / `TODO` 占位符（严禁带着未测数据蒙混出 PDF）；
    2. 核对核心结果数值与 `analysis_summary.json` 唯一真理源是否一致；
    3. 核对正文引用的图表 PNG 是否全部真实存在且非空；
    4. 检查 LaTeX `$...$` 配对与是否误含中文下标；
    5. 预检文档全部字符的字库覆盖率，列出未收录标点/希腊字母/数学符号 (`missing_symbols`)。
    """
    from hwlab.render.engine import collect_document_chars
    from hwlab.render.markdown_parser import parse_markdown

    mp = Path(md_path).resolve()
    if not mp.exists():
        raise FileNotFoundError(f"未找到待检查的 Markdown 报告: {mp}")
    text = mp.read_text(encoding="utf-8-sig")

    errors: List[str] = []
    warnings: List[str] = []

    # 1. 缺测与未填占位符检查
    placeholders = re.findall(r"(MISSING|待补充|TODO|FIXME)", text)
    if placeholders:
        errors.append(f"报告中仍包含未处理的缺测/占位标记 ({len(placeholders)} 处): {', '.join(sorted(set(placeholders)))}")

    # 2. 数值真理源一致性检查
    summary_matched: List[str] = []
    summary_missing: List[str] = []
    if summary_path is not None:
        sp = Path(summary_path).resolve()
        if not sp.exists():
            errors.append(f"找不到关联的 analysis_summary.json: {sp}")
        else:
            summary = json.loads(sp.read_text(encoding="utf-8-sig"))
            if summary.get("status") == "incomplete":
                errors.append(f"数据源处于 incomplete 缺测状态: {summary.get('missing_items')}")
            for item in (summary.get("measurements") or []):
                if item.get("status") != "MISSING" and item.get("value_str"):
                    v_s = str(item["value_str"])
                    if v_s in text:
                        summary_matched.append(f"{item['symbol']}={v_s}")
                    else:
                        warnings.append(f"直接测量量 {item['symbol']} 的修约值 {v_s} 未在报告正文出现")
            for f_res in (summary.get("fits") or []):
                if f_res.get("status") != "MISSING" and f_res.get("slope_value_str"):
                    sv = str(f_res["slope_value_str"])
                    if sv in text or f"{f_res['slope']:.4g}" in text:
                        summary_matched.append(f"fit:{f_res['name']}")
                    else:
                        warnings.append(f"拟合项 {f_res['name']} 的斜率值 {sv} 未在报告正文出现")
            for d in (summary.get("derived") or []):
                if d.get("status") != "MISSING" and d.get("value_str"):
                    v_s = str(d["value_str"])
                    if v_s in text:
                        summary_matched.append(f"{d['symbol']}={v_s}")
                    else:
                        errors.append(f"核心间接结果 {d['symbol']} 的修约值 {v_s} 未在报告正文中正确体现")
                        summary_missing.append(f"{d['symbol']}={v_s}")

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
        errors.append(f"以下嵌入图片文件不存在或为空: {', '.join(missing_imgs)}")

    # 4. LaTeX 公式配对与中文检查
    for line_no, raw_ln in enumerate(text.splitlines(), 1):
        stripped = raw_ln.strip()
        if stripped.startswith(("```", "<!--")):
            continue
        # 统计未转义的单 $ 数量（剔除 $$ 与 \$）
        cleaned_ln = stripped.replace(r"\$", "").replace("$$", "")
        if cleaned_ln.count("$") % 2 != 0:
            errors.append(f"第 {line_no} 行存在未成对的 `$` 数学分隔符")
        for m in re.finditer(r"\$([^$\n]+)\$", cleaned_ln):
            inner = m.group(1)
            # 若存在非 \text{...} 包裹的中文，提示可能影响数学排版或触发导出规范问题
            without_text = re.sub(r"\\text\{[^}]*\}", "", inner)
            if re.search(r"[\u4e00-\u9fff]", without_text):
                warnings.append(f"第 {line_no} 行数学式 `${inner}$` 含裸中文，建议放入 \\text{{...}} 或使用英文下标")

    # 5. 渲染前字形覆盖率与缺失字符预检
    blocks = parse_markdown(text, md_dir=mp.parent, embed_images=False)
    doc_chars = collect_document_chars(blocks, {})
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
            # 非汉字：检查哪些未收录进亲笔/特例标点/别名池（将触发楷体兜底）
            miss_syms: List[str] = []
            for ch in unique_other:
                mapped = pool.CHAR_ALIAS.get(ch, ch)
                if ch in ("。", "、", "·", "•"):
                    continue
                if mapped not in pool.natural_chars and mapped not in pool.ai_cache:
                    miss_syms.append(ch)
            glyph_cov["missing_symbols"] = miss_syms
            if miss_syms:
                warnings.append(
                    f"检测到 {len(miss_syms)} 个未收录非汉字/符号将使用系统楷体兜底: {''.join(miss_syms[:20])}"
                )
    except Exception:
        pass

    return {
        "passed": len(errors) == 0,
        "md_path": str(mp),
        "errors": errors,
        "warnings": warnings,
        "checks": {
            "summary_matched": summary_matched,
            "summary_missing": summary_missing,
            "verified_images": verified_imgs,
            "missing_images": missing_imgs,
        },
        "glyph_coverage": glyph_cov,
    }
