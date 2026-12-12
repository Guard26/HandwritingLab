"""
300 DPI 中文出版级曲线图与学术三线表 PNG 渲染器（零 TeX Live，全纯 Python + Matplotlib）

严格遵循《大学物理实验绘图规范》：
1. 字体 ['Microsoft YaHei', 'SimHei', 'Noto Sans SC']，axes.unicode_minus = False，输出 dpi=300, bbox_inches='tight'；
2. 科研配色：深蓝 #1F5A96、砖红 #C83E37、翡翠绿 #1E847F、暖橙 #D97724、次要灰 #7A828A；
3. 严禁图内大段文字汇总框，拟合方程与 R^2 写进图例；`$...$` 内严禁放中文下标（防止豆腐块）；
4. 三线表支持 * / † / ‡ / MISSING 醒目标注，矮表自动拉大主副标题间距，表底仅留 1 行极简说明。
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# 配置本机已验证中文字体与负号修复
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

COLOR_BLUE = "#1F5A96"
COLOR_RED = "#C83E37"
COLOR_GREEN = "#1E847F"
COLOR_ORANGE = "#D97724"
COLOR_GRAY = "#7A828A"
COLOR_TH_BG = "#E8F0F8"
COLOR_ROW_ALT = "#F8FAFC"


def _sanitize_math_label(text: str) -> str:
    """检查并剥离 $...$ 数学模式内意外出现的中文字符，彻底杜绝 Matplotlib 豆腐块乱码。"""
    def _repl(m: re.Match) -> str:
        inner = m.group(1)
        if re.search(r"[\u4e00-\u9fff]", inner):
            return re.sub(r"[_^{}\\]", "", inner)
        return m.group(0)

    return re.sub(r"\$([^$]+)\$", _repl, text or "")


def _safe_filename(stem: str) -> str:
    cleaned = re.sub(r"[^\w\u4e00-\u9fff-]+", "_", stem).strip("._-")
    return cleaned[:48] or "figure"


def plot_fit_curve(
    fit_result: Dict[str, Any],
    out_png: Union[str, Path],
    title: Optional[str] = None,
) -> Path:
    """绘制含实测点、可选误差棒、拟合虚线（方程进图例）与排除异常点的 300 DPI 中文曲线图。"""
    if fit_result.get("status") == "MISSING" or not fit_result.get("x_values"):
        raise ValueError(f"拟合项 {fit_result.get('name')} 数据不足，无法绘制曲线图")

    out_p = Path(out_png).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)

    xs = np.array(fit_result["x_values"], dtype=np.float64)
    ys = np.array(fit_result["y_values"], dtype=np.float64)
    ye = fit_result.get("y_errors")
    excl = fit_result.get("excluded_points") or []

    fig, ax = plt.subplots(figsize=(7.4, 5.0), dpi=300)

    # 1) 实测点（带可选误差棒）
    if ye and len(ye) == len(xs):
        ax.errorbar(
            xs, ys, yerr=np.array(ye, dtype=np.float64),
            fmt="o", color=COLOR_BLUE, ecolor=COLOR_GRAY,
            elinewidth=1.2, capsize=3.5, markersize=6.0,
            label="实测数据点", zorder=4,
        )
    else:
        ax.scatter(xs, ys, s=46, color=COLOR_BLUE, edgecolors="white", linewidths=0.7, label="实测数据点", zorder=4)

    # 2) 被舍去/排除的异常点（空心红叉）
    if excl:
        ex_x = [p["x"] for p in excl]
        ex_y = [p["y"] for p in excl]
        ax.scatter(ex_x, ex_y, marker="X", s=95, facecolors="none", edgecolors=COLOR_RED, linewidths=1.8, label="舍去异常点*", zorder=5)

    # 3) 理论/拟合虚线（方程与 R^2 写进图例，绝不在图内堆文字框）
    all_x = list(xs) + [p["x"] for p in excl]
    x_min, x_max = min(all_x), max(all_x)
    pad_x = max((x_max - x_min) * 0.06, 1e-6)
    x_line = np.linspace(x_min - pad_x, x_max + pad_x, 200)
    if fit_result.get("kind") == "poly2" and fit_result.get("quad_a") is not None:
        a2 = float(fit_result["quad_a"])
        b1 = float(fit_result["slope"])
        c0 = float(fit_result["intercept"])
        y_line = a2 * x_line * x_line + b1 * x_line + c0
    else:
        b1 = float(fit_result["slope"])
        c0 = float(fit_result["intercept"] or 0.0)
        y_line = b1 * x_line + c0

    eq_label = _sanitize_math_label(f"拟合: {fit_result['equation_text']} (R²={fit_result['r_squared']:.4f})")
    ax.plot(x_line, y_line, "--", color=COLOR_RED, linewidth=2.0, label=eq_label, zorder=3)

    x_lbl = fit_result.get("x_name", "x") + (f" ({fit_result['x_unit']})" if fit_result.get("x_unit") else "")
    y_lbl = fit_result.get("y_name", "y") + (f" ({fit_result['y_unit']})" if fit_result.get("y_unit") else "")
    ax.set_xlabel(_sanitize_math_label(x_lbl), fontsize=11.5, fontweight="bold")
    ax.set_ylabel(_sanitize_math_label(y_lbl), fontsize=11.5, fontweight="bold")
    ax.set_title(_sanitize_math_label(title or f"{fit_result.get('name', '实验拟合曲线')}"), fontsize=13.5, fontweight="bold", pad=12)

    ax.grid(True, linestyle=":", color="#CBD5E1", alpha=0.85)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=9.8, loc="best")

    fig.savefig(out_p, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_p


def plot_three_line_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    out_png: Union[str, Path],
    title: str,
    subtitle: Optional[str] = None,
    footnote: Optional[str] = None,
    col_widths: Optional[Sequence[float]] = None,
) -> Path:
    """绘制出版级规范中文学术三线表（300 DPI PNG）。"""
    out_p = Path(out_png).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)

    n_cols = len(headers)
    n_rows = max(1, len(rows))
    row_h = 0.44
    fig_w = max(8.2, min(13.5, 1.85 * n_cols + 0.8))
    # 矮表增加头部安全留白，绝不让主副标题与表头顶线粘连
    extra_hdr = 1.45 if n_rows <= 3 else 1.25
    fig_h = max(2.9, extra_hdr + (n_rows + 1) * row_h + (0.45 if footnote else 0.20))

    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=300)
    ax.axis("off")

    widths = list(col_widths) if (col_widths and len(col_widths) == n_cols) else [1.0 / n_cols] * n_cols
    x_edges = [0.0]
    for w in widths:
        x_edges.append(x_edges[-1] + w)
    tot_w = x_edges[-1]
    x_edges = [x / tot_w for x in x_edges]

    # 主副标题独立排在轴上方，自适应矮表安全距离
    title_y = 0.96
    ax.text(0.5, title_y, _sanitize_math_label(title), ha="center", va="top", fontsize=13, fontweight="bold", color="#0F172A", transform=ax.transAxes)
    if subtitle:
        ax.text(0.5, 0.875 if n_rows <= 3 else 0.89, _sanitize_math_label(subtitle), ha="center", va="top", fontsize=9.8, color="#475569", transform=ax.transAxes)

    y_top = 0.77 if (subtitle and n_rows <= 3) else (0.81 if subtitle else 0.86)
    y_bot = 0.14 if footnote else 0.06
    table_h = y_top - y_bot
    dy = table_h / (n_rows + 1)

    # 表头底色
    ax.fill_between([0.0, 1.0], y_top - dy, y_top, color=COLOR_TH_BG, transform=ax.transAxes, zorder=1)
    # 顶线 (2.0 pt) & 栏目线 (1.2 pt)
    ax.plot([0.0, 1.0], [y_top, y_top], color="#0F172A", linewidth=2.0, transform=ax.transAxes, zorder=4)
    ax.plot([0.0, 1.0], [y_top - dy, y_top - dy], color="#0F172A", linewidth=1.2, transform=ax.transAxes, zorder=4)

    for c_i, h_txt in enumerate(headers):
        xc = 0.5 * (x_edges[c_i] + x_edges[c_i + 1])
        ax.text(xc, y_top - 0.5 * dy, _sanitize_math_label(str(h_txt)), ha="center", va="center", fontsize=10.2, fontweight="bold", color="#0F172A", transform=ax.transAxes, zorder=5)

    for r_i, row in enumerate(rows):
        ry_hi = y_top - (r_i + 1) * dy
        ry_lo = ry_hi - dy
        if r_i % 2 == 1:
            ax.fill_between([0.0, 1.0], ry_lo, ry_hi, color=COLOR_ROW_ALT, transform=ax.transAxes, zorder=1)
        for c_i in range(n_cols):
            cell_txt = str(row[c_i]) if c_i < len(row) else ""
            xc = 0.5 * (x_edges[c_i] + x_edges[c_i + 1])
            txt_col = "#1E293B"
            if "MISSING" in cell_txt or "*" in cell_txt:
                txt_col = COLOR_RED
            elif "†" in cell_txt:
                txt_col = COLOR_ORANGE
            elif "‡" in cell_txt:
                txt_col = COLOR_BLUE
            ax.text(xc, 0.5 * (ry_hi + ry_lo), _sanitize_math_label(cell_txt), ha="center", va="center", fontsize=9.8, color=txt_col, transform=ax.transAxes, zorder=5)

    # 底线 (2.0 pt)
    y_end = y_top - (n_rows + 1) * dy
    ax.plot([0.0, 1.0], [y_end, y_end], color="#0F172A", linewidth=2.0, transform=ax.transAxes, zorder=4)

    if footnote:
        ax.text(0.01, max(0.02, y_end - 0.045), _sanitize_math_label(footnote), ha="left", va="top", fontsize=8.8, color="#475569", transform=ax.transAxes)

    fig.savefig(out_p, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_p


def plot_experiment_assets(
    summary_or_path: Union[Dict[str, Any], str, Path],
    out_dir: Union[str, Path],
) -> Dict[str, Any]:
    """根据 analysis_summary.json 自动生成全部 300 DPI 中文曲线图与标准汇总三线表 PNG。"""
    if isinstance(summary_or_path, dict):
        summary = summary_or_path
    else:
        summary = json.loads(Path(summary_or_path).resolve().read_text(encoding="utf-8-sig"))

    dst_dir = Path(out_dir).resolve()
    dst_dir.mkdir(parents=True, exist_ok=True)
    generated_figures: List[Dict[str, str]] = []

    # 1. 为全部有效拟合绘制 300 DPI 曲线图
    for idx, f_res in enumerate(summary.get("fits") or [], 1):
        if f_res.get("status") == "MISSING" or not f_res.get("x_values"):
            continue
        fname = f"图{idx}_{_safe_filename(str(f_res.get('name', '拟合曲线')))}.png"
        out_p = plot_fit_curve(f_res, dst_dir / fname)
        generated_figures.append({"kind": "plot", "name": fname, "path": str(out_p), "caption": str(f_res.get("name"))})

    # 2. 汇总直接测量量与间接计算量三线表
    rows: List[List[str]] = []
    has_outlier = False
    has_missing = False
    for m in (summary.get("measurements") or []):
        tag = ""
        if m.get("outliers"):
            tag = "*"
            has_outlier = True
        if m.get("status") == "MISSING":
            has_missing = True
            rows.append([f"{m['name']} ({m['symbol']})", m.get("unit", "-"), str(m.get("n_valid", 0)), "MISSING", "-", "MISSING"])
        else:
            rel_s = f"{m['rel_uncertainty']*100:.2f}%" if m.get("rel_uncertainty") is not None else "-"
            rows.append([
                f"{m['name']} ({m['symbol']}){tag}",
                m.get("unit") or "-",
                str(m.get("n_used", m.get("n_valid", 0))),
                f"{m['value_str']} ± {m['unc_str']}" if m.get("u_c") is not None else f"{m['value_str']}（不确定度待补充）",
                " / ".join(f"{m[key]:.4g}" if m.get(key) is not None else "未评估" for key in ("u_a", "u_b")),
                rel_s,
            ])

    for d in (summary.get("derived") or []):
        if d.get("status") in ("MISSING", "ERROR"):
            has_missing = True
            rows.append([f"{d['name']} ({d['symbol']})", d.get("unit", "-"), "-", "MISSING", "合成传递", "MISSING"])
        else:
            rel_s = f"{d['rel_uncertainty']*100:.2f}%" if d.get("rel_uncertainty") is not None else "-"
            rows.append([
                f"{d['name']} ({d['symbol']})",
                d.get("unit") or "-",
                "-",
                f"{d['value_str']} ± {d['unc_str']}" if d.get("u_c") is not None else f"{d['value_str']}（不确定度待补充）",
                "误差传递合成",
                rel_s,
            ])

    if rows:
        foot_parts = []
        if has_outlier:
            foot_parts.append("* 已按 Grubbs/3σ 准则剔除粗大误差点")
        if has_missing:
            foot_parts.append("MISSING 表示缺测待补")
        footnote = "注：" + "；".join(foot_parts) if foot_parts else "注：所有修约与不确定度按大学物理实验有效数字规则对齐"
        tbl_name = f"表1_{_safe_filename(str(summary.get('title', '测量结果')))}_数据汇总表.png"
        tbl_p = plot_three_line_table(
            headers=["物理量 (符号)", "单位", "有效次数", "测量结果 ± 不确定度", "分量 u_A / u_B", "相对不确定度"],
            rows=rows,
            out_png=dst_dir / tbl_name,
            title=f"{summary.get('title', '物理实验')}测量结果汇总表",
            subtitle="（由 HandwritingLab Experiment Engine 自动计算与修约）",
            footnote=footnote,
            col_widths=[1.45, 0.70, 0.75, 1.55, 1.15, 0.95],
        )
        generated_figures.append({"kind": "table", "name": tbl_name, "path": str(tbl_p), "caption": "测量结果汇总表"})

    return {
        "out_dir": str(dst_dir),
        "figures": generated_figures,
        "count": len(generated_figures),
    }
