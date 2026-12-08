r"""
HandwritingLab 5 类标准物理实验端到端回归测试集 (Experiment Engine E2E Suite)

覆盖 5 大回归基准场景：
1. 简单实验：单次测量 ($u_A = 0, u_B = \Delta / \sqrt{3}$) 与有效数字对齐；
2. 多次测量：Grubbs 自动检出并剔除粗大误差点 + A/B/合成不确定度与手算精确值比对；
3. 拟合实验：胡克定律线性拟合（含误差棒 + 排除异常点）+ 真实 300 DPI 中文曲线图与三线表 PNG 生成；
4. 复杂实验全链路至手写 PDF：杨氏模量（测量 -> 拟合 -> 误差传递 -> 300 DPI 图表 -> 报告草稿 -> 五重审计通过 -> 渲染多页 PDF）；
5. 异常输入与安全沙箱：缺测 `MISSING` 严禁脑补、审计闸门拦截未填占位符、AST 沙箱防代码注入、MCP 新工具与工作流回归。
"""

from __future__ import annotations

import json
import math
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image

from hwlab.api.mcp_server import handle_jsonrpc_message
from hwlab.experiment import (
    analyze_experiment,
    format_value_with_uncertainty,
    generate_report_draft,
    plot_experiment_assets,
    validate_report,
)
from hwlab.service import run_render_markdown


def test_exp_simple_single_measurement():
    # 单次测量金属丝直径 d = 0.502 mm，千分尺最小分度值 0.01 mm (极限误差 0.005 mm)
    spec = {
        "title": "金属丝直径单次测量",
        "measurements": [
            {
                "name": "金属丝直径",
                "symbol": "d",
                "unit": "mm",
                "values": [0.502],
                "resolution": 0.01,
                "distribution": "uniform",
            }
        ],
    }
    res = analyze_experiment(spec)
    m = res["measurements"][0]
    expected_ub = 0.005 / math.sqrt(3.0)
    assert m["status"] == "ok"
    assert m["n_used"] == 1
    assert abs(m["mean"] - 0.502) < 1e-12
    assert m["u_a"] == 0.0
    assert abs(m["u_b"] - expected_ub) < 1e-12
    assert abs(m["u_c"] - expected_ub) < 1e-12

    # 修约规则验证：首位 1/2 留 2 位，首位 3~9 留 1 位
    f1 = format_value_with_uncertainty(9.7942, 0.0241)
    assert f1["unc_str"] == "0.024" and f1["value_str"] == "9.794"
    f2 = format_value_with_uncertainty(9.7942, 0.0441)
    assert f2["unc_str"] == "0.04" and f2["value_str"] == "9.79"


def test_exp_repeated_uncertainty_and_grubbs():
    # 单摆周期多次测量：第 5 个点 2.980 s 为明显读表错 1 秒离群点
    # v0.5.0 默认只标记不自动剔除（flag_only），提供「保留 vs 剔除」完整对比供用户确认
    clean_vals = [2.004, 2.006, 2.002, 2.005, 2.003, 2.007, 2.005, 2.004, 2.006]
    vals_with_outlier = clean_vals[:4] + [2.980] + clean_vals[4:]
    base_meas = {
        "name": "单摆周期",
        "symbol": "T",
        "unit": "s",
        "values": vals_with_outlier,
        "instrument_error": 0.002,
        "distribution": "uniform",
        "outlier_method": "grubbs",
    }
    res_flag = analyze_experiment({"title": "单摆周期精密测量", "measurements": [base_meas]})
    m_flag = res_flag["measurements"][0]
    assert len(m_flag["outliers"]) == 1
    assert m_flag["outliers"][0]["index"] == 4 and abs(m_flag["outliers"][0]["value"] - 2.980) < 1e-9
    assert m_flag["n_used"] == len(vals_with_outlier)  # 默认保留全部样本！
    assert m_flag["outlier_comparison"] is not None
    assert res_flag["status"] == "needs_confirmation"

    # 用户确认剔除异常点 (outlier_policy="exclude") 后，均值与不确定度严格对齐清洁样本
    res_excl = analyze_experiment({"title": "单摆周期精密测量", "measurements": [{**base_meas, "outlier_policy": "exclude"}]})
    m_excl = res_excl["measurements"][0]
    assert m_excl["n_used"] == len(clean_vals)
    exp_mean = float(np.mean(clean_vals))
    exp_ua = float(np.std(clean_vals, ddof=1)) / math.sqrt(len(clean_vals))
    exp_ub = 0.002 / math.sqrt(3.0)
    exp_uc = math.hypot(exp_ua, exp_ub)
    assert abs(m_excl["mean"] - exp_mean) < 1e-10
    assert abs(m_excl["u_a"] - exp_ua) < 1e-10
    assert abs(m_excl["u_c"] - exp_uc) < 1e-10


def test_exp_linear_fit_and_300dpi_plots():
    # 胡克定律 F = k*x + b (真实斜率 ~20.0 N/m)，第 6 点显式排除异常点
    xs = [0.010, 0.020, 0.030, 0.040, 0.050, 0.060, 0.070]
    ys = [0.201, 0.402, 0.598, 0.803, 1.001, 1.480, 1.402]
    yerrs = [0.008] * 7
    spec = {
        "title": "胡克定律测定弹簧劲度系数",
        "fits": [
            {
                "name": "弹簧伸长与拉力拟合",
                "kind": "linear",
                "x_name": "伸长量 Δx",
                "x_unit": "m",
                "y_name": "拉力 F",
                "y_unit": "N",
                "x_values": xs,
                "y_values": ys,
                "y_errors": yerrs,
                "exclude_indices": [5],
            }
        ],
    }
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        summary = analyze_experiment(spec, out_json=t / "analysis_summary.json")
        f_res = summary["fits"][0]
        assert f_res["n_used"] == 6
        assert len(f_res["excluded_points"]) == 1
        assert abs(f_res["slope"] - 20.0) < 0.25
        assert f_res["r_squared"] > 0.9999

        plot_info = plot_experiment_assets(summary, out_dir=t / "figures")
        assert plot_info["count"] == 1
        png_p = Path(plot_info["figures"][0]["path"])
        assert png_p.exists() and png_p.stat().st_size > 20_000
        with Image.open(png_p) as im:
            assert im.width >= 1600 and im.height >= 1000
            arr = np.array(im.convert("L"))
            assert (arr < 240).sum() > 5000  # 非空白图


def test_exp_complex_youngs_modulus_full_pipeline_to_pdf():
    # 完整大学物理《杨氏模量测量》端到端闭环 -> 渲染可交付多页手写 PDF（免 GPU 快速排版）
    spec = {
        "title": "拉伸法测定钢丝的杨氏模量",
        "constants": {"g": {"value": 9.794, "uncertainty": 0.0}},
        "measurements": [
            {
                "name": "钢丝长度",
                "symbol": "L",
                "unit": "m",
                "values": [0.852, 0.854, 0.851, 0.853, 0.852],
                "instrument_error": 0.001,
            },
            {
                "name": "钢丝直径",
                "symbol": "d",
                "unit": "m",
                "values": [0.000501, 0.000503, 0.000499, 0.000502, 0.000500],
                "instrument_error": 0.000004,
            },
        ],
        "fits": [
            {
                "name": "逐差法伸长量与砝码质量拟合",
                "alias": "ext",
                "kind": "linear",
                "x_name": "砝码质量 m",
                "x_unit": "kg",
                "y_name": "钢丝伸长量 Δl",
                "y_unit": "m",
                "x_values": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                "y_values": [0.000212, 0.000424, 0.000637, 0.000849, 0.001060, 0.001273],
                "y_errors": [0.000005] * 6,
            }
        ],
        "derived": [
            {
                "name": "杨氏模量",
                "symbol": "E",
                "unit": "Pa",
                "expr": "4 * g * L / (pi * d**2 * slope)",
                "reference_value": 2.00e11,
            }
        ],
    }

    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        summary_p = t / "output" / "analysis_summary.json"
        summary = analyze_experiment(spec, out_json=summary_p)
        assert summary["status"] == "ok"
        d_res = summary["derived"][0]
        # 验证物理量级 ~2.0e11 Pa (200 GPa) 与手工传递计算一致
        assert 1.95e11 < d_res["value"] < 2.05e11
        assert len(d_res["contributions"]) == 3  # L, d, slope 均应有误差贡献

        fig_dir = t / "figures"
        plots = plot_experiment_assets(summary_p, out_dir=fig_dir)
        assert plots["count"] == 2  # 1 张曲线图 + 1 张三线表

        md_p = t / "youngs_report.md"
        draft_meta = generate_report_draft(
            summary_p,
            out_md=md_p,
            figures=plots["figures"],
            experiment_meta={
                "title": "拉伸法测定钢丝的杨氏模量",
                "purpose": "用光杠杆拉伸法测定钢丝的杨氏模量 $E$，掌握逐差法与不确定度传递。",
                "principle": "在弹性限度内由胡克定律导出 $E = \\frac{4gL}{\\pi d^2 (\\Delta l / \\Delta m)}$。",
                "instruments": "杨氏模量测定仪、螺旋测微器（0.01 mm）、米尺（1 mm）、砝码组。",
                "steps": [
                    "调整光杠杆平面镜与望远镜水平共轴并清晰读数。",
                    "依次加减 1 kg 砝码记录标尺读数并测 5 次钢丝直径与长度。",
                ],
                "analysis_notes": ["直径 $d$ 处于平方项且绝对误差相对偏大，是主要不确定度贡献源。"],
                "questions": ["光杠杆为什么能放大微小伸长量？"],
            },
        )
        assert Path(draft_meta["md_path"]).exists()

        # 1) 审计闸门必须 100% PASS
        val = validate_report(md_p, summary_path=summary_p, images_dir=fig_dir)
        assert val["passed"] is True, f"审计未通过: {val['errors']}"
        assert len(val["checks"]["verified_images"]) == 2
        assert len(val["checks"]["summary_matched"]) >= 3

        # 2) 真实端到端渲染为多页 A4 手写 PDF（用 no_gpu=True + blank_a4 跑通完整排版与图嵌入流水线）
        pdf_p = t / "youngs_handwritten.pdf"
        profile_path = t / "render_profile.yaml"
        profile_path.write_text(json.dumps({"paths": {"output_dir": str(t / "output")}}), encoding="utf-8")
        r_res = run_render_markdown(
            profile_path=str(profile_path),
            input_md=str(md_p),
            output_pdf=str(pdf_p),
            paper="blank_a4",
            images_dir=str(fig_dir),
            no_gpu=True,
            no_preview=True,
            qa_enabled=False,
        )
        assert Path(r_res["pdf_path"]).exists()
        assert r_res["images_embedded"] == 2
        assert r_res["pages"] >= 1
        doc = pymupdf.open(str(pdf_p))
        assert len(doc) == r_res["pages"]
        doc.close()


def test_exp_abnormal_missing_data_and_security():
    # 1. 缺测拦截：不得脑补数值，间接量必须同步标 MISSING
    bad_spec = {
        "title": "含缺测数据的霍尔效应实验",
        "measurements": [
            {"name": "工作电流", "symbol": "I", "unit": "mA", "values": [None, "MISSING", ""]},
            {"name": "电压", "symbol": "U", "unit": "mV", "values": [12.1, "?", 12.3], "instrument_error": 0.1},
        ],
        "derived": [
            {"name": "电阻", "symbol": "R", "unit": "Ω", "expr": "U / I"},
        ],
    }
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        sum_p = t / "bad_summary.json"
        s = analyze_experiment(bad_spec, out_json=sum_p)
        assert s["status"] == "incomplete"
        assert s["measurements"][0]["status"] == "MISSING"
        assert s["derived"][0]["status"] == "MISSING"
        assert "I" in s["derived"][0]["missing_dependencies"]

        md_p = t / "bad_report.md"
        generate_report_draft(s, out_md=md_p)
        val = validate_report(md_p, summary_path=sum_p)
        assert val["passed"] is False
        assert any("缺测" in e or "incomplete" in e for e in val["errors"])

    # 2. 恶意表达式注入 AST 沙箱拦截
    evil_spec = {
        "title": "安全测试",
        "measurements": [{"name": "x", "symbol": "x", "values": [1.0, 2.0], "instrument_error": 0.1}],
        "derived": [{"name": "pwn", "symbol": "y", "expr": "__import__('os').system('echo pwn')"}],
    }
    try:
        analyze_experiment(evil_spec)
        raise AssertionError("恶意表达式必须被 AST 沙箱拒绝")
    except ValueError as exc:
        assert ("不安全" in str(exc)) or ("白名单" in str(exc))

    # 3. MCP 新工具与防注入工作流 Prompt 回归校验
    tlist = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 10, "method": "tools/list", "params": {}})
    names = {t["name"] for t in tlist["result"]["tools"]}
    assert {
        "hwlab_analyze_experiment",
        "hwlab_plot_experiment",
        "hwlab_generate_report",
        "hwlab_validate_report",
    }.issubset(names)

    pget = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 11, "method": "prompts/get", "params": {"name": "experiment_report_workflow"}})
    ptxt = pget["result"]["messages"][0]["content"]["text"]
    assert "不可信外部输入数据" in ptxt and "MISSING" in ptxt
