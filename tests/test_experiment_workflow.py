r"""
HandwritingLab v0.5.0 实验助教工作流、数学边界与安全门禁全覆盖测试集

覆盖清单（对应 GPT Review 第五/六节）：
1. 二次拟合 (poly2) 自由度硬保护（3 点阻断，4 点通过并计算 3x3 协方差）；
2. 加权线性拟合 (weighted_linear) 缺误差棒禁止静默降级为 OLS；
3. B 类不确定度缺失默认按 0 处理（不阻断，发简短提醒）vs 显式要求时发 Confirmation；
4. SI 单位换算、量纲冲突阻断、同量纲多尺度混用阻断、定义域/零除诊断与协方差误差传递；
5. 结构化报告校验拒绝简单子串假阳性 & 字库预检异常严禁静默 pass；
6. IssueManager 阻止 Agent 私自关闭 Blocker & 渲染前硬闸门阻断；
7. 4 类真实大学物理实验端到端工作流验证：
   - 场景 1：单摆测重力加速度（异常值默认标记 + 保留/剔除对比 + 用户决定剔除后自动重算）
   - 场景 2：杨氏模量（修改原始数据导致下游 stale=True -> 阻断渲染 -> 重算刷新后通过并出 PDF）
   - 场景 3：Pohl 受迫振动共振实验（加权拟合 + 二次共振峰附近拟合 + 300 DPI 误差棒图与残差）
   - 场景 4：迈克耳孙干涉实验（OCR 溯源低置信度确认 -> 用户修正读数 -> 自动失效重算波长）
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from hwlab.api.mcp_server import handle_jsonrpc_message
from hwlab.experiment import (
    ExperimentWorkflow,
    IssueManager,
    SEVERITY_BLOCKER,
    analyze_experiment,
    generate_report_draft,
    plot_experiment_assets,
    validate_report,
)
from hwlab.service import run_preview_local_image, run_read_markdown, run_render_markdown, run_save_markdown


def test_wf_poly2_dof_and_weighted_linear_no_downgrade():
    # 1. poly2 仅有 3 点 (n-3=0) 必须触发 INSUFFICIENT_DOF Blocker
    s_poly3 = analyze_experiment(
        {
            "title": "二次拟合自由度不足测试",
            "fits": [
                {
                    "name": "3点二次拟合",
                    "kind": "poly2",
                    "x_values": [1.0, 2.0, 3.0],
                    "y_values": [1.1, 4.2, 9.1],
                }
            ],
        }
    )
    assert s_poly3["fits"][0]["status"] == "ERROR"
    assert s_poly3["can_render"] is False
    assert any(i["code"] == "INSUFFICIENT_DOF" and i["severity"] == "blocker" for i in s_poly3["issues"])

    # 4 点则正常拟合且计算 quad_a_err 与 3x3 协方差矩阵
    s_poly4 = analyze_experiment(
        {
            "title": "二次拟合正常测试",
            "fits": [
                {
                    "name": "4点二次拟合",
                    "kind": "poly2",
                    "x_values": [1.0, 2.0, 3.0, 4.0],
                    "y_values": [1.02, 4.05, 8.95, 16.08],
                }
            ],
        }
    )
    f4 = s_poly4["fits"][0]
    assert f4["status"] == "ok" and f4["dof"] == 1
    assert f4["quad_a_err"] is not None and len(f4["param_cov"]) == 3

    # 2. weighted_linear 缺 1 个误差棒时绝不能静默降级到普通 OLS
    s_w_bad = analyze_experiment(
        {
            "title": "不完整加权拟合测试",
            "fits": [
                {
                    "name": "缺误差棒加权拟合",
                    "kind": "weighted_linear",
                    "x_values": [1.0, 2.0, 3.0, 4.0],
                    "y_values": [2.0, 4.1, 5.9, 8.0],
                    "y_errors": [0.1, 0.1, None, 0.1],
                }
            ],
        }
    )
    assert s_w_bad["fits"][0]["status"] == "ERROR"
    assert s_w_bad["can_render"] is False
    assert any(i["code"] == "WEIGHTED_FIT_MISSING_ERRORS" and i["severity"] == "blocker" for i in s_w_bad["issues"])


def test_wf_instrument_error_default_zero_and_strict_mode():
    # 按用户明确要求：未给仪器误差/分度值时 u_B 默认为 0，仅发 Suggestion 提醒，不阻断！
    s_default = analyze_experiment(
        {
            "title": "单次测量未给仪器误差",
            "measurements": [{"name": "周期", "symbol": "T", "unit": "s", "values": [2.012]}],
        }
    )
    m = s_default["measurements"][0]
    assert m["u_b"] == 0.0 and m["u_c"] == 0.0
    assert s_default["can_render"] is True
    assert any(i["code"] == "INSTRUMENT_ERROR_DEFAULT_ZERO" and i["severity"] == "suggestion" for i in s_default["issues"])
    assert "多次测量" in s_default["issues"][0]["message"]

    # 显式开启 require_instrument_error=True 时升级为 Confirmation 阻塞等待用户确认
    s_strict = analyze_experiment(
        {
            "title": "严格模式要求仪器误差",
            "require_instrument_error": True,
            "measurements": [{"name": "周期", "symbol": "T", "unit": "s", "values": [2.012, 2.015]}],
        }
    )
    assert s_strict["can_render"] is False
    assert any(i["code"] == "INSTRUMENT_ERROR_REQUIRED" and i["severity"] == "confirmation" for i in s_strict["issues"])


def test_wf_units_dimensions_mixed_scale_and_domain_error():
    # 1. 量纲冲突：长度 + 时间 / 目标单位与推导量纲不兼容
    s_dim = analyze_experiment(
        {
            "title": "量纲冲突",
            "measurements": [
                {"name": "长度", "symbol": "L", "unit": "m", "values": [1.0, 1.0], "instrument_error": 0.01},
                {"name": "时间", "symbol": "t", "unit": "s", "values": [2.0, 2.0], "instrument_error": 0.01},
            ],
            "derived": [
                {"name": "错误相加", "symbol": "Z", "unit": "m", "expr": "L + t"},
                {"name": "速度误标质量单位", "symbol": "v", "unit": "kg", "expr": "L / t"},
            ],
        }
    )
    assert s_dim["derived"][0]["status"] == "ERROR"
    assert s_dim["derived"][1]["status"] == "ERROR"
    assert sum(1 for i in s_dim["issues"] if i["code"] == "DIMENSION_MISMATCH") == 2

    # 2. 同量纲不同尺度混用（L 为 m, d 为 mm，无换算系数）必须拦截
    s_mix = analyze_experiment(
        {
            "title": "单位混用拦截与自动换算",
            "measurements": [
                {"name": "长度", "symbol": "L", "unit": "m", "values": [1.0, 1.0], "instrument_error": 0.001},
                {"name": "宽度", "symbol": "d", "unit": "mm", "values": [500.0, 500.0], "instrument_error": 1.0},
            ],
            "derived": [{"name": "面积", "symbol": "A", "unit": "m^2", "expr": "L * d"}],
        }
    )
    assert s_mix["derived"][0]["status"] == "ERROR"
    assert any(i["code"] == "UNIT_MIXED_SCALE" for i in s_mix["issues"])

    # 开启 auto_convert_si=True 后自动换算至 SI 并精确得到 0.5 m^2
    s_auto = analyze_experiment(
        {
            "title": "自动 SI 换算",
            "auto_convert_si": True,
            "measurements": s_mix["measurements"] if False else [
                {"name": "长度", "symbol": "L", "unit": "m", "values": [1.0, 1.0], "instrument_error": 0.001},
                {"name": "宽度", "symbol": "d", "unit": "mm", "values": [500.0, 500.0], "instrument_error": 1.0},
            ],
            "derived": [{"name": "面积", "symbol": "A", "unit": "m^2", "expr": "L * d"}],
        }
    )
    assert s_auto["derived"][0]["status"] == "ok"
    assert abs(s_auto["derived"][0]["value"] - 0.5) < 1e-12

    # 3. 零除与负平方根等定义域错误给出诊断而非崩溃
    s_dom = analyze_experiment(
        {
            "title": "定义域错误诊断",
            "measurements": [
                {"name": "零分母", "symbol": "z", "unit": "1", "values": [0.0, 0.0]},
                {"name": "负值", "symbol": "neg", "unit": "1", "values": [-4.0, -4.0]},
            ],
            "derived": [
                {"name": "倒数", "symbol": "r1", "unit": "1", "expr": "1 / z"},
                {"name": "开根", "symbol": "r2", "unit": "1", "expr": "sqrt(neg)"},
            ],
        }
    )
    assert s_dom["derived"][0]["status"] == "ERROR" and s_dom["derived"][1]["status"] == "ERROR"
    assert sum(1 for i in s_dom["issues"] if i["code"] == "MATH_DOMAIN_ERROR") == 2


def test_wf_covariance_error_propagation():
    # 验证拟合参数 (slope, intercept) 负协方差在预测 y0 = slope * x0 + intercept 中的精准传递
    xs = [1.0, 2.0, 3.0, 4.0, 5.0]
    ys = [2.1, 3.9, 6.2, 7.8, 10.1]
    x0 = 3.0
    s = analyze_experiment(
        {
            "title": "协方差传播验证",
            "constants": {"x0": {"value": x0, "uncertainty": 0.0}},
            "fits": [{"name": "线性", "kind": "linear", "x_values": xs, "y_values": ys}],
            "derived": [{"name": "中心预测值", "symbol": "y0", "expr": "slope * x0 + intercept"}],
        }
    )
    f = s["fits"][0]
    d = s["derived"][0]
    assert d["provenance"]["independence_assumed"] is False
    cov_si = f["cov_slope_intercept"]
    assert cov_si < 0.0
    # 在样本均值 x0 = 3.0 处，若忽略负协方差会高估不确定度；计入协方差应等于 (x0*u_k)^2 + u_b^2 + 2*x0*cov
    expected_var = (x0 * f["slope_err"]) ** 2 + (f["intercept_err"]) ** 2 + 2.0 * x0 * cov_si
    assert abs(d["u_c"] - math.sqrt(max(0.0, expected_var))) < 1e-7


def test_wf_structured_validation_and_glyph_preflight_no_silent_pass():
    spec = {
        "title": "结构化校验测试",
        "constants": {"a": {"value": 2.0, "uncertainty": 0.0, "unit": "m"}, "b": {"value": 1.0, "uncertainty": 0.0, "unit": "s"}},
        "derived": [{"name": "平均速度", "symbol": "v", "unit": "m/s", "expr": "a / b"}],
    }
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        sum_p = t / "analysis_summary.json"
        analyze_experiment(spec, out_json=sum_p)

        # 1. 假阳性攻击：正文中把 v 写错为 v = 9.99 m/s，但别处故意塞入子串 "2"
        bad_md = t / "fake_good.md"
        bad_md.write_text(
            "# 测试报告\n第 2 次测量记录：\n- 平均速度：$v = 9.99\\text{ m/s}$。\n",
            encoding="utf-8",
        )
        v1 = validate_report(bad_md, summary_path=sum_p)
        assert v1["passed"] is False
        assert any(i["code"] == "REPORT_VALUE_MISMATCH" for i in v1["issues"])

        # 2. 字库预检异常不可被静默吞掉：传入损坏的 YAML 配置文件，必须判 FAIL + GLYPH_PREFLIGHT_ERROR
        ok_md = t / "ok.md"
        generate_report_draft(sum_p, out_md=ok_md)
        broken_cfg = t / "broken_profile.yaml"
        broken_cfg.write_text("::::[invalid_yaml", encoding="utf-8")
        v2 = validate_report(ok_md, summary_path=sum_p, profile_path=str(broken_cfg))
        assert v2["passed"] is False
        assert any(i["code"] == "GLYPH_PREFLIGHT_ERROR" for i in v2["issues"])


def test_wf_issue_manager_agent_cannot_close_blocker_and_path_sandbox():
    # v0.6.0 铁律：任何客户端（agent/user）都禁止手动强关 Blocker，只能靠重检通过后由引擎自动消除！
    mgr = IssueManager()
    iss = mgr.add(stage="analyze", code="TEST_BLK", severity=SEVERITY_BLOCKER, title="缺少必需数据", message="缺项")
    for actor in ("mcp_agent", "studio_ui", "cli"):
        try:
            mgr.resolve(iss.id, decision="skip", operation_source=actor)
            raise AssertionError(f"{actor} 不应允许手动关闭 Blocker")
        except PermissionError:
            pass
    # 根因消除后，引擎自动将其转为 auto_resolved 且保留历史
    mgr.reconcile_stage_issues(("analyze",), [], spec_hash="fixed_hash_01")
    assert mgr.can_render() is True
    assert mgr.get(iss.id).status == "auto_resolved"
    assert len(mgr.get(iss.id).history) >= 2

    # 测试允许工作区根下的沙箱正常放行
    with tempfile.TemporaryDirectory() as td:
        old_env = os.environ.get("HWLAB_ALLOWED_ROOTS")
        os.environ["HWLAB_ALLOWED_ROOTS"] = td
        try:
            md = Path(td) / "report.md"
            run_save_markdown(str(md), "# hello\n")
            rd = run_read_markdown(str(md))
            assert rd["content"] == "# hello\n"
            png = Path(td) / "fig.png"
            Image.new("RGB", (64, 64), (240, 240, 240)).save(png)
            prev = run_preview_local_image(str(png))
            assert prev["data_url"].startswith("data:image/jpeg;base64,")
        finally:
            if old_env is None:
                os.environ.pop("HWLAB_ALLOWED_ROOTS", None)
            else:
                os.environ["HWLAB_ALLOWED_ROOTS"] = old_env


def test_e2e_scene1_pendulum_outlier_discussion_reanalyze():
    """场景 1：单摆测重力加速度 — 异常点默认保留+对比 -> 学生确认剔除 -> 自动重算 -> 校验通过。"""
    clean_T = [2.004, 2.006, 2.002, 2.005, 2.003, 2.007, 2.005, 2.004]
    spec = {
        "title": "单摆法测定当地重力加速度",
        "measurements": [
            {"name": "单摆周期", "symbol": "T", "unit": "s", "values": clean_T[:4] + [2.980] + clean_T[4:], "instrument_error": 0.002},
            {"name": "摆长", "symbol": "L", "unit": "m", "values": [0.994, 0.995, 0.994, 0.995], "instrument_error": 0.001},
        ],
        "derived": [{"name": "重力加速度", "symbol": "g", "unit": "m/s^2", "expr": "4 * pi**2 * L / T**2", "reference_value": 9.794}],
    }
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        wf = ExperimentWorkflow.load_or_create(t / "experiment_state.json", spec=spec)
        s1 = wf.run_analysis()
        assert wf.state == "NEEDS_CONFIRMATION"
        assert wf.snapshot()["can_render"] is False
        out_issues = [i for i in s1["issues"] if i["code"] == "OUTLIER_DETECTED"]
        assert len(out_issues) == 1
        assert "with_outliers" in out_issues[0]["evidence"]["comparison"]
        assert "without_outliers" in out_issues[0]["evidence"]["comparison"]

        # 学生确认剔除异常点 -> 自动失效并触发重算
        res_out = wf.resolve_issue(out_issues[0]["id"], decision="exclude", rationale="读表错1秒", operation_source="studio_ui")
        assert res_out["reanalyzed"] is True
        assert wf.state == "ANALYZE"
        g_val = res_out["summary"]["derived"][0]["value"]
        assert 9.75 < g_val < 9.85

        wf.build_draft(out_md=t / "pendulum.md", include_sections_1_to_3=False)
        val = wf.run_validate(md_path=t / "pendulum.md")
        assert val["passed"] is True, f"单摆校验失败: {val['errors']}"


def test_e2e_scene2_youngs_modulus_stale_invalidation_and_pdf_gate():
    """场景 2：杨氏模量 — 未通过/数据修改后 stale=True 必须阻断手写渲染，重算校验通过后顺利产出 PDF。"""
    spec = {
        "title": "拉伸法测定钢丝的杨氏模量",
        "constants": {"g": {"value": 9.794, "uncertainty": 0.0, "unit": "m/s^2"}},
        "measurements": [
            {"name": "钢丝长度", "symbol": "L", "unit": "m", "values": [0.852, 0.854, 0.851, 0.853, 0.852], "instrument_error": 0.001},
            {"name": "钢丝直径", "symbol": "d", "unit": "m", "values": [0.000501, 0.000503, 0.000499, 0.000502, 0.000500], "instrument_error": 0.000004},
        ],
        "fits": [
            {
                "name": "伸长量与质量拟合",
                "kind": "linear",
                "x_name": "m",
                "x_unit": "kg",
                "y_name": "Δl",
                "y_unit": "m",
                "x_values": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                "y_values": [0.000212, 0.000424, 0.000637, 0.000849, 0.001060, 0.001273],
            }
        ],
        "derived": [{"name": "杨氏模量", "symbol": "E", "unit": "Pa", "expr": "4 * g * L / (pi * d**2 * slope)"}],
    }
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        wf = ExperimentWorkflow.load_or_create(t / "experiment_state.json", spec=spec)
        wf.run_analysis()
        wf.run_plots(out_dir=t / "figures")
        draft = wf.build_draft(out_md=t / "youngs.md", include_sections_1_to_3=False)
        assert wf.run_validate()["passed"] is True

        # 模拟学生修改了钢丝长度读数但不重算 -> 下游 report 标为 stale=True，直接渲染必须被阻断！
        wf.update_data({"measurement_updates": {"L": {"values": [0.860, 0.861, 0.859, 0.860, 0.862]}}}, auto_reanalyze=False)
        assert wf.snapshot()["artifacts"]["report"]["stale"] is True
        try:
            run_render_markdown(input_md=draft["md_path"], output_pdf=str(t / "blocked.pdf"), paper="blank_a4", no_gpu=True)
            raise AssertionError("stale 状态必须阻断手写 PDF 渲染")
        except ValueError:
            pass

        # 重新计算、刷新草稿、批准并生成手写 PDF
        wf.run_analysis()
        wf.run_plots(out_dir=t / "figures")
        wf.build_draft(out_md=t / "youngs.md", include_sections_1_to_3=False)
        assert wf.run_validate()["passed"] is True
        wf.approve_report(approved_by="user")
        profile_path = t / "render_profile.yaml"
        profile_path.write_text(json.dumps({"paths": {"output_dir": str(t / "output")}}), encoding="utf-8")
        r_res = run_render_markdown(
            profile_path=str(profile_path),
            input_md=draft["md_path"],
            output_pdf=str(t / "ok.pdf"),
            paper="blank_a4",
            images_dir=str(t / "figures"),
            no_gpu=True,
            no_preview=True,
            qa_enabled=False,
        )
        assert Path(r_res["pdf_path"]).exists()


def test_e2e_scene3_pohl_resonance_weighted_fit_and_plot():
    """场景 3：Pohl 受迫振动共振实验 — 共振峰二次拟合 + 300 DPI 中文误差棒曲线图。"""
    freqs = [0.76, 0.80, 0.84, 0.86, 0.88, 0.92, 0.96]
    # 模拟共振峰在 0.86 Hz 附近、带轻微观测误差与相位数据线性区
    amps = [45.0, 72.0, 114.0, 125.0, 112.0, 68.0, 41.0]
    phase_f = [0.80, 0.83, 0.86, 0.89, 0.92]
    phase_rad = [0.58, 1.05, 1.56, 2.08, 2.45]
    phase_err = [0.05, 0.05, 0.04, 0.05, 0.05]

    spec = {
        "title": "Pohl 受迫振动与共振特性实验",
        "fits": [
            {
                "name": "共振峰附近幅频二次包络",
                "alias": "amp",
                "kind": "poly2",
                "x_name": "驱动频率 f",
                "x_unit": "Hz",
                "y_name": "稳态振幅 A",
                "y_unit": "mm",
                "x_values": [0.80, 0.84, 0.86, 0.88, 0.92],
                "y_values": [72.0, 114.0, 125.0, 112.0, 68.0],
                "y_errors": [2.0] * 5,
            },
            {
                "name": "共振区相位差加权线性拟合",
                "alias": "ph",
                "kind": "weighted_linear",
                "x_name": "驱动频率 f",
                "x_unit": "Hz",
                "y_name": "相位差 φ",
                "y_unit": "rad",
                "x_values": phase_f,
                "y_values": phase_rad,
                "y_errors": phase_err,
            },
        ],
    }
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        wf = ExperimentWorkflow.load_or_create(t / "experiment_state.json", spec=spec)
        s = wf.run_analysis()
        assert s["fits"][0]["status"] == "ok" and s["fits"][0]["quad_a"] < 0  # 开口向下抛物线
        assert s["fits"][1]["kind"] == "weighted_linear" and s["fits"][1]["r_squared"] > 0.99

        figs = wf.run_plots(out_dir=t / "figures")
        assert figs["count"] == 2  # 2 张 300 DPI 曲线图
        for fp in figs["figures"]:
            p = Path(fp["path"])
            assert p.exists() and p.stat().st_size > 20_000

        wf.build_draft(out_md=t / "pohl.md", experiment_meta={
            "purpose": "测定 Pohl 波尔共振仪受迫振动幅频与相频特性曲线。",
            "principle": "受迫振动在驱动频率接近固有频率时振幅达到极大且相位发生 $\\pi/2$ 突变。",
            "instruments": "波尔共振仪、闪频观测系统（分度 0.01 Hz / 1 mm）。",
            "steps": ["保持阻尼电流不变，扫描驱动频率 $0.76\\sim 0.96\\text{ Hz}$ 记录振幅与相位。"],
        })
        val = wf.run_validate(md_path=t / "pohl.md", images_dir=t / "figures")
        assert val["passed"] is True, f"Pohl 校验失败: {val['errors']}"


def test_e2e_scene4_michelson_ocr_provenance_and_update():
    """场景 4：迈克耳孙干涉仪 — OCR 低置信度确认 -> 学生修正错读数 -> 自动重算得 632.8 nm 激光波长。"""
    # ΔN = 100 环每次，真实 d/环 ≈ 0.0003164 mm (λ = 2 * Δd / ΔN ≈ 632.8 nm)
    # 故意在第 3 个读数放低置信度错读值 0.949 实应为 0.949 或错读 0.890
    spec = {
        "title": "迈克耳孙干涉仪测定 He-Ne 激光波长",
        "ocr_confidence_threshold": 0.85,
        "ocr_records": [
            {
                "index": 0,
                "source_file": "michelson_raw.jpg",
                "location": "表1 第4行鼓轮读数",
                "target_symbol": "fit_y_3",
                "raw_text": "0.890?",
                "value": 0.890,
                "unit": "mm",
                "confidence": 0.61,
                "confirmed": False,
            }
        ],
        "fits": [
            {
                "name": "微调读数与干涉条纹数拟合",
                "kind": "linear",
                "x_name": "条纹变化数 N",
                "x_unit": "1",
                "y_name": "动镜位移 d",
                "y_unit": "mm",
                "x_values": [0.0, 100.0, 200.0, 300.0, 400.0],
                "y_values": [0.0000, 0.0316, 0.0633, 0.0890, 0.1266],
            }
        ],
        # λ = 2 * slope * 1e6 (将 mm/环 乘以 1e6 转成 nm)
        "derived": [{"name": "激光波长", "symbol": "lam", "unit": "nm", "expr": "2 * slope * 1000000"}],
    }
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        wf = ExperimentWorkflow.load_or_create(t / "experiment_state.json", spec=spec)
        s1 = wf.run_analysis()
        assert wf.state == "NEEDS_CONFIRMATION"
        ocr_iss = [i for i in s1["issues"] if i["code"] == "OCR_LOW_CONFIDENCE"]
        assert len(ocr_iss) == 1
        assert ocr_iss[0]["evidence"]["source_file"] == "michelson_raw.jpg"

        # 通过 MCP 工具确认该 OCR 读数并更新拟合第 4 点为正确读数 0.0949 mm
        r_upd = handle_jsonrpc_message(
            {
                "jsonrpc": "2.0",
                "id": 91,
                "method": "tools/call",
                "params": {
                    "name": "hwlab_exp_update_data",
                    "arguments": {
                        "state_path": str(t / "experiment_state.json"),
                        "patch": {
                            "ocr_updates": [{"index": 0, "confirmed": True, "final_value": 0.0949}],
                            "fit_updates": {
                                "微调读数与干涉条纹数拟合": {"y_values": [0.0000, 0.0316, 0.0633, 0.0949, 0.1266]}
                            },
                        },
                    },
                },
            }
        )
        res_u = r_upd["result"]["structuredContent"]
        assert res_u["reanalyzed"] is True
        lam_val = res_u["summary"]["derived"][0]["value"]
        assert 630.0 < lam_val < 636.0
        assert res_u["workflow"]["state"] == "ANALYZE"

        # 继续生成草稿并走完校验
        wf2 = ExperimentWorkflow.load_or_create(t / "experiment_state.json")
        wf2.build_draft(out_md=t / "michelson.md", include_sections_1_to_3=False)
        val = wf2.run_validate(md_path=t / "michelson.md")
        assert val["passed"] is True, f"迈克耳孙校验失败: {val['errors']}"
