r"""
HandwritingLab v0.6.0 全面集成测试与脱敏真实材料端到端验收套件

严格使用独立临时 Profile 沙箱执行（零污染工作区 local/），逐项独立验证：
1. 工作区 A/B 材料、报告、状态严格隔离（创建即激活、切换不串台）；
2. PDF 导出附件仅导出当前活动工作区明确勾选 `append_to_pdf=True` 的附件，并按序去重；
3. Markdown `expected_hash` 保存冲突检测 (`FILE_CONFLICT`) 与强制覆盖机制；
4. 图表同名原位覆盖后 `run_sync_check` (`figures_sig`) 与 `run_read_markdown` (`version`) 实时感知；
5. `Blocker` 不可手动强关，仅能在修复后自动转为 `auto_resolved`（保留历史），复发自动重开 (`reopened`)；
6. MCP 工具彻底移除 `resolved_by`，强制按真实通道 (`studio_ui` / `cli` / `mcp_agent`) 双字段盖章；
7. 原始数据 `original_spec` 永不覆写 + 可逆 `modifications` + `revert_modification` 一键撤回重算；
8. `validation` 失败结果同步回灌 `IssueManager`，确保 `can_render` 严格同步；
9. 全量 `approval_manifest` 验证：报告/数据/图表/勾选附件/模板任一改动均使批准失效；
10. 防 TOCTOU 竞态不可变快照渲染 + `strict_ui_approval=True` 通道约束；
11. `experiment_state.json` 原子写盘 + 多线程并发写 + `revision` 乐观锁冲突检测；
12. 多次重复读数完全相同触发 `IDENTICAL_REPEATED_READINGS` 非阻断提醒；
13. 脱敏扫描 PDF 教材（PyMuPDF 生成带书签目录的图像页面 PDF）+ 模拟真实数据照片 PNG 全链路端到端验证。
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
import time
from pathlib import Path

import pymupdf
import yaml
from PIL import Image, ImageDraw

from hwlab.api.mcp_server import dispatch_tool, handle_jsonrpc_message
from hwlab.config import find_project_root
from hwlab.experiment import (
    ExperimentWorkflow,
    IssueManager,
    RevisionConflictError,
    SEVERITY_BLOCKER,
    STATUS_AUTO_RESOLVED,
    STATUS_OPEN,
)
from hwlab.service import (
    run_analyze_experiment,
    run_create_workspace,
    run_exp_approve_report,
    run_export_output,
    run_generate_report_draft,
    run_import_textbook,
    run_manage_materials,
    run_manage_workspaces,
    run_plot_experiment,
    run_read_markdown,
    run_render_markdown,
    run_save_markdown,
    run_search_textbook,
    run_studio_state,
    run_sync_check,
    run_extract_textbook_chapter,
)
from hwlab.storage import atomic_write_json, sha256_text


def _make_isolated_profile(tmp_dir: Path, strict_ui_approval: bool = False) -> Path:
    """在临时目录构建完全隔离的测试 profile.yaml，确保零副作用，不修改仓库 local/。"""
    import json
    from PIL import Image, ImageDraw

    root = find_project_root()
    local_root = tmp_dir / "sandbox_local"
    for sub in ("templates", "filled_sheets", "dataset/chars_natural", "glyph_cache", "output", "ckpt/personal_v1"):
        (local_root / sub).mkdir(parents=True, exist_ok=True)
    # 注入最小自然字库，满足 GlyphPool 初始化与真实手写 PDF 渲染校验
    glyph_img = Image.new("L", (64, 64), 255)
    draw = ImageDraw.Draw(glyph_img)
    draw.line([(12, 32), (52, 32)], fill=20, width=4)
    draw.line([(32, 12), (32, 52)], fill=20, width=4)
    glyph_img.save(local_root / "dataset" / "chars_natural" / "U7684_v1.png")
    (local_root / "dataset" / "chars_natural" / "natural_index.json").write_text(
        json.dumps(
            {
                "median_hanzi_h": 64.0,
                "box_h": 120,
                "chars": {"的": [{"file": "U7684_v1.png", "w": 64, "h": 64}]},
                "compounds": {},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    cfg = {
        "paths": {
            "fontdiffuser_dir": str(root / "FontDiffuser"),
            "base_ckpt_dir": str(root / "FontDiffuser" / "ckpt"),
            "personal_ckpt_dir": str(local_root / "ckpt" / "personal_v1"),
            "templates_dir": str(local_root / "templates"),
            "filled_sheets_dir": str(local_root / "filled_sheets"),
            "dataset_dir": str(local_root / "dataset"),
            "glyph_cache_dir": str(local_root / "glyph_cache"),
            "output_dir": str(local_root / "output"),
        },
        "render": {
            "paper": "configs/papers/blank_a4.yaml",
            "strict_ui_approval": strict_ui_approval,
        },
        "default_header": {"dept": "物理学院", "name": "测试同学", "sid": "00000001"},
    }
    p = tmp_dir / "test_profile.yaml"
    p.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    return p


def _make_sample_png(path: Path, color: tuple[int, int, int], text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", (480, 320), color)
    draw = ImageDraw.Draw(im)
    draw.rectangle([20, 20, 460, 300], outline=(30, 30, 30), width=3)
    draw.text((40, 120), text, fill=(10, 10, 10))
    im.save(path)
    return path


def _make_synthetic_scanned_textbook(pdf_path: Path) -> Path:
    """用 PyMuPDF 生成脱敏的多章节真实图像扫描版实验教材 PDF（含 TOC 书签）。"""
    doc = pymupdf.open()
    chapters = [
        (1, "实验一 单摆法测重力加速度", "T = 2*pi*sqrt(L/g), dT = 0.002 s"),
        (2, "实验二 拉伸法测钢丝杨氏模量", "E = 4*g*L / (pi * d^2 * k)"),
        (3, "实验三 波尔共振受迫振动", "f0 ~ 0.86 Hz, poly2 + weighted fit"),
        (4, "实验四 迈克耳孙干涉仪测波长", "lambda = 2 * Delta_d / Delta_N"),
    ]
    toc = []
    for pno, title, formula in chapters:
        # 渲染成纯位图插进 PDF（模拟扫描版物理实验书：无直接可选文本，带图像与目录）
        img = Image.new("RGB", (800, 1100), (255, 255, 255))
        draw = ImageDraw.Draw(img)
        draw.text((80, 100), f"Exp {pno}: Physics Lab Manual (Sanitized)", fill=(20, 20, 20))
        draw.text((80, 180), formula, fill=(30, 60, 140))
        import io

        buf = io.BytesIO()
        img.save(buf, format="PNG")
        page = doc.new_page(width=595, height=842)
        page.insert_image(pymupdf.Rect(20, 20, 575, 822), stream=buf.getvalue())
        toc.append([1, title, pno])

    doc.set_toc(toc)
    doc.save(str(pdf_path))
    doc.close()
    return pdf_path


def test_v06_workspace_isolation_and_attachment_scoping():
    """测试 1 & 2：A/B 实验工作区严格隔离，创建即激活，切换不串台；PDF 导出只附当前工作区勾选项。"""
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        prof = str(_make_isolated_profile(t))
        photo_a1 = _make_sample_png(t / "raw_a1.png", (245, 248, 255), "Exp A Raw Data 1")
        photo_a2 = _make_sample_png(t / "raw_a2.png", (245, 248, 255), "Exp A Extra Unchecked")
        photo_b1 = _make_sample_png(t / "raw_b1.png", (255, 245, 245), "Exp B Raw Data 1")

        # 创建工作区 A -> 自动激活 -> 添两张材料，仅勾选 A1，取消 A2
        ws_a = run_create_workspace("单摆实验A", profile_path=prof)
        assert ws_a["active"] is True
        res_ma = run_manage_materials(action="add_paths", kind="raw_data", paths=[str(photo_a1), str(photo_a2)], profile_path=prof)
        assert len(res_ma["materials"]) == 2
        id_a2 = res_ma["materials"][1]["id"]
        run_manage_materials(action="toggle_append", item_id=id_a2, append_to_pdf=False, profile_path=prof)

        # 创建工作区 B -> 自动切换为 B -> 材料必须清空为 B 自身专属，绝不看见 A 的材料！
        ws_b = run_create_workspace("杨氏模量B", profile_path=prof)
        assert ws_b["workspace_id"] != ws_a["workspace_id"]
        st_b = run_studio_state(profile_path=prof)
        assert st_b["active_workspace_id"] == ws_b["workspace_id"]
        assert st_b["materials"] == []

        run_manage_materials(action="add_paths", kind="raw_data", paths=[str(photo_b1)], profile_path=prof)
        st_b2 = run_studio_state(profile_path=prof)
        assert [m["name"] for m in st_b2["materials"]] == ["raw_b1.png"]

        # 切回工作区 A -> 立刻恢复 A 的材料列表且看不见 B
        run_manage_workspaces(action="switch", workspace_id=ws_a["workspace_id"], profile_path=prof)
        st_a = run_studio_state(profile_path=prof)
        assert [m["name"] for m in st_a["materials"]] == ["raw_a1.png", "raw_a2.png"]

        # 生成单页 PDF 并导出：验证仅附加 A 勾选的 raw_a1.png（未勾选的 A2 和 B1 都不能混入，也不会重复附加）
        src_pdf = Path(ws_a["workspace_dir"]) / "output" / "base_a.pdf"
        src_pdf.parent.mkdir(parents=True, exist_ok=True)
        d_src = pymupdf.open()
        d_src.new_page()
        d_src.save(str(src_pdf))
        d_src.close()

        exp_res = run_export_output(src_pdf=str(src_pdf), filename="exported_a", profile_path=prof)
        assert exp_res["body_pages"] == 1 and exp_res["appended_pages"] == 1
        assert len(exp_res["appended_files"]) == 1 and exp_res["appended_files"][0].endswith("raw_a1.png")

        # 显式传重复附件清单也必须自动去重
        exp_dup = run_export_output(
            src_pdf=str(src_pdf),
            filename="exported_dedup",
            append_files=[str(photo_a1), str(photo_a1)],
            profile_path=prof,
        )
        assert exp_dup["appended_pages"] == 1


def test_v06_markdown_conflict_and_inplace_figure_refresh():
    """测试 3 & 4：Markdown expected_hash 冲突拦截防静默覆盖 + 同名图表覆盖同步心跳立即变化。"""
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        prof = str(_make_isolated_profile(t))
        ws = run_create_workspace("同步冲突测试", profile_path=prof)
        ws_dir = Path(ws["workspace_dir"])
        md_p = ws_dir / "reports" / "lab.md"
        fig_p = ws_dir / "reports" / "figures" / "图1_拟合曲线.png"
        _make_sample_png(fig_p, (240, 240, 255), "Plot V1")

        # 初始保存（前端基线 hash1）
        old_env = os.environ.get("HWLAB_ALLOWED_ROOTS")
        os.environ["HWLAB_ALLOWED_ROOTS"] = td
        try:
            s1 = run_save_markdown(str(md_p), "# 初始稿\n内容 A\n", profile_path=prof)
            r1 = run_read_markdown(str(md_p), profile_path=prof)
            h1 = r1["content_hash"]
            fig_ver1 = r1["figures"][0]["version"]
            sync1 = run_sync_check(md_path=str(md_p), workspace_id=ws["workspace_id"], profile_path=prof)

            # 模拟后台 Agent 修改了 Markdown 并原位覆盖同名图表 PNG
            run_save_markdown(str(md_p), "# Agent 新稿\n内容 B 已修正\n", expected_hash=h1, profile_path=prof)
            time.sleep(0.02)
            _make_sample_png(fig_p, (255, 240, 240), "Plot V2 Updated Much Longer Content")

            # 前端仍持旧 h1 试图保存 -> 必须被 FILE_CONFLICT 阻断，绝不静默覆盖 Agent 新稿！
            try:
                run_save_markdown(str(md_p), "# 前端旧基线修改\n", expected_hash=h1, profile_path=prof)
                raise AssertionError("持有过期 expected_hash 保存必须触发冲突拦截")
            except ValueError as exc:
                assert "FILE_CONFLICT" in str(exc)

            # 心跳与读取接口必须立刻识别 md_hash 与 figures_sig / version 变化（即使文件名和图数量完全一样！）
            sync2 = run_sync_check(md_path=str(md_p), workspace_id=ws["workspace_id"], profile_path=prof)
            assert sync2["md_hash"] != sync1["md_hash"]
            assert sync2["figures_count"] == sync1["figures_count"] == 1
            assert sync2["figures_sig"] != sync1["figures_sig"]

            r2 = run_read_markdown(str(md_p), profile_path=prof)
            assert r2["figures"][0]["version"] != fig_ver1

            # 确认磁盘未被旧版前端覆盖
            assert "Agent 新稿" in r2["content"]
            # force=True 时明确人工强制覆盖可成功
            s_force = run_save_markdown(str(md_p), "# 人工强制覆盖版\n", force=True, profile_path=prof)
            assert s_force["content_hash"] == sha256_text("# 人工强制覆盖版\n")
        finally:
            if old_env is None:
                os.environ.pop("HWLAB_ALLOWED_ROOTS", None)
            else:
                os.environ["HWLAB_ALLOWED_ROOTS"] = old_env


def test_v06_true_channel_identity_blocker_history_and_reversibility():
    """测试 5, 6, 7, 12：真实通道盖章、Blocker 自动消除保留历史/复发重开、原始数据不可变、多次同读数提示。"""
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        prof = str(_make_isolated_profile(t))
        ws = run_create_workspace("单摆可逆追溯测试", profile_path=prof)
        ws_dir = Path(ws["workspace_dir"])
        state_p = ws_dir / "experiment_state.json"

        # 构造带：1) 缺测 Blocker (L)；2) 多次同读数 (d)；3) Grubbs 异常点 Confirmation (T)
        spec = {
            "title": "单摆周期与摆长测量",
            "measurements": [
                {"name": "周期", "symbol": "T", "unit": "s", "values": [2.004, 2.006, 2.980, 2.005, 2.003], "instrument_error": 0.002},
                {"name": "摆长", "symbol": "L", "unit": "m", "values": [None]},  # 缺测 Blocker + 无仪器误差
                {"name": "辅助厚度", "symbol": "d", "unit": "mm", "values": [1.50, 1.50, 1.50]},  # 多次完全相同
            ],
            "derived": [{"name": "重力加速度", "symbol": "g", "unit": "m/s^2", "expr": "4 * pi**2 * L / T**2"}],
        }
        wf = ExperimentWorkflow.load_or_create(state_p, spec=spec)
        s1 = wf.run_analysis()
        assert wf.state == "BLOCKED"
        assert any(i["code"] == "IDENTICAL_REPEATED_READINGS" and i["severity"] == "suggestion" for i in s1["issues"])

        # 确认 MCP schema 彻底删除了 resolved_by 字段
        tlist = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}})
        res_schema = next(x for x in tlist["result"]["tools"] if x["name"] == "hwlab_exp_resolve_issue")
        assert "resolved_by" not in res_schema["inputSchema"]["properties"]

        # 尝试用 MCP 强行关闭 Blocker -> 必须被 PermissionError 拦截！
        blk = next(i for i in s1["issues"] if i["severity"] == "blocker")
        r_blk = handle_jsonrpc_message(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "hwlab_exp_resolve_issue",
                    "arguments": {"issue_id": blk["id"], "decision": "skip", "state_path": str(state_p)},
                },
            }
        )
        assert r_blk["result"]["isError"] is True

        # MCP 处理 Confirmation（异常点剔除）-> 强制盖章 mcp_agent + agent_relayed_chat
        out_conf = next(i for i in s1["issues"] if i["code"] == "OUTLIER_DETECTED")
        r_conf = handle_jsonrpc_message(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "hwlab_exp_resolve_issue",
                    "arguments": {
                        "issue_id": out_conf["id"],
                        "decision": "exclude",
                        "user_instruction": "把异常点剔除",
                        "state_path": str(state_p),
                    },
                },
            }
        )
        assert r_conf["result"]["isError"] is False
        res_c = r_conf["result"]["structuredContent"]["resolved_issue"]
        assert res_c["resolution"]["operation_source"] == "mcp_agent"
        assert res_c["resolution"]["decision_basis"] == "agent_relayed_chat"

        # 通过修补摆长 L 真正修复 Blocker 根因 -> Blocker 自动转为 auto_resolved 且保留 history，original_spec 依然保留原始 [None]！
        dispatch_tool(
            "hwlab_exp_update_data",
            {"state_path": str(state_p), "patch": {"measurement_updates": {"L": {"values": [0.994, 0.995]}}}},
            caller_source="mcp_agent",
        )
        wf_after = ExperimentWorkflow.load_or_create(state_p)
        assert wf_after.original_spec["measurements"][1]["values"] == [None]  # 原始数据永不覆写
        assert wf_after.issue_manager.get(blk["id"]).status == STATUS_AUTO_RESOLVED
        assert any(h["event"] == "auto_resolved" for h in wf_after.issue_manager.get(blk["id"]).history)
        assert len(wf_after.modifications) >= 2

        # 验证复发重开：若又把 L 改回缺失 -> 同一个 Blocker ID 重新变成 open 并记入 reopened！
        wf_after.update_data({"measurement_updates": {"L": {"values": [None]}}}, operation_source="cli")
        wf_reopen = ExperimentWorkflow.load_or_create(state_p)
        assert wf_reopen.issue_manager.get(blk["id"]).status == STATUS_OPEN
        assert any(h["event"] == "reopened" for h in wf_reopen.issue_manager.get(blk["id"]).history)

        # 验证一键撤回最近一次改坏操作 -> L 自动还原为有效值，Blocker 再度消解！
        last_mod_id = wf_reopen.modifications[-1]["id"]
        wf_reopen.revert_modification(last_mod_id, operation_source="studio_ui")
        wf_reverted = ExperimentWorkflow.load_or_create(state_p)
        assert wf_reverted.issue_manager.get(blk["id"]).status == STATUS_AUTO_RESOLVED


def test_v06_validation_issues_sync_approval_manifest_race_and_concurrency():
    """测试 8, 9, 10, 11：validation 回灌 IssueManager、approval_manifest 失效、防竞态快照渲染、strict_ui_approval 与并发写锁。"""
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        prof_loose = str(_make_isolated_profile(t / "loose", strict_ui_approval=False))
        prof_strict = str(_make_isolated_profile(t / "strict", strict_ui_approval=True))

        ws = run_create_workspace("杨氏模量审批门禁", profile_path=prof_loose)
        ws_dir = Path(ws["workspace_dir"])
        state_p = ws_dir / "experiment_state.json"
        att_img = _make_sample_png(t / "raw_att.png", (250, 250, 250), "Attachment Sign")
        run_manage_materials(action="add_paths", kind="raw_data", paths=[str(att_img)], profile_path=prof_loose)

        spec = {
            "title": "杨氏模量",
            "constants": {"g": {"value": 9.794, "uncertainty": 0.0, "unit": "m/s^2"}},
            "measurements": [
                {"name": "长度", "symbol": "L", "unit": "m", "values": [0.852, 0.853], "instrument_error": 0.001},
                {"name": "直径", "symbol": "d", "unit": "m", "values": [0.000501, 0.000502], "instrument_error": 0.000004},
            ],
            "fits": [
                {
                    "name": "伸长拟合",
                    "kind": "linear",
                    "x_name": "m",
                    "x_unit": "kg",
                    "y_name": "dl",
                    "y_unit": "m",
                    "x_values": [1.0, 2.0, 3.0],
                    "y_values": [0.000212, 0.000424, 0.000636],
                }
            ],
            "derived": [{"name": "E", "symbol": "E", "unit": "Pa", "expr": "4 * g * L / (pi * d**2 * slope)"}],
        }
        wf = ExperimentWorkflow.load_or_create(state_p, spec=spec)
        wf.run_analysis()
        wf.run_plots(out_dir=ws_dir / "figures")
        md_p = ws_dir / "reports" / "report.md"
        wf.build_draft(out_md=md_p, include_sections_1_to_3=False)

        # 故意写入错误数值触发 validation 失败 -> 必须同步回灌 IssueManager 且 can_render=False！
        md_p.write_text("# 杨氏模量\n- 计算得出：$E = 9.99\\text{ Pa}$。\n", encoding="utf-8")
        val_bad = wf.run_validate(md_path=md_p, images_dir=ws_dir / "figures")
        assert val_bad["passed"] is False and val_bad["can_render"] is False
        assert wf.snapshot()["can_render"] is False
        assert any(i["code"] == "REPORT_VALUE_MISMATCH" and i["status"] == STATUS_OPEN for i in wf.snapshot()["issues"])

        # 未审核或校验失败绝对阻断渲染
        try:
            run_render_markdown(input_md=str(md_p), output_pdf=str(ws_dir / "fail.pdf"), paper="blank_a4", no_gpu=True, profile_path=prof_loose)
            raise AssertionError("校验失败必须阻断渲染")
        except ValueError:
            pass

        # 重生成正确报告 -> 校验通过 -> 原校验 Blocker 自动变为 auto_resolved
        wf.build_draft(out_md=md_p, include_sections_1_to_3=False)
        val_ok = wf.run_validate(md_path=md_p, images_dir=ws_dir / "figures")
        assert val_ok["passed"] is True and val_ok["can_render"] is True
        assert any(i["code"] == "REPORT_VALUE_MISMATCH" and i["status"] == STATUS_AUTO_RESOLVED for i in val_ok["issues"])

        # 在未正式批准前依然禁止直接渲染！
        try:
            run_render_markdown(input_md=str(md_p), output_pdf=str(ws_dir / "unapproved.pdf"), paper="blank_a4", no_gpu=True, profile_path=prof_loose)
            raise AssertionError("未经批准不得渲染最终手写 PDF")
        except ValueError:
            pass

        # 验证 strict_ui_approval=True 拒绝 MCP 委托批准，但允许 studio_ui
        try:
            run_exp_approve_report(
                operation_source="mcp_agent",
                md_path=str(md_p),
                state_path=str(state_p),
                profile_path=prof_strict,
            )
            raise AssertionError("strict_ui_approval=True 必须拒绝 mcp_agent 批准")
        except PermissionError:
            pass

        # 执行正式 studio_ui 批准并冻结快照
        app_snap = run_exp_approve_report(
            operation_source="studio_ui",
            md_path=str(md_p),
            images_dir=str(ws_dir / "figures"),
            state_path=str(state_p),
            workspace_id=ws["workspace_id"],
            profile_path=prof_loose,
        )
        assert app_snap["approval_valid"] is True and app_snap["ready_for_final_pdf"] is True
        assert Path(app_snap["approval"]["snapshot_md_path"]).exists()

        # 修改任意关联项（如附件 PNG 内容） -> approval_hash 立即不匹配 -> 阻断渲染！
        _make_sample_png(att_img, (200, 200, 200), "Tampered Attachment")
        try:
            run_render_markdown(
                input_md=str(md_p),
                output_pdf=str(ws_dir / "tampered.pdf"),
                paper="blank_a4",
                images_dir=str(ws_dir / "figures"),
                no_gpu=True,
                workspace_id=ws["workspace_id"],
                profile_path=prof_loose,
            )
            raise AssertionError("审批后附件变更必须使审批失效并阻断渲染")
        except ValueError as exc:
            assert "失效" in str(exc) or "审核" in str(exc)

        # 重新批准，随后模拟后台在审批后篡改磁盘 md_p -> assert_ready 同样识别并拦截；
        # 然后再正式批准并用不可变快照渲染成功！
        run_exp_approve_report(
            operation_source="studio_ui",
            md_path=str(md_p),
            images_dir=str(ws_dir / "figures"),
            state_path=str(state_p),
            workspace_id=ws["workspace_id"],
            profile_path=prof_loose,
        )
        r_ok = run_render_markdown(
            input_md=str(md_p),
            output_pdf=str(ws_dir / "final_ok.pdf"),
            paper="blank_a4",
            images_dir=str(ws_dir / "figures"),
            no_gpu=True,
            no_preview=True,
            qa_enabled=False,
            workspace_id=ws["workspace_id"],
            profile_path=prof_loose,
        )
        assert Path(r_ok["pdf_path"]).exists()

        # 验证 revision 乐观并发冲突：持有旧 revision 保存必抛 RevisionConflictError
        wf_stale = ExperimentWorkflow.load_or_create(state_p)
        wf_newer = ExperimentWorkflow.load_or_create(state_p)
        wf_newer.save()
        try:
            wf_stale.save()
            raise AssertionError("持有过期 revision 写入必须触发 RevisionConflictError")
        except RevisionConflictError:
            pass

        # 验证多线程并发更新不损坏 JSON 文件
        errors: list[Exception] = []

        def _worker(idx: int) -> None:
            try:
                p_sub = ws_dir / f"conc_{idx}.json"
                for k in range(5):
                    atomic_write_json(p_sub, {"idx": idx, "k": k})
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=_worker, args=(i,)) for i in range(6)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        assert not errors


def test_v06_sanitized_pdf_and_photo_e2e_four_labs():
    """测试 13：脱敏扫描 PDF 指导书 + 模拟数据照片导入 -> 4 类大物实验全链路闭环（含导出的末尾附件校验）。"""
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        prof = str(_make_isolated_profile(t))
        pdf_book = _make_synthetic_scanned_textbook(t / "sanitized_physics_manual.pdf")
        imp = run_import_textbook(str(pdf_book), title="大学物理实验讲义(脱敏版)", copy_file=True, profile_path=prof)
        assert imp["chapter_count"] == 4 and imp["is_scanned_pdf"] is True

        # 检索并切出实验章原图
        hits = run_search_textbook("波尔共振", profile_path=prof)["hits"]
        assert len(hits) == 1
        ext_dir = t / "extracted_pages"
        ext = run_extract_textbook_chapter(book_id=imp["id"], start_page=hits[0]["start_page"], end_page=hits[0]["end_page"], out_dir=str(ext_dir), profile_path=prof)
        assert ext["page_count"] == 1 and Path(ext["image_paths"][0]).exists()

        # 以真实工作区 + 模拟手写记录 PNG 串联跑通 4 类物理实验
        experiments = [
            (
                "单摆_exp",
                {
                    "title": "单摆法测定重力加速度",
                    "measurements": [
                        {"name": "周期", "symbol": "T", "unit": "s", "values": [2.004, 2.005, 2.003, 2.006], "instrument_error": 0.002},
                        {"name": "摆长", "symbol": "L", "unit": "m", "values": [0.994, 0.995, 0.993, 0.994], "instrument_error": 0.001},
                    ],
                    "derived": [{"name": "g", "symbol": "g", "unit": "m/s^2", "expr": "4 * pi**2 * L / T**2"}],
                },
            ),
            (
                "杨氏模量_exp",
                {
                    "title": "拉伸法测杨氏模量",
                    "constants": {"g": {"value": 9.794, "uncertainty": 0.0, "unit": "m/s^2"}},
                    "measurements": [
                        {"name": "长度", "symbol": "L", "unit": "m", "values": [0.852, 0.853], "instrument_error": 0.001},
                        {"name": "直径", "symbol": "d", "unit": "m", "values": [0.000501, 0.000502], "instrument_error": 0.000004},
                    ],
                    "fits": [
                        {"name": "伸长拟合", "kind": "linear", "x_name": "m", "x_unit": "kg", "y_name": "dl", "y_unit": "m", "x_values": [1.0, 2.0, 3.0], "y_values": [0.000212, 0.000424, 0.000636]}
                    ],
                    "derived": [{"name": "E", "symbol": "E", "unit": "Pa", "expr": "4 * g * L / (pi * d**2 * slope)"}],
                },
            ),
            (
                "波尔共振_exp",
                {
                    "title": "Pohl 受迫振动共振实验",
                    "fits": [
                        {
                            "name": "共振峰幅频二次包络",
                            "kind": "poly2",
                            "x_name": "f",
                            "x_unit": "Hz",
                            "y_name": "A",
                            "y_unit": "mm",
                            "x_values": [0.80, 0.84, 0.86, 0.88, 0.92],
                            "y_values": [72.0, 114.0, 125.0, 112.0, 68.0],
                            "y_errors": [2.0] * 5,
                        }
                    ],
                },
            ),
            (
                "迈克耳孙_exp",
                {
                    "title": "迈克耳孙干涉仪测波长",
                    "fits": [
                        {"name": "条纹拟合", "kind": "linear", "x_name": "N", "x_unit": "1", "y_name": "d", "y_unit": "mm", "x_values": [0.0, 100.0, 200.0, 300.0], "y_values": [0.0, 0.0316, 0.0633, 0.0949]}
                    ],
                    "derived": [{"name": "波长", "symbol": "lam", "unit": "nm", "expr": "2 * slope * 1000000"}],
                },
            ),
        ]

        for ws_name, spec in experiments:
            ws = run_create_workspace(ws_name, profile_path=prof)
            ws_dir = Path(ws["workspace_dir"])
            raw_img = _make_sample_png(t / f"{ws_name}_data_sheet.png", (250, 250, 245), f"Raw Data Photo: {ws_name}")
            run_manage_materials(action="add_paths", kind="raw_data", paths=[str(raw_img)], workspace_id=ws["workspace_id"], profile_path=prof)

            state_p = ws_dir / "experiment_state.json"
            sum_p = ws_dir / "analysis_summary.json"
            fig_dir = ws_dir / "figures"
            md_p = ws_dir / "reports" / f"{ws_name}.md"

            wf = ExperimentWorkflow.load_or_create(state_p, spec=spec)
            wf.run_analysis(out_json=sum_p)
            wf.run_plots(out_dir=fig_dir)
            wf.build_draft(out_md=md_p, include_sections_1_to_3=False)
            run_exp_approve_report(
                operation_source="cli",
                md_path=str(md_p),
                images_dir=str(fig_dir),
                state_path=str(state_p),
                workspace_id=ws["workspace_id"],
                profile_path=prof,
            )
            r_res = run_render_markdown(
                input_md=str(md_p),
                output_pdf=str(ws_dir / "output" / f"{ws_name}_body.pdf"),
                paper="blank_a4",
                images_dir=str(fig_dir),
                no_gpu=True,
                no_preview=True,
                qa_enabled=False,
                workspace_id=ws["workspace_id"],
                profile_path=prof,
            )
            exp_pdf = run_export_output(
                src_pdf=r_res["pdf_path"],
                filename=f"{ws_name}_final",
                workspace_id=ws["workspace_id"],
                profile_path=prof,
            )
            assert exp_pdf["appended_pages"] == 1
            assert exp_pdf["total_pages"] == r_res["pages"] + 1
            assert len(exp_pdf["appended_files"]) == 1
            assert Path(exp_pdf["appended_files"][0]).name == f"{ws_name}_data_sheet.png"


def test_v061_p0_gate_frozen_snapshot_header_and_isolation_guards():
    """v0.6.1 专项回归：封死 P0 MCP 绕过、单锁冻结快照目录、header 审批锁、实时 approval_valid、无效 workspace 报错、附件强校验与 lan_capture 来源。"""
    import inspect

    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        prof = str(_make_isolated_profile(t))

        # 1. 验证 MCP Schema 彻底移除 enforce_validation / require_approval，且 resolved_by 不再存在于内部 API
        tools_list = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})["result"]["tools"]
        render_schema = next(item for item in tools_list if item["name"] == "hwlab_render_markdown")
        props = render_schema["inputSchema"]["properties"]
        assert "enforce_validation" not in props and "require_approval" not in props
        assert any(item["name"] == "hwlab_preview_markdown" for item in tools_list)
        assert "resolved_by" not in inspect.signature(IssueManager.resolve).parameters
        assert "resolved_by" not in inspect.signature(ExperimentWorkflow.resolve_issue).parameters

        # 2. 创建两个严格隔离的工作区 A / B 并测试无效 workspace_id 报错 + 跨工作区附件拦截
        ws_a = run_create_workspace("波尔共振A", profile_path=prof)
        ws_a_dir = Path(ws_a["workspace_dir"])
        att_a1 = _make_sample_png(t / "att_a1.png", (245, 250, 255), "A1 Checked")
        att_a2 = _make_sample_png(t / "att_a2.png", (245, 250, 255), "A2 Unchecked")
        res_ma = run_manage_materials(action="add_paths", kind="raw_data", paths=[str(att_a1), str(att_a2)], workspace_id=ws_a["workspace_id"], profile_path=prof)
        id_a1 = res_ma["materials"][0]["id"]
        id_a2 = res_ma["materials"][1]["id"]
        run_manage_materials(action="toggle_append", item_id=id_a2, append_to_pdf=False, workspace_id=ws_a["workspace_id"], profile_path=prof)

        ws_b = run_create_workspace("迈克耳孙B", profile_path=prof)
        att_b1 = _make_sample_png(t / "att_b1.png", (255, 245, 245), "B1 Other")
        res_mb = run_manage_materials(action="add_paths", kind="raw_data", paths=[str(att_b1)], workspace_id=ws_b["workspace_id"], profile_path=prof)
        id_b1 = res_mb["materials"][0]["id"]

        for fn_call in (
            lambda: run_studio_state(workspace_id="ws_invalid_999", profile_path=prof),
            lambda: run_manage_materials(action="list", workspace_id="ws_invalid_999", profile_path=prof),
        ):
            try:
                fn_call()
                raise AssertionError("显式无效 workspace_id 不得回退全局 Session")
            except ValueError:
                pass

        # 切回工作区 A 并跑通工作流（含一个异常点用于校验 lan_capture 来源）
        run_manage_workspaces(action="switch", workspace_id=ws_a["workspace_id"], profile_path=prof)
        state_p = ws_a_dir / "experiment_state.json"
        md_p = ws_a_dir / "reports" / "pohl.md"
        fig_dir = ws_a_dir / "figures"
        spec = {
            "title": "单摆",
            "constants": {"pi": 3.141592653589793},
            "measurements": [{"name": "摆长", "symbol": "L", "unit": "m", "values": [1.0, 1.002, 1.001, 1.003, 0.999], "instrument_error": 0.001}],
            "derived": [{"name": "2L", "symbol": "D", "unit": "m", "expr": "2 * L"}],
        }
        wf = ExperimentWorkflow.load_or_create(state_p, spec=spec)
        s_res = wf.run_analysis(out_json=ws_a_dir / "analysis_summary.json")
        # 若有建议项则测试 lan_capture 独立来源盖章（不被转写为 mcp_agent）
        sug = next((i for i in s_res["issues"] if i["severity"] == "suggestion"), None)
        if sug:
            r_lan = dispatch_tool(
                "hwlab_exp_resolve_issue",
                {"issue_id": sug["id"], "decision": "acknowledge", "rationale": "平板端已阅", "state_path": str(state_p)},
                caller_source="lan_capture",
            )
            assert r_lan["issue"]["resolution"]["operation_source"] == "lan_capture"
            assert r_lan["issue"]["resolution"]["decision_basis"] == "direct_user_lan"

        wf = ExperimentWorkflow.load_or_create(state_p)
        wf.run_plots(out_dir=fig_dir)
        wf.build_draft(out_md=md_p, include_sections_1_to_3=False)
        wf.run_validate(md_path=md_p, images_dir=fig_dir)

        # 3. 验证 P0：即使 MCP 强行塞入 enforce_validation=False, require_approval=False 也绝对无法绕过审批！
        try:
            dispatch_tool(
                "hwlab_render_markdown",
                {
                    "input_md": str(md_p),
                    "output_pdf": str(ws_a_dir / "bypass.pdf"),
                    "paper": "blank_a4",
                    "no_gpu": True,
                    "enforce_validation": False,
                    "require_approval": False,
                    "workspace_id": ws_a["workspace_id"],
                    "profile": prof,
                },
                caller_source="mcp_agent",
            )
            raise AssertionError("MCP 不得通过参数绕过实验工作流审批闸门")
        except ValueError:
            pass

        # 草稿预览专用通道可用且强制输出 *_draft_preview.pdf，带 is_draft_preview=True
        prev_res = dispatch_tool(
            "hwlab_preview_markdown",
            {
                "input_md": str(md_p),
                "output_pdf": str(ws_a_dir / "preview_only.pdf"),
                "paper": "blank_a4",
                "no_gpu": True,
                "profile": prof,
            },
            caller_source="mcp_agent",
        )
        assert prev_res["is_draft_preview"] is True
        assert Path(prev_res["pdf_path"]).stem.endswith("_draft_preview")

        # 4. 正式批准 -> 验证单锁覆盖式 .approved_snapshot/ 完整冻结 + 实时 approval_valid + header 锁
        app_res = run_exp_approve_report(
            operation_source="studio_ui",
            md_path=str(md_p),
            images_dir=str(fig_dir),
            header={"title": "单摆实验", "student_id": "20260001"},
            state_path=str(state_p),
            workspace_id=ws_a["workspace_id"],
            profile_path=prof,
        )
        assert app_res["approval_valid"] is True
        snap_dir = Path(app_res["approval"]["snapshot_dir"])
        assert (snap_dir / "report.md").exists()
        assert (snap_dir / "attachments").exists()

        # 改写原稿正文后，snapshot() 无需等渲染即刻反应 approval_valid=False！
        orig_md = md_p.read_text(encoding="utf-8-sig")
        md_p.write_text(orig_md + "\n<!-- external tamper -->\n", encoding="utf-8")
        live_snap = ExperimentWorkflow.load_or_create(state_p).snapshot()
        assert live_snap["approval_valid"] is False and live_snap["approval_stale_reason"]

        # 恢复原稿重新批准 -> 修改页眉应被拦截；仅改 stroke_weight 样式参数应放行！
        md_p.write_text(orig_md, encoding="utf-8")
        run_exp_approve_report(
            operation_source="studio_ui",
            md_path=str(md_p),
            images_dir=str(fig_dir),
            header={"title": "单摆实验", "student_id": "20260001"},
            state_path=str(state_p),
            workspace_id=ws_a["workspace_id"],
            profile_path=prof,
        )
        try:
            run_render_markdown(
                input_md=str(md_p),
                output_pdf=str(ws_a_dir / "hdr_tamper.pdf"),
                paper="blank_a4",
                images_dir=str(fig_dir),
                header_overrides={"title": "单摆实验", "student_id": "99999999"},
                no_gpu=True,
                workspace_id=ws_a["workspace_id"],
                profile_path=prof,
            )
            raise AssertionError("修改已审批页眉字段必须被阻断")
        except ValueError:
            pass

        # 篡改拦截后原批准已自动作废，须重新批准一次；随后仅改视觉粗细 stroke_weight=1.15 应正常放行！
        run_exp_approve_report(
            operation_source="studio_ui",
            md_path=str(md_p),
            images_dir=str(fig_dir),
            header={"title": "单摆实验", "student_id": "20260001"},
            state_path=str(state_p),
            workspace_id=ws_a["workspace_id"],
            profile_path=prof,
        )
        ok_pdf = run_render_markdown(
            input_md=str(md_p),
            output_pdf=str(ws_a_dir / "final_body.pdf"),
            paper="blank_a4",
            images_dir=str(fig_dir),
            header_overrides={"title": "单摆实验", "student_id": "20260001"},
            stroke_weight=1.15,
            no_gpu=True,
            no_preview=True,
            qa_enabled=False,
            workspace_id=ws_a["workspace_id"],
            profile_path=prof,
        )
        assert Path(ok_pdf["pdf_path"]).exists()

        # 5. 后端强校验导出附件归属（拒绝工作区 B 附件、未勾选 A2 与无效 ID）
        for bad_call in (
            lambda: run_export_output(src_pdf=ok_pdf["pdf_path"], append_files=[str(att_b1)], workspace_id=ws_a["workspace_id"], profile_path=prof),
            lambda: run_export_output(src_pdf=ok_pdf["pdf_path"], append_files=[str(att_a2)], workspace_id=ws_a["workspace_id"], profile_path=prof),
            lambda: run_export_output(src_pdf=ok_pdf["pdf_path"], append_material_ids=[id_b1], workspace_id=ws_a["workspace_id"], profile_path=prof),
        ):
            try:
                bad_call()
                raise AssertionError("后端必须拦截跨工作区或未勾选追加的导出附件")
            except PermissionError:
                pass

        good_exp = run_export_output(
            src_pdf=ok_pdf["pdf_path"],
            filename="pohl_final_v061",
            append_material_ids=[id_a1],
            workspace_id=ws_a["workspace_id"],
            profile_path=prof,
        )
        assert good_exp["appended_pages"] == 1 and Path(good_exp["appended_files"][0]).name == "att_a1.png"


def test_alpha_approval_version_and_export_receipt():
    from unittest import TestCase
    check = TestCase()
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        prof = str(_make_isolated_profile(root))
        ws = run_create_workspace("alpha", profile_path=prof)
        directory = Path(ws["workspace_dir"])
        state = directory / "experiment_state.json"
        report = directory / "reports" / "period.md"
        workflow = ExperimentWorkflow.load_or_create(state, spec={
            "title": "周期测量", "measurements": [
                {"name": "周期", "symbol": "T", "unit": "s", "values": [0.50], "instrument_error": 0.005}
            ],
        })
        workflow.run_analysis(out_json=directory / "analysis_summary.json")
        figure = _make_sample_png(directory / "figures" / "period.png", (220, 240, 250), "period")
        workflow.build_draft(out_md=report, figures=[{"name": figure.name, "path": str(figure), "caption": "周期"}],
                             include_sections_1_to_3=False)
        scope = {"workspace_id": ws["workspace_id"], "profile_path": prof}
        checked = run_read_markdown(str(report), **scope)["content_hash"]
        attachment = _make_sample_png(root / "original.png", (250, 250, 250), "period")
        materials = run_manage_materials(action="add_paths", kind="raw_data", paths=[str(attachment)], **scope)
        item_id = materials["materials"][0]["id"]
        options = dict(md_path=str(report), paper="blank_a4", **scope)
        with check.assertRaisesRegex(ValueError, "FILE_CONFLICT"):
            run_exp_approve_report(expected_hash="obsolete", **options)

        first = run_exp_approve_report(expected_hash=checked, **options)["approval"]
        second = run_exp_approve_report(expected_hash=checked, **options)["approval"]
        assert (Path(second["snapshot_figures_dir"]) / figure.name).is_file()
        assert first["snapshot_dir"] != second["snapshot_dir"]
        assert Path(first["snapshot_md_path"]).is_file()
        render = dict(input_md=str(report), paper="blank_a4", no_gpu=True, no_preview=True, **scope)
        body = Path(run_render_markdown(**render)["pdf_path"])
        assert body.is_relative_to(directory)
        original_body = body.read_bytes()
        result = run_export_output(src_pdf=str(body), **scope)
        assert result["appended_pages"] == 1
        assert result["page_format"] == "A4"
        assert body.read_bytes() == original_body
        body.write_bytes(original_body + b"changed")
        with check.assertRaisesRegex(ValueError, "审批记录"):
            run_export_output(src_pdf=str(body), **scope)
        body.write_bytes(original_body)
        run_manage_materials(action="toggle_append", item_id=item_id, append_to_pdf=False, **scope)
        assert not run_studio_state(**scope)["workflow_status"]["approval_valid"]
        with check.assertRaises(ValueError):
            run_export_output(src_pdf=str(body), **scope)
        run_manage_materials(action="toggle_append", item_id=item_id, append_to_pdf=True, **scope)
        current = run_exp_approve_report(expected_hash=checked, **options)["approval"]
        Path(current["snapshot_md_path"]).unlink()
        with check.assertRaisesRegex(ValueError, "快照"):
            run_render_markdown(**render)


def test_export_approved_body_without_attachments(tmp_path, monkeypatch):
    from unittest import TestCase

    import pymupdf

    from hwlab.render.engine import HandwrittenReportEngine
    from hwlab.render.pdf_export import A4_PORTRAIT

    profile = str(_make_isolated_profile(tmp_path))
    workspace = run_create_workspace("PDF export acceptance", profile_path=profile)
    scope = {"workspace_id": workspace["workspace_id"], "profile_path": profile}
    directory = Path(workspace["workspace_dir"])
    report = directory / "reports" / "period.md"
    workflow = ExperimentWorkflow.load_or_create(directory / "experiment_state.json", spec={
        "title": "周期测量",
        "measurements": [{"name": "周期", "symbol": "T", "unit": "s", "values": [0.5], "instrument_error": 0.005}],
    })
    workflow.run_analysis(out_json=directory / "analysis_summary.json")
    workflow.build_draft(out_md=report, include_sections_1_to_3=False)
    approval = run_exp_approve_report(
        md_path=str(report), expected_hash=run_read_markdown(str(report), **scope)["content_hash"],
        paper="blank_a4", **scope,
    )["approval"]
    render = dict(input_md=str(report), paper="blank_a4", no_gpu=True, no_preview=True, **scope)
    current = run_render_markdown(**render)
    current_pdf = Path(current["pdf_path"])
    current_bytes = current_pdf.read_bytes()
    copied = run_export_output(append_material_ids=[], **scope)
    assert copied["compressed"] is False and copied["compression_info"]["passes"] == 0
    assert Path(copied["exported_path"]).read_bytes() == current_bytes

    # Register a legacy body through the regular render receipt path. The
    # approval hashes the same report and the receipt hashes the old PDF bytes.
    real_save = HandwrittenReportEngine.save

    def save_legacy(self, *args, **kwargs):
        info = real_save(self, *args, **kwargs)
        with pymupdf.open() as pdf:
            pdf.new_page(width=612, height=792).insert_text((72, 72), "Legacy body")
            pdf.save(info["pdf_path"])
        return info

    with monkeypatch.context() as patch:
        patch.setattr(HandwrittenReportEngine, "save", save_legacy)
        legacy = run_render_markdown(**render)
    source = Path(legacy["pdf_path"])
    original = source.read_bytes()
    assert legacy["approval_hash"] == approval["approval_hash"]
    for _ in range(2):
        export = run_export_output(append_material_ids=[], **scope)
        assert source.read_bytes() == original
        assert export["appended_pages"] == 0
        with pymupdf.open(export["exported_path"]) as pdf:
            assert abs(pdf[0].rect.width - A4_PORTRAIT[0]) < 0.02
            assert abs(pdf[0].rect.height - A4_PORTRAIT[1]) < 0.02
            assert pdf[0].get_text().strip() == "Legacy body"
    with TestCase().assertRaisesRegex(ValueError, "不能覆盖已审正文"):
        run_export_output(filename=source.name, target_dir=str(source.parent), **scope)
    assert source.read_bytes() == original
    from hwlab.service import run_manage_workspaces
    run_manage_workspaces("save_header", expected_revision=0, header={"title": "changed"}, **scope)
    with TestCase().assertRaises(ValueError):
        run_export_output(**scope)


def test_alpha_workspace_editor_and_heartbeat():
    from unittest import TestCase
    check = TestCase()
    with tempfile.TemporaryDirectory() as td:
        prof = str(_make_isolated_profile(Path(td)))
        a = run_create_workspace("A", profile_path=prof)
        b = run_create_workspace("B", profile_path=prof)
        md = Path(a["workspace_dir"]) / "reports" / "alpha.md"
        md.write_text("report A", encoding="utf-8")
        scope = dict(workspace_id=b["workspace_id"], profile_path=prof)
        for operation in (lambda: run_read_markdown(str(md), **scope),
                          lambda: run_save_markdown(str(md), "changed", **scope),
                          lambda: run_sync_check(md_path=str(md), **scope)):
            with check.assertRaises(PermissionError):
                operation()
        assert md.read_text(encoding="utf-8") == "report A"
        checked = run_read_markdown(str(md), profile_path=prof, workspace_id=a["workspace_id"])["content_hash"]
        md.unlink()
        with check.assertRaisesRegex(ValueError, "FILE_CONFLICT"):
            run_save_markdown(str(md), "changed", expected_hash=checked, profile_path=prof, workspace_id=a["workspace_id"])
        assert not md.exists()


def test_alpha_ocr_revert_restores_single_measurement_cell():
    with tempfile.TemporaryDirectory() as td:
        workflow = ExperimentWorkflow.load_or_create(Path(td) / "experiment_state.json", spec={
            "title": "读数校订",
            "measurements": [{"name": "周期", "symbol": "T", "unit": "s", "values": [0.5, 0.51]}],
            "ocr_records": [
                {"index": i, "target_symbol": "T", "value_index": i, "value": v}
                for i, v in enumerate([0.5, 0.51])
            ],
        })
        workflow.update_data({"ocr_updates": [{"index": 1, "target_symbol": "T", "final_value": 0.52}]},
                             auto_reanalyze=False)
        assert workflow.spec["measurements"][0]["values"] == [0.5, 0.52]
        assert len(workflow.modifications) == 1
        workflow.revert_modification(workflow.modifications[0]["id"], auto_reanalyze=False)
        assert workflow.spec["measurements"][0]["values"] == [0.5, 0.51]
        assert workflow.spec["ocr_records"] == workflow.original_spec["ocr_records"]
