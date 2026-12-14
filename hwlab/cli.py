"""
HandwritingLab 命令行工具 (hwlab CLI — 薄交互壳，全部业务编排委托 hwlab.service)

子命令体系：
  hwlab bootstrap         — 一键零配置开箱引导（初始化 + 底模补齐 + 宿主自动配置 + 体检）
  hwlab setup-models      — 自动拉取或导入 FontDiffuser 源码与底模权重
  hwlab status            — 实时查看后台渲染/微调进度、速度与剩余时间
  hwlab doctor            — 环境、全硬件(CUDA/XPU/MPS/CPU)、字体、权重与字库体检
  hwlab init              — 初始化本地隐私隔离区 local/ 与个人配置
  hwlab sheet generate    — 生成 150 / 300 / 300-delta 采字表及 --from-md / --chars 补充页
  hwlab sheet extract     — 自动纠偏切片并同步产出 chars_96 / chars_natural
  hwlab sheet coverage    — 基于 Unicode IDS 量化评估当前亲笔字库部件与结构覆盖率
  hwlab train             — 启动全硬件自适应防过拟合个人笔迹微调
  hwlab render <md>       — Markdown + 图表一键输出多页手写 PDF（含 --qa 质检开关）
  hwlab qa sheet|repair   — 生成双列审字质检板 / 高 CFG 外科手术定向纠错
  hwlab workspace create  — 一键建立标准实验/文档工作区目录
  hwlab ingest <img_path> — 本地特征预判与按类别自动规范命名归档
  hwlab mcp               — 启动标准 JSON-RPC 2.0 over stdio MCP Server
"""

from __future__ import annotations

import argparse
import json
import shutil
from contextlib import redirect_stdout
from pathlib import Path
import sys
from typing import Dict, List, Optional

from hwlab import __version__
from hwlab.config import personal_home
from hwlab.diagnostics import diagnostics_report, run_recorded
from hwlab.storage import atomic_write_json
from hwlab.config import find_project_root
from hwlab.data.ingest import VALID_CATEGORIES
from hwlab.service import (
    run_analyze_experiment,
    run_build_qa_sheet,
    run_create_workspace,
    run_doctor,
    run_exp_approve_report,
    run_exp_resolve_issue,
    run_exp_revert_modification,
    run_exp_status,
    run_exp_update_data,
    run_extract_sheets,
    run_extract_textbook_chapter,
    run_generate_report_draft,
    run_generate_sheet,
    run_import_textbook,
    run_ingest_image,
    run_list_textbooks,
    run_manage_workspaces,
    run_plot_experiment,
    run_render_markdown,
    run_export_output,
    run_repair_glyphs,
    run_search_textbook,
    run_sheet_coverage,
    run_status,
    run_train,
    run_validate_report,
)


def _parse_kv_pairs(pairs: Optional[List[str]]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for item in pairs or []:
        if "=" in item:
            k, v = item.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def _emit_json(data: object) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2))


def cmd_doctor(args: argparse.Namespace) -> int:
    report = run_doctor(args.profile)
    if args.json:
        _emit_json(report)
        return 0
    hw = report.get("hardware") or {}
    gpu = report["gpu"]
    m = report["models"]
    g = report["glyphs"]
    print(f"=== HandwritingLab v{report['version']} 环境体检 ===")
    print(f"项目根目录 : {report['project_root']}")
    print(f"当前配置   : {report['profile_path']}")
    backend = hw.get("backend") or gpu.get("backend") or ("cuda" if gpu.get("available") else "cpu")
    if backend == "cuda":
        free_s = f", 可用 {hw['vram_free_gb']} GB" if hw.get("vram_free_gb") is not None else ""
        print(
            f"加速硬件   : [OK] CUDA · {gpu['name']} ({gpu['vram_gb']} GB{free_s}) | "
            f"档位={hw.get('tier')} | 精度={hw.get('amp_dtype')} | 功耗={hw.get('power_mode', 'balanced')} | "
            f"自动批={hw.get('recommended_infer_batch')} | 步数={hw.get('recommended_steps')} | 变体上限={hw.get('recommended_max_variants')}"
        )
    elif backend == "xpu":
        vram_s = f" ({gpu['vram_gb']} GB)" if gpu.get("vram_gb") else ""
        print(
            f"加速硬件   : [OK] Intel XPU 核显/显卡 · {gpu.get('name')}{vram_s} | "
            f"精度={hw.get('amp_dtype')} | 功耗={hw.get('power_mode', 'balanced')} | "
            f"自动批={hw.get('recommended_infer_batch')} | 步数={hw.get('recommended_steps')}"
        )
    elif backend == "mps":
        print(
            f"加速硬件   : [OK] Apple Silicon MPS · {gpu.get('name')} | "
            f"精度={hw.get('amp_dtype')} | 功耗={hw.get('power_mode', 'balanced')} | "
            f"自动批={hw.get('recommended_infer_batch')} | 步数={hw.get('recommended_steps')}"
        )
    else:
        ram_s = f", RAM {hw['system_ram_gb']} GB" if hw.get("system_ram_gb") else ""
        bf16_tag = "oneDNN bf16" if hw.get("cpu_bf16_fast") else "fp32"
        print(
            f"加速硬件   : [CPU/核显轻量模式] {hw.get('device_name', 'CPU')} "
            f"(后台安全线程 {hw.get('safe_cpu_threads', '?')}/{hw.get('cpu_cores', '?')}{ram_s}) | "
            f"精度={bf16_tag} | 自动 hybrid 亲笔直出 + 步数={hw.get('recommended_steps')} + 免微调开箱可用"
        )
        if hw.get("diagnostic_warning"):
            print(f"  ⚠️ 诊断  : {hw['diagnostic_warning']}")
        if hw.get("diagnostic_fix_cmd"):
            print(f"  💡 修复  : {hw['diagnostic_fix_cmd']}")
    print(f"底模引擎   : {'[OK] 已就绪' if m.get('base_models_ready') else '[MISS] 运行 hwlab setup-models 补齐'}")
    p_tag = "[OK]" if m["personal_ckpt_ready"] else ("[零微调可用]" if m.get("zero_finetune_ready") else "[MISS]")
    print(f"个人权重   : {p_tag} {m['personal_ckpt_dir']} ({m['personal_ckpt_mb']} MB)")
    print(f"亲笔字库   : {'[OK]' if g['natural_index_ready'] else '[MISS]'} {g['natural_unique_chars']} 字符 / {g['natural_compounds']} 复合角标")
    print(f"AI 缓存库  : {g['ai_cached_chars']} 个已缓存汉字")
    print(f"系统字体   : song={report['fonts']['song']} | kai={report['fonts']['kai']}")
    print(f"默认纸张   : {report['paper']}")
    return 0


def cmd_glyph_export(args):
    from hwlab.config import ProfileConfig
    from hwlab.glyph_library import Library
    from hwlab.render.math_ast import LATEX_MACROS, OPERATORS

    paths = ProfileConfig.load(args.profile).paths
    lib = Library(paths.dataset_dir, paths.glyph_cache_dir if args.include_ai else None)
    commands = {**LATEX_MACROS, **{chr(92)+key: val for key, val in OPERATORS.items()}}
    manifest = lib.export(args.target, args.labels, include_ai=args.include_ai,
                          include_unknown=args.include_unknown, commands=commands)
    _emit_json({"samples": len(manifest["samples"]), "locks": len(manifest["locks"])})
    return 0


def cmd_migrate_home(args):
    from hwlab.assets import migrate_home
    _emit_json(migrate_home(args.source or find_project_root() / "local", args.destination))
    return 0


def cmd_import_results(args):
    from hwlab.experiment import ExperimentWorkflow
    state = Path(args.workspace).resolve(strict=True) / "experiment_state.json"
    if not state.is_file():
        raise ValueError("请先在当前项目建立实验分析")
    workflow = ExperimentWorkflow.load_or_create(state)
    _emit_json(workflow.import_results(args.package))
    return 0


def cmd_init(args: argparse.Namespace) -> int:
    root = find_project_root()
    local_dir = personal_home(root)
    for sub in ("templates", "filled_sheets", "dataset", "ckpt", "glyph_cache", "papers", "output"):
        (local_dir / sub).mkdir(parents=True, exist_ok=True)
    dst_profile = local_dir / "profile.yaml"
    src_example = root / "configs" / "profiles" / "example_profile.yaml"
    if dst_profile.exists() and not args.force:
        print(f"[Init] 个人配置文件已存在（保留原内容）: {dst_profile}")
    else:
        shutil.copy2(src_example, dst_profile)
        print(f"[Init] 已创建本地个人配置文件: {dst_profile}")
    return 0


def cmd_sheet_generate(args: argparse.Namespace) -> int:
    res = run_generate_sheet(
        preset=args.preset,
        from_md=args.from_md,
        compound_only=args.compound_only,
        top_k=args.top_k,
        variants=args.variants,
        extra_chars=args.chars,
        out_dir=args.out_dir,
        profile_path=args.profile,
    )
    if args.json:
        _emit_json(res)
    elif res["compounds_extracted"]:
        top_s = ", ".join(f"{c['key']}({c['count']})" for c in res["compounds_extracted"][:15])
        print(f"[Sheet] 提取到 {len(res['compounds_extracted'])} 个高频带角标变量: {top_s}")
    return 0


def cmd_sheet_extract(args: argparse.Namespace) -> int:
    res = run_extract_sheets(args.manifest, args.filled_dir, args.dataset_dir, args.profile)
    if args.json:
        _emit_json(res)
    return 0


def cmd_sheet_coverage(args: argparse.Namespace) -> int:
    cov = run_sheet_coverage(args.profile)
    if args.json:
        _emit_json(cov)
        return 0
    print("=== 亲笔汉字库 Unicode IDS 部件与结构覆盖体检 ===")
    print(f"当前亲笔汉字数 : {cov['charset_size']} 字（基准：GB2312 一级 {cov['corpus_size']} 常用字）")
    print(f"12种结构覆盖   : {cov['idc_structures_covered']}/{cov['idc_structures_total']} (缺失: {cov['idc_missing'] or '无'})")
    print(f"加权部件覆盖率 : {cov['weighted_component_coverage']*100:.2f}%")
    print(f"核心部件覆盖   : {cov['core_components_covered']}/{cov['core_components_total']} ({cov['core_component_ratio']*100:.1f}%)")
    top_miss = ", ".join(f"{x['component']}({x['freq_in_3500']})" for x in cov["missing_top_components"][:12])
    print(f"最缺高频偏旁   : {top_miss}")
    if cov["weighted_component_coverage"] < 0.88:
        print("💡 建议运行: `hwlab sheet generate --preset 300-delta` 生成 3 页增量补盲表，免重抄即可跃升至 91%+ 覆盖率！")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    res = run_train(args.steps, args.batch_size, args.eval_every, args.save_all_steps, args.power_mode, args.profile)
    if args.json:
        _emit_json(res)
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    st = run_status(args.profile)
    if args.json:
        _emit_json(st)
        return 0
    if st.get("state") == "running":
        print(
            f"[Status] 运行中 ({st.get('task')}) | 进度 {st.get('done')}/{st.get('total')} ({st.get('pct')}%) | "
            f"设备={st.get('device')} ({st.get('power_mode')}) | 预计剩余 {st.get('eta_seconds', '?')}s"
        )
    else:
        print(f"[Status] {st.get('state', 'idle')} · {st.get('summary', '当前无活跃后台任务')}")
    return 0


def cmd_bootstrap(args: argparse.Namespace) -> int:
    from hwlab.bootstrap import run_bootstrap

    res = run_bootstrap(
        apply_host=args.apply_host,
        skip_models=args.skip_models,
        ckpt_url=args.ckpt_url,
        link_ckpt=args.link_ckpt,
    )
    run_recorded("bootstrap.models", "cli", None, lambda: int(not res["base_models"]["ready"]))
    if args.apply_host:
        for host in ("codex", "deepseek_harness"):
            state = res["agent_hosts"]["hosts"][host]
            if state.get("detected"):
                run_recorded(f"bootstrap.{host}", "cli", None, lambda: int(not state.get("configured")))
    if args.json:
        _emit_json(res)
        return 0
    hw = res["hardware"]
    bm = res["base_models"]
    print(f"=== HandwritingLab 零配置开箱引导完成 ===")
    print(f"项目目录   : {res['project_root']}")
    print(f"硬件档位   : {hw['tier']} ({hw['device_name']}) | 精度={hw['amp_dtype']} | 功耗={hw['power_mode']} | 模式={hw['recommended_hanzi_mode']}")
    print(f"底模状态   : {'[OK] 完整就绪' if bm['ready'] else '[待补齐] 缺失 ' + ','.join(bm['missing_modules'])}")
    detected = [k for k, v in res["agent_hosts"]["hosts"].items() if v.get("detected")]
    configured = [k for k, v in res["agent_hosts"]["hosts"].items() if v.get("configured")]
    print(f"AI 宿主    : 检测到={detected or '无'} | 已接入={configured or '待注册(加 --apply-host 可自动写入)'}")
    print("下一步建议 :")
    for s in res["next_steps"]:
        print(f"  - {s}")
    return 0


def cmd_setup_models(args: argparse.Namespace) -> int:
    from hwlab.bootstrap import setup_base_models

    res = setup_base_models(ckpt_url=args.ckpt_url, link_ckpt=args.link_ckpt, skip_download=args.check_only)
    if args.json:
        _emit_json(res)
        return 0
    if res["ready"]:
        print(f"[SetupModels] ✅ FontDiffuser 源码与底模权重已 100% 就绪: {res['ckpt_dir']}")
    else:
        print(f"[SetupModels] ⚠️ 尚未就绪（缺失: {res['missing_modules']}）")
        if res.get("manual_hint"):
            print(f"  {res['manual_hint']}")
    return 0


def cmd_export_base_ckpt(args: argparse.Namespace) -> int:
    from hwlab.bootstrap import export_compact_base_ckpt

    res = export_compact_base_ckpt(out_zip=args.output)
    if args.json:
        _emit_json(res)
    else:
        print(f"[ExportBase] ✅ 已无损打包紧凑 bf16 底模包: {res['zip_path']} ({res['total_mb']} MB)")
    return 0


def cmd_render(args: argparse.Namespace) -> int:
    with redirect_stdout(sys.stderr if args.json else sys.stdout):
        res = _render_from_args(args)
    if args.json:
        _emit_json(res)
    else:
        qa_info = res.get("qa_info")
        qa_msg = f" | 质检板 {len(qa_info['qa_sheets'])} 张 (初筛 {qa_info['flagged_count']})" if qa_info else ""
        print(
            f"[Render] {res['pdf_path']} 正文 {res['body_pages']} 页，附件 {res['appended_pages']} 页，"
            f"共 {res['total_pages']} 页 ({res['size_mb']} MB)，嵌入图表 {res['images_embedded']} 张{qa_msg} | "
            f"CPU 排版 {res['cpu_layout_seconds']:.2f}s | GPU 补字 {res['gpu_stats']['gpu_seconds']}s | 总耗时 {res['total_seconds']:.2f}s"
        )
        if res.get("compression_warning"):
            print(res["compression_warning"])
    return 0


def _render_from_args(args: argparse.Namespace) -> dict:
    qa_flag: Optional[bool] = True if args.qa else (False if args.no_qa else None)
    return run_render_markdown(
        input_md=args.input,
        output_pdf=args.output,
        profile_path=args.profile,
        paper=args.paper,
        images_dir=args.images_dir,
        no_images=args.no_images,
        keep_draft_notes=args.keep_draft_notes,
        start_page=args.start_page,
        header_overrides=_parse_kv_pairs(args.header),
        stroke_weight=args.stroke_weight,
        hanzi_mode=args.hanzi_mode,
        style_retrieval=args.style_retrieval,
        max_variants=args.max_variants,
        power_mode=args.power_mode,
        em_body=args.em,
        line_step=args.line_step,
        dpi=args.dpi,
        jpeg_quality=args.jpeg_quality,
        max_pdf_mb=args.max_pdf_mb,
        preview_dir=args.preview_dir,
        no_preview=args.no_preview,
        seed=args.seed,
        no_gpu=args.no_gpu,
        qa_enabled=qa_flag,
        qa_dir=args.qa_dir,
        summary_path=args.summary,
        state_path=args.state,
        enforce_validation=True if args.enforce_validation else None,
        append_files=args.append,
        append_material_ids=args.material_id,
        no_attachments=args.no_attachments,
    )


def cmd_qa_sheet(args: argparse.Namespace) -> int:
    info = run_build_qa_sheet(args.from_md, args.chars, args.out_dir, args.threshold, args.profile)
    if args.json:
        _emit_json(info)
    else:
        print(f"[QA] 生成 {len(info['qa_sheets'])} 张质检对照板（{info['total_variants']} 变体，初筛红框 {info['flagged_count']} 个）")
        for sp in info["qa_sheets"]:
            print(f"  -> {sp}")
    return 0


def cmd_qa_repair(args: argparse.Namespace) -> int:
    items = [x.strip() for x in args.items.split(",") if x.strip()]
    res = run_repair_glyphs(items, args.cfg, args.candidates, args.warp, args.compare_out, args.profile)
    if args.json:
        _emit_json(res)
    else:
        print(f"[QA Repair] 已重修 {len(res['repaired'])} 个字形 ({res['gpu_seconds']}s)，对比图: {res['compare_image']}")
        if res["stubborn_chars"]:
            print(f"[提示] 顽固字建议补写采字格: {''.join(res['stubborn_chars'])}")
    return 0


def cmd_workspace_create(args: argparse.Namespace) -> int:
    meta = run_create_workspace(args.name, args.base_dir, args.profile, activate=not args.no_activate)
    if args.json:
        _emit_json(meta)
    else:
        print(f"[Workspace] 已创建并激活工作区 ({meta['workspace_id']}): {meta['workspace_dir']}")
    return 0


def cmd_workspace_open(args: argparse.Namespace) -> int:
    result = run_manage_workspaces("open", directory=args.directory, profile_path=args.profile)
    print(result["active_workspace_id"])
    return 0


def cmd_workspace_list(args: argparse.Namespace) -> int:
    res = run_manage_workspaces(action="list", profile_path=args.profile)
    if args.json:
        _emit_json(res)
    else:
        print(f"[Workspace] 当前活动: {res.get('active_workspace_id')}")
        for w in res["workspaces"]:
            mark = "*" if w["id"] == res.get("active_workspace_id") else " "
            print(f" {mark} {w['id']} | {w.get('name')} -> {w.get('workspace_dir')}")
    return 0


def cmd_workspace_switch(args: argparse.Namespace) -> int:
    res = run_manage_workspaces(action="switch", workspace_id=args.workspace_id, profile_path=args.profile)
    if args.json:
        _emit_json(res)
    else:
        print(f"[Workspace] 已切换至活动工作区: {res.get('active_workspace_id')}")
    return 0


def cmd_ingest(args: argparse.Namespace) -> int:
    res = run_ingest_image(
        src_path=args.src,
        category=args.category,
        workspace_dir=args.workspace_dir,
        sheet_id=args.sheet_id,
        target_name=args.target_name,
        append_to_pdf=args.append_to_pdf,
        move=args.move,
        dry_run=args.dry_run,
        profile_path=args.profile,
    )
    if args.json or res["mode"] == "dry_run_hint":
        _emit_json(res)
    else:
        print(f"[Ingest] [{res['category']}] {res['source']} -> {res['destination']}\n  下一步: {res['next_action']}")
    return 0


def cmd_mcp(args: argparse.Namespace) -> int:
    from hwlab.api.mcp_server import run_stdio_server

    return run_stdio_server()


def cmd_studio(args: argparse.Namespace) -> int:
    from hwlab.api.studio_server import run_studio_server

    return run_studio_server(
        host=args.host,
        port=args.port,
        profile_path=args.profile,
        open_browser=not args.no_open,
        lan=args.lan,
        lan_scope=args.lan_scope,
    )


def cmd_textbook_import(args: argparse.Namespace) -> int:
    res = run_import_textbook(
        pdf_path=args.pdf,
        title=args.title,
        copy_file=not args.no_copy,
        profile_path=args.profile,
    )
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        print(f"已导入实验书《{res['title']}》({res['total_pages']} 页, {res['chapter_count']} 章, ID={res['id']})")
    return 0


def cmd_textbook_search(args: argparse.Namespace) -> int:
    res = run_search_textbook(query=args.query, book_id=args.book, limit=args.limit, profile_path=args.profile)
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        for h in res["hits"]:
            print(f"[{h['start_page']:>3d}-{h['end_page']:<3d}] {h['title']} ({h['book_title']})")
    return 0


def cmd_textbook_extract(args: argparse.Namespace) -> int:
    res = run_extract_textbook_chapter(
        query=args.query,
        book_id=args.book,
        start_page=args.start,
        end_page=args.end,
        out_dir=args.out_dir,
        dpi=args.dpi,
        profile_path=args.profile,
    )
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        print(f"已切出 {res['page_count']} 页 ({res['start_page']}-{res['end_page']}) -> {res['out_dir']} ({res['elapsed_seconds']}s)")
    return 0


def cmd_exp_analyze(args: argparse.Namespace) -> int:
    res = run_analyze_experiment(
        spec_path=args.spec,
        out_json=args.output,
        workspace_dir=args.workspace_dir,
        state_path=args.state,
        profile_path=args.profile,
    )
    if args.json:
        _emit_json(res)
    else:
        print(f"[Experiment] 分析完成 ({res['status']}): {res['title']} -> {res.get('summary_path')}")
        if res.get("missing_items"):
            print(f"  ⚠️ 缺测项: {res['missing_items']}")
        if res.get("concise_issues"):
            print(res["concise_issues"])
    return 0


def cmd_exp_plot(args: argparse.Namespace) -> int:
    res = run_plot_experiment(
        summary_path=args.summary, out_dir=args.out_dir, profile_path=args.profile,
        workspace_dir=args.workspace_dir, state_path=args.state,
    )
    if args.json:
        _emit_json(res)
    else:
        print(f"[Experiment] 已生成 {res['count']} 张 300 DPI 中文图表 -> {res['out_dir']}")
    return 0


def cmd_exp_draft(args: argparse.Namespace) -> int:
    res = run_generate_report_draft(
        summary_path=args.summary,
        out_md=args.output,
        figures_dir=args.figures_dir,
        include_sections_1_to_3=not args.only_4_to_7,
        profile_path=args.profile,
        workspace_dir=args.workspace_dir,
        state_path=args.state,
    )
    if args.json:
        _emit_json(res)
    else:
        print(f"[Experiment] 已生成实验报告草稿: {res['md_path']} (status={res['summary_status']})")
    return 0


def cmd_exp_validate(args: argparse.Namespace) -> int:
    res = run_validate_report(
        md_path=args.report,
        summary_path=args.summary,
        images_dir=args.images_dir,
        state_path=args.state,
        profile_path=args.profile,
    )
    if args.json:
        _emit_json(res)
    else:
        print(f"[Validate] {'PASS ✅' if res['passed'] else 'FAIL ❌'} · errors={len(res['errors'])}, warnings={len(res['warnings'])}")
        for e in res["errors"]:
            print(f"  [ERR] {e}")
        for w in res["warnings"]:
            print(f"  [WARN] {w}")
    return 0 if res["passed"] else 1


def cmd_exp_status(args: argparse.Namespace) -> int:
    res = run_exp_status(state_path=args.state, workspace_dir=args.workspace_dir, profile_path=args.profile)
    if args.json:
        _emit_json(res)
    else:
        print(f"[Workflow] 状态={res['state']} | 可渲染={'是' if res['can_render'] else '否'} | 问题={res['issue_counts']}")
        print(res["concise_issues"])
    return 0


def cmd_exp_resolve(args: argparse.Namespace) -> int:
    res = run_exp_resolve_issue(
        issue_id=args.issue_id,
        decision=args.decision,
        rationale=args.rationale,
        operation_source="cli",
        decision_basis="direct_user_cli",
        auto_reanalyze=not args.no_reanalyze,
        state_path=args.state,
        workspace_dir=args.workspace_dir,
        profile_path=args.profile,
    )
    if args.json:
        _emit_json(res)
    else:
        wf = res["workflow"]
        print(f"[Resolve] 已处理 {args.issue_id} -> {args.decision} | 当前状态={wf['state']} | 重算={res['reanalyzed']}")
    return 0


def cmd_exp_update(args: argparse.Namespace) -> int:
    from pathlib import Path

    raw = args.patch
    p = Path(raw)
    patch = json.loads(p.read_text(encoding="utf-8-sig")) if p.exists() and p.is_file() else json.loads(raw)
    res = run_exp_update_data(
        patch=patch,
        auto_reanalyze=not args.no_reanalyze,
        operation_source="cli",
        decision_basis="direct_user_cli",
        state_path=args.state,
        workspace_dir=args.workspace_dir,
        profile_path=args.profile,
    )
    if args.json:
        _emit_json(res)
    else:
        wf = res["workflow"]
        print(f"[Update] 规格已更新={res['updated']} | 已失效重算={res['reanalyzed']} | 当前状态={wf['state']}")
    return 0


def cmd_exp_revert(args: argparse.Namespace) -> int:
    res = run_exp_revert_modification(
        mod_id=args.mod_id,
        auto_reanalyze=not args.no_reanalyze,
        operation_source="cli",
        decision_basis="direct_user_cli",
        state_path=args.state,
        workspace_dir=args.workspace_dir,
        profile_path=args.profile,
    )
    if args.json:
        _emit_json(res)
    else:
        wf = res["workflow"]
        print(f"[Revert] 已撤回 {args.mod_id} | 当前状态={wf['state']} | 重算={res['reanalyzed']}")
    return 0


def cmd_exp_approve(args: argparse.Namespace) -> int:
    res = run_exp_approve_report(
        append_files=args.append,
        append_material_ids=args.material_id,
        operation_source="cli",
        decision_basis="direct_user_cli",
        md_path=args.report,
        images_dir=args.images_dir,
        paper=args.paper,
        header=_parse_kv_pairs(args.header) if args.header else None,
        state_path=args.state,
        workspace_dir=args.workspace_dir,
        profile_path=args.profile,
    )
    if args.json:
        _emit_json(res)
    else:
        app_h = (res.get("approval") or {}).get("approval_hash", "")[:12]
        print(f"[Approve] 最终报告已正式审核批准 (hash={app_h}, state={res['state']})")
    return 0


def _attachment_options(parser, *, allow_omit=True):
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--append", action="append", help="按给定顺序追加附件路径，可重复")
    options.add_argument("--material-id", action="append", help="按给定顺序追加已勾选材料，可重复")
    if allow_omit:
        options.add_argument("--no-attachments", action="store_true", help="仅输出正文")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hwlab", description="HandwritingLab 个人手写笔迹数字化与科学排版工具")
    parser.add_argument("-V", "--version", action="version", version=f"hwlab {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    diagnostics = sub.add_parser("diagnostics", help="导出本地脱敏诊断日志")
    diagnostics.add_argument("--profile", default=None)
    diagnostics.add_argument("-o", "--output", default=None, help="JSON 输出路径；省略时打印至终端")
    diagnostics.set_defaults(func=cmd_diagnostics)

    export = sub.add_parser("export", help="导出已渲染的 PDF 或逐页 PNG")
    export.add_argument("--pdf", help="正文 PDF；省略则使用该工作区或会话最后渲染的 PDF")
    export.add_argument("--preview-dir")
    export.add_argument("--format", choices=("pdf", "png_dir"), default="pdf")
    export.add_argument("--target-dir")
    export.add_argument("--filename")
    export.add_argument("--workspace-id")
    export.add_argument("--profile")
    export.add_argument("--max-pdf-mb", type=float)
    _attachment_options(export)
    export.add_argument("--json", action="store_true")
    export.set_defaults(func=cmd_export)

    p_doc = sub.add_parser("doctor", help="体检全硬件(CUDA/XPU/MPS/CPU)、底模、个人权重、字库与字体环境")
    p_doc.add_argument("--profile", type=str, default=None)
    p_doc.add_argument("--json", action="store_true")
    p_doc.set_defaults(func=cmd_doctor)

    p_bs = sub.add_parser("bootstrap", help="一键零配置开箱引导（初始化 + 底模补齐 + 自动接入本机 AI 宿主）")
    p_bs.add_argument("--apply-host", action="store_true", help="自动安全写入本机已安装的 Codex/Claude/Cursor/DSH 配置")
    p_bs.add_argument("--skip-models", action="store_true", help="跳过自动联网下载底模")
    p_bs.add_argument("--ckpt-url", type=str, default=None, help="自定义底模压缩包或目录下载地址")
    p_bs.add_argument("--link-ckpt", type=str, default=None, help="从本机已有底模目录导入权重")
    p_bs.add_argument("--json", action="store_true")
    p_bs.set_defaults(func=cmd_bootstrap)

    p_sm = sub.add_parser("setup-models", help="检测、拉取或导入 FontDiffuser 源码与基础底模权重")
    p_sm.add_argument("--ckpt-url", type=str, default=None)
    p_sm.add_argument("--link-ckpt", type=str, default=None)
    p_sm.add_argument("--check-only", action="store_true")
    p_sm.add_argument("--json", action="store_true")
    p_sm.set_defaults(func=cmd_setup_models)

    p_eb = sub.add_parser("export-base-ckpt", help="将本地 384MB .pth 底模压缩打包为 ~192MB bf16 safetensors zip（便于发 Release）")
    p_eb.add_argument("-o", "--output", type=str, default=None)
    p_eb.add_argument("--json", action="store_true")
    p_eb.set_defaults(func=cmd_export_base_ckpt)

    p_st_now = sub.add_parser("status", help="实时查看后台渲染或微调的进度、速度与预计剩余时间")
    p_st_now.add_argument("--profile", type=str, default=None)
    p_st_now.add_argument("--json", action="store_true")
    p_st_now.set_defaults(func=cmd_status)

    archive = sub.add_parser("glyph-export", help="按标签无损导出个人字库")
    archive.add_argument("target")
    archive.add_argument("labels", nargs="+")
    archive.add_argument("--profile")
    archive.add_argument("--include-ai", action="store_true")
    archive.add_argument("--include-unknown", action="store_true")
    archive.set_defaults(func=cmd_glyph_export)
    migrate = sub.add_parser("migrate-home", help="复制并校验个人资产，保留旧目录")
    migrate.add_argument("destination")
    migrate.add_argument("--source")
    migrate.set_defaults(func=cmd_migrate_home)
    results = sub.add_parser("import-results", help="导入项目内的 Python 结果包，不执行脚本")
    results.add_argument("workspace")
    results.add_argument("package")
    results.set_defaults(func=cmd_import_results)
    p_init = sub.add_parser("init", help="初始化本地 local/ 目录与个人配置模板")
    p_init.add_argument("--force", action="store_true")
    p_init.set_defaults(func=cmd_init)

    p_sheet = sub.add_parser("sheet", help="采字模板生成、切片与 IDS 覆盖体检")
    sheet_sub = p_sheet.add_subparsers(dest="sheet_cmd", required=True)

    p_sg = sheet_sub.add_parser("generate", help="生成采字表（150 / 300 / 300-delta / --from-md / --chars）")
    p_sg.add_argument("--profile", type=str, default=None)
    p_sg.add_argument("--preset", choices=["150", "300", "300-delta"], default="150")
    p_sg.add_argument("--from-md", type=str, default=None)
    p_sg.add_argument("--chars", type=str, default=None)
    p_sg.add_argument("--compound-only", action="store_true")
    p_sg.add_argument("--top-k", type=int, default=25)
    p_sg.add_argument("--variants", type=int, default=2)
    p_sg.add_argument("--out-dir", type=str, default=None)
    p_sg.add_argument("--json", action="store_true")
    p_sg.set_defaults(func=cmd_sheet_generate)

    p_se = sheet_sub.add_parser("extract", help="从已写采集表自动透视纠偏并切片导出全套字库")
    p_se.add_argument("--profile", type=str, default=None)
    p_se.add_argument("--manifest", type=str, default=None)
    p_se.add_argument("--filled-dir", type=str, default=None)
    p_se.add_argument("--dataset-dir", type=str, default=None)
    p_se.add_argument("--json", action="store_true")
    p_se.set_defaults(func=cmd_sheet_extract)

    p_sc = sheet_sub.add_parser("coverage", help="基于 Unicode IDS 量化评估亲笔字库部件与结构覆盖率")
    p_sc.add_argument("--profile", type=str, default=None)
    p_sc.add_argument("--json", action="store_true")
    p_sc.set_defaults(func=cmd_sheet_coverage)

    p_tr = sub.add_parser("train", help="使用个人手写样本微调 FontDiffuser（全硬件自适配 + 后台防卡顿）")
    p_tr.add_argument("--profile", type=str, default=None)
    p_tr.add_argument("--steps", type=int, default=600)
    p_tr.add_argument("--batch-size", type=int, default=8)
    p_tr.add_argument("--eval-every", type=int, default=150)
    p_tr.add_argument("--power-mode", choices=["eco", "balanced", "turbo"], default=None)
    p_tr.add_argument("--save-all-steps", action="store_true")
    p_tr.add_argument("--json", action="store_true")
    p_tr.set_defaults(func=cmd_train)

    p_rd = sub.add_parser("render", help="将 Markdown 报告与高清图表一键排版为个人手写多页 PDF")
    p_rd.add_argument("input", type=str)
    p_rd.add_argument("-o", "--output", type=str, default=None)
    p_rd.add_argument("--profile", type=str, default=None)
    p_rd.add_argument("--paper", type=str, default=None)
    p_rd.add_argument("--images-dir", type=str, default=None)
    p_rd.add_argument("--no-images", action="store_true")
    p_rd.add_argument("--keep-draft-notes", action="store_true")
    p_rd.add_argument("--start-page", type=int, default=1)
    p_rd.add_argument("--header", action="append", default=None)
    p_rd.add_argument("--stroke-weight", type=float, default=None)
    p_rd.add_argument("--hanzi-mode", choices=["auto", "ai_only", "hybrid"], default=None)
    p_rd.add_argument("--style-retrieval", choices=["ids", "aspect"], default=None)
    p_rd.add_argument("--max-variants", type=int, default=None)
    p_rd.add_argument("--power-mode", choices=["eco", "balanced", "turbo"], default=None)
    p_rd.add_argument("--em", type=float, default=None)
    p_rd.add_argument("--line-step", type=float, default=None)
    p_rd.add_argument("--dpi", type=float, default=None)
    p_rd.add_argument("--jpeg-quality", type=int, default=None)
    p_rd.add_argument("--max-pdf-mb", type=float, default=None, help="PDF 大小上限（十进制 MB），小于等于 0 时不限制")
    p_rd.add_argument("--preview-dir", type=str, default=None)
    p_rd.add_argument("--no-preview", action="store_true")
    _attachment_options(p_rd)
    p_rd.add_argument("--seed", type=int, default=None)
    p_rd.add_argument("--no-gpu", action="store_true")
    p_rd.add_argument("--qa", action="store_true")
    p_rd.add_argument("--no-qa", action="store_true")
    p_rd.add_argument("--qa-dir", type=str, default=None)
    p_rd.add_argument("--summary", type=str, default=None)
    p_rd.add_argument("--state", type=str, default=None)
    p_rd.add_argument("--enforce-validation", action="store_true")
    p_rd.add_argument("--json", action="store_true")
    p_rd.set_defaults(func=cmd_render)

    p_qa = sub.add_parser("qa", help="AI 视觉审字质检板与高 CFG 外科手术定向纠错")
    qa_sub = p_qa.add_subparsers(dest="qa_cmd", required=True)

    p_qs = qa_sub.add_parser("sheet", help="生成「标准宋体 vs AI手写」质检对照板 PNG")
    p_qs.add_argument("--profile", type=str, default=None)
    p_qs.add_argument("--from-md", type=str, default=None)
    p_qs.add_argument("--chars", type=str, default=None)
    p_qs.add_argument("--out-dir", type=str, default=None)
    p_qs.add_argument("--threshold", type=float, default=0.42)
    p_qs.add_argument("--json", action="store_true")
    p_qs.set_defaults(func=cmd_qa_sheet)

    p_qr = qa_sub.add_parser("repair", help="对质检挑出的坏字执行高 CFG 定向纠错重生成")
    p_qr.add_argument("--profile", type=str, default=None)
    p_qr.add_argument("--items", type=str, required=True)
    p_qr.add_argument("--cfg", type=float, default=8.0)
    p_qr.add_argument("--candidates", type=int, default=4)
    p_qr.add_argument("--warp", type=float, default=0.20)
    p_qr.add_argument("--compare-out", type=str, default=None)
    p_qr.add_argument("--json", action="store_true")
    p_qr.set_defaults(func=cmd_qa_repair)

    p_ws = sub.add_parser("workspace", help="管理严格隔离的实验工作区目录（create / list / switch）")
    ws_sub = p_ws.add_subparsers(dest="ws_cmd", required=True)
    p_wsc = ws_sub.add_parser("create", help="创建标准工作区（raw_photos / figures / reports / output）")
    p_wsc.add_argument("name", type=str)
    p_wsc.add_argument("--base-dir", type=str, default=None)
    p_wsc.add_argument("--no-activate", action="store_true")
    p_wsc.add_argument("--profile", type=str, default=None)
    p_wsc.add_argument("--json", action="store_true")
    p_wsc.set_defaults(func=cmd_workspace_create)

    opener = ws_sub.add_parser("open", help="直接打开已有实验目录")
    opener.add_argument("directory")
    opener.add_argument("--profile")
    opener.set_defaults(func=cmd_workspace_open)
    p_wsl = ws_sub.add_parser("list", help="列举已注册实验工作区")
    p_wsl.add_argument("--profile", type=str, default=None)
    p_wsl.add_argument("--json", action="store_true")
    p_wsl.set_defaults(func=cmd_workspace_list)

    p_wss = ws_sub.add_parser("switch", help="切换当前活动实验工作区")
    p_wss.add_argument("workspace_id", type=str)
    p_wss.add_argument("--profile", type=str, default=None)
    p_wss.add_argument("--json", action="store_true")
    p_wss.set_defaults(func=cmd_workspace_switch)

    p_ing = sub.add_parser("ingest", help="图片特征预判与按类别自动规范命名归档")
    p_ing.add_argument("src", type=str)
    p_ing.add_argument("--category", choices=list(VALID_CATEGORIES), default=None)
    p_ing.add_argument("--workspace-dir", type=str, default=None)
    p_ing.add_argument("--sheet-id", type=str, default=None)
    p_ing.add_argument("--target-name", type=str, default=None)
    p_ing.add_argument("--move", action="store_true")
    p_ing.add_argument("--append-to-pdf", action=argparse.BooleanOptionalAction, default=None)
    p_ing.add_argument("--dry-run", action="store_true")
    p_ing.add_argument("--profile", type=str, default=None)
    p_ing.add_argument("--json", action="store_true")
    p_ing.set_defaults(func=cmd_ingest)

    p_mcp = sub.add_parser("mcp", help="启动标准 JSON-RPC 2.0 over stdio MCP Server（含 SEP-1865 MCP App）")
    p_mcp.set_defaults(func=cmd_mcp)

    p_st = sub.add_parser("studio", help="启动跨平台浏览器手写画布（默认仅限本机 127.0.0.1；局域网平板采字加 --lan）")
    p_st.add_argument("--host", type=str, default="127.0.0.1")
    p_st.add_argument("--port", type=int, default=8765)
    p_st.add_argument("--lan", action="store_true", help="显式开启局域网模式（自动生成一次性会话 Token）")
    p_st.add_argument("--lan-scope", choices=["capture", "full"], default="capture", help="局域网权限：capture(默认仅采字+只读) | full(完整读写)")
    p_st.add_argument("--profile", type=str, default=None)
    p_st.add_argument("--no-open", action="store_true")
    p_st.set_defaults(func=cmd_studio)

    p_tb = sub.add_parser("textbook", help="图片版物理实验书导入、章节检索与按章极速切图")
    tb_sub = p_tb.add_subparsers(dest="tb_cmd", required=True)

    p_tbi = tb_sub.add_parser("import", help="导入 PDF 实验书并自动解析书签目录")
    p_tbi.add_argument("pdf", type=str)
    p_tbi.add_argument("--title", type=str, default=None)
    p_tbi.add_argument("--no-copy", action="store_true")
    p_tbi.add_argument("--profile", type=str, default=None)
    p_tbi.add_argument("--json", action="store_true")
    p_tbi.set_defaults(func=cmd_textbook_import)

    p_tbs = tb_sub.add_parser("search", help="按关键词检索实验书章节")
    p_tbs.add_argument("query", type=str, nargs="?", default="")
    p_tbs.add_argument("--book", type=str, default=None)
    p_tbs.add_argument("--limit", type=int, default=20)
    p_tbs.add_argument("--profile", type=str, default=None)
    p_tbs.add_argument("--json", action="store_true")
    p_tbs.set_defaults(func=cmd_textbook_search)

    p_tbe = tb_sub.add_parser("extract", help="按章节名或页码范围将扫描实验书切为高清 PNG")
    p_tbe.add_argument("query", type=str, nargs="?", default=None)
    p_tbe.add_argument("--book", type=str, default=None)
    p_tbe.add_argument("--start", type=int, default=None)
    p_tbe.add_argument("--end", type=int, default=None)
    p_tbe.add_argument("--out-dir", type=str, default=None)
    p_tbe.add_argument("--dpi", type=int, default=160)
    p_tbe.add_argument("--profile", type=str, default=None)
    p_tbe.add_argument("--json", action="store_true")
    p_tbe.set_defaults(func=cmd_textbook_extract)

    p_exp = sub.add_parser("exp", help="确定性物理实验引擎：数据分析、300 DPI 作图、报告草稿与一致性审计")
    exp_sub = p_exp.add_subparsers(dest="exp_cmd", required=True)

    p_ea = exp_sub.add_parser("analyze", help="解析结构化原始数据 JSON 并执行不确定度/拟合/误差传递")
    p_ea.add_argument("spec", type=str)
    p_ea.add_argument("-o", "--output", type=str, default=None)
    p_ea.add_argument("--workspace-dir", type=str, default=None)
    p_ea.add_argument("--state", type=str, default=None)
    p_ea.add_argument("--profile", type=str, default=None)
    p_ea.add_argument("--json", action="store_true")
    p_ea.set_defaults(func=cmd_exp_analyze)

    p_ep = exp_sub.add_parser("plot", help="根据 analysis_summary.json 绘制 300 DPI 中文曲线图与三线表 PNG")
    p_ep.add_argument("summary", type=str)
    p_ep.add_argument("--out-dir", type=str, default=None)
    p_ep.add_argument("--workspace-dir")
    p_ep.add_argument("--state")
    p_ep.add_argument("--profile", type=str, default=None)
    p_ep.add_argument("--json", action="store_true")
    p_ep.set_defaults(func=cmd_exp_plot)

    p_ed = exp_sub.add_parser("draft", help="基于 analysis_summary.json 生成可编辑 Markdown 报告草稿")
    p_ed.add_argument("summary", type=str)
    p_ed.add_argument("-o", "--output", type=str, default=None)
    p_ed.add_argument("--figures-dir", type=str, default=None)
    p_ed.add_argument("--workspace-dir")
    p_ed.add_argument("--state")
    p_ed.add_argument("--only-4-to-7", action="store_true")
    p_ed.add_argument("--profile", type=str, default=None)
    p_ed.add_argument("--json", action="store_true")
    p_ed.set_defaults(func=cmd_exp_draft)

    p_ev = exp_sub.add_parser("validate", help="手写渲染前一致性与缺失字形审计闸门")
    p_ev.add_argument("report", type=str)
    p_ev.add_argument("--summary", type=str, default=None)
    p_ev.add_argument("--images-dir", type=str, default=None)
    p_ev.add_argument("--state", type=str, default=None)
    p_ev.add_argument("--profile", type=str, default=None)
    p_ev.add_argument("--json", action="store_true")
    p_ev.set_defaults(func=cmd_exp_validate)

    p_es = exp_sub.add_parser("status", help="查看当前实验工作流状态、过期标记与问题汇总")
    p_es.add_argument("--state", type=str, default=None)
    p_es.add_argument("--workspace-dir", type=str, default=None)
    p_es.add_argument("--profile", type=str, default=None)
    p_es.add_argument("--json", action="store_true")
    p_es.set_defaults(func=cmd_exp_status)

    p_er = exp_sub.add_parser("resolve", help="记录学生对异常点/OCR 问题的处理决策并按需重算")
    p_er.add_argument("issue_id", type=str)
    p_er.add_argument("--decision", type=str, required=True)
    p_er.add_argument("--rationale", type=str, default="")
    p_er.add_argument("--no-reanalyze", action="store_true")
    p_er.add_argument("--state", type=str, default=None)
    p_er.add_argument("--workspace-dir", type=str, default=None)
    p_er.add_argument("--profile", type=str, default=None)
    p_er.add_argument("--json", action="store_true")
    p_er.set_defaults(func=cmd_exp_resolve)

    p_eu = exp_sub.add_parser("update", help="修改实验原始数据（JSON 字符串或补丁文件）并自动失效重算")
    p_eu.add_argument("patch", type=str)
    p_eu.add_argument("--no-reanalyze", action="store_true")
    p_eu.add_argument("--state", type=str, default=None)
    p_eu.add_argument("--workspace-dir", type=str, default=None)
    p_eu.add_argument("--profile", type=str, default=None)
    p_eu.add_argument("--json", action="store_true")
    p_eu.set_defaults(func=cmd_exp_update)

    p_erv = exp_sub.add_parser("revert", help="撤回历史上的单次可逆修改并自动重算")
    p_erv.add_argument("mod_id", type=str)
    p_erv.add_argument("--no-reanalyze", action="store_true")
    p_erv.add_argument("--state", type=str, default=None)
    p_erv.add_argument("--workspace-dir", type=str, default=None)
    p_erv.add_argument("--profile", type=str, default=None)
    p_erv.add_argument("--json", action="store_true")
    p_erv.set_defaults(func=cmd_exp_revert)

    p_eap = exp_sub.add_parser("approve", help="正式审核批准当前报告并生成不可变渲染快照")
    p_eap.add_argument("--report", type=str, default=None)
    _attachment_options(p_eap, allow_omit=False)
    p_eap.add_argument("--images-dir", type=str, default=None)
    p_eap.add_argument("--paper", type=str, default=None)
    p_eap.add_argument("--header", action="append", default=None, help="页眉键值如 title=单摆实验")
    p_eap.add_argument("--state", type=str, default=None)
    p_eap.add_argument("--workspace-dir", type=str, default=None)
    p_eap.add_argument("--profile", type=str, default=None)
    p_eap.add_argument("--json", action="store_true")
    p_eap.set_defaults(func=cmd_exp_approve)

    return parser


def cmd_export(args: argparse.Namespace) -> int:
    try:
        result = run_export_output(
            src_pdf=args.pdf, preview_dir=args.preview_dir, export_format=args.format,
            target_dir=args.target_dir, filename=args.filename, workspace_id=args.workspace_id,
            profile_path=args.profile, max_pdf_mb=args.max_pdf_mb,
            append_files=args.append, append_material_ids=[] if args.no_attachments else args.material_id,
        )
    except (OSError, ValueError) as exc:
        print(f"导出失败：{exc}", file=sys.stderr)
        return 1
    if args.json:
        _emit_json(result)
    else:
        print(f"已导出：{result['exported_path']}")
        if args.format == "pdf":
            print(f"正文 {result['body_pages']} 页，附件 {result['appended_pages']} 页，共 {result['total_pages']} 页。")
            if result.get("compression_warning"):
                print(result["compression_warning"])
        else:
            print(f"共 {result['pages']} 页。")
    return 0


def cmd_diagnostics(args: argparse.Namespace) -> int:
    report = diagnostics_report(args.profile)
    if args.output:
        atomic_write_json(args.output, report)
        print(args.output)
    else:
        _emit_json(report)
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command in {"bootstrap", "setup-models", "doctor", "sheet", "train", "render", "export", "ingest", "exp"}:
        return run_recorded(
            args.func.__name__.removeprefix("cmd_"), "cli", getattr(args, "profile", None),
            lambda: int(args.func(args)),
        )
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
