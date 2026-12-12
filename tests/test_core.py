"""HandwritingLab 核心模块自动化单元测试。"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from hwlab.config import PaperConfig, find_project_root
from hwlab.data.charsets import extract_frequent_compounds_from_md
from hwlab.glyph.normalizer import classify_char, enhance_ink, normalize_glyph_metrics
from hwlab.render.markdown_parser import parse_markdown
from hwlab.render.math_ast import (
    collect_chars_from_ast,
    extract_script_compound_key,
    parse_math_ast,
    split_display_math,
)
from hwlab.render.paper import PaperCanvas


def test_math_ast_degree_and_macros():
    ast = parse_math_ast(r"\varphi = -45^\circ \in (-90^{\circ}, 0^\circ), \; r_L \approx 61\sim 66\,\Omega")
    chars = "".join(collect_chars_from_ast(ast))
    assert "°" in chars
    assert "∈" in chars
    assert "~" in chars
    assert "Ω" in chars
    # ^\circ 不应被包装成 script 节点导致双重缩小
    for nd in ast:
        if nd["type"] == "script" and nd.get("sup"):
            assert "".join(collect_chars_from_ast(nd["sup"])) != "°"


def test_math_ast_left_right_delim_with_sup():
    ast = parse_math_ast(r"\left(\frac{u(f_0)}{f_0}\right)^2")
    assert len(ast) == 1
    assert ast[0]["type"] == "script"
    assert ast[0]["base"]["type"] == "delim"
    assert ast[0]["base"]["left"] == "("
    assert ast[0]["base"]["right"] == ")"
    assert ast[0]["base"]["body"][0]["type"] == "frac"
    assert "".join(collect_chars_from_ast(ast[0]["sup"])) == "2"


def test_math_ast_compound_key_and_quad_split():
    ast = parse_math_ast(r"f_{c0} + U_{\max} + R^2")
    keys = [extract_script_compound_key(nd) for nd in ast if nd["type"] == "script"]
    assert keys == ["f_{c0}", "U_{max}", "R^{2}"]

    parts = split_display_math(r"f_1 = 13.62\text{ kHz}, \quad f_2 = 18.57\text{ kHz}")
    assert len(parts) == 2
    assert "f_1" in parts[0] and "f_2" in parts[1]


def test_extract_frequent_compounds_from_md():
    sample = r"""
    截止频率 $f_{c0} = 1592\text{ Hz}$，$U_R$ 与 $U_{\max}$、$R^2=0.9998$、$\tau_{\text{RC}}$。
    再次出现 $f_{c0}$ 与 $U_R$；但 $45^\circ$ 与 $10^{-2}$ 不应入选。
    """
    comps = extract_frequent_compounds_from_md(sample, top_k=10)
    keys = [c.key for c in comps]
    assert "f_{c0}" in keys
    assert "U_{R}" in keys
    assert "U_{max}" in keys
    assert "R^{2}" in keys
    assert "τ_{RC}" in keys
    assert all("°" not in k and "-2" not in k for k in keys)


def test_normalizer_middledot_and_narrow_digit():
    assert classify_char("·") == "punct_mid"
    assert classify_char("~") == "math_op"
    assert classify_char("∈") == "math_op"

    # 模拟一个黑色圆点图，验证 `·` 垂直居中在 -0.42 * em 附近而不是落底
    dot = np.full((24, 24), 255, dtype=np.uint8)
    dot[8:16, 8:16] = 20
    em = 70.0
    g, y_top, adv = normalize_glyph_metrics(dot, "·", em, 110.0, stroke_weight=1.0, is_cjk_punct=True)
    center_y = y_top + g.shape[0] / 2.0
    assert -em * 0.55 < center_y < -em * 0.30
    assert adv >= int(em * 0.40)

    # 模拟极细竖线「1」，验证 SWN 加粗生效且不会崩溃
    thin_one = np.full((80, 12), 255, dtype=np.uint8)
    thin_one[4:76, 5:7] = 30
    enh = enhance_ink(thin_one, stroke_weight=1.0, em_px=68.0, ch="1")
    assert (enh < 180).sum() > (thin_one < 180).sum()


def test_markdown_parser_filters_and_matches():
    md = "\ufeff" + """# 实验七《RLC》手抄补写稿

> **衔接与贴图指引（无需抄写）**
> - 这里是草稿提示

---

## 六、结果分析

> 【贴图位置】`表1_测试.png`、`图13`～`图14`。

### 1. 小节标题

- **品质因数 $Q$ 与不确定度**：相对偏差仅 **$1.6\\%$**，公式 $f_{c0} = 1592\\text{ Hz}$。
  $$\\tau_A = \\frac{1}{2\\pi f_{c,A}}$$
"""
    blocks = parse_markdown(md, embed_images=False)
    kinds = [b.kind for b in blocks]
    assert "heading" in kinds and "paragraph" in kinds and "math" in kinds
    all_txt = " ".join(b.text for b in blocks)
    assert "\ufeff" not in all_txt
    assert "无需抄写" not in all_txt
    assert "手抄补写稿" not in all_txt
    assert "**" not in all_txt
    assert "六、结果分析" in all_txt
    assert "$Q$" in all_txt and "$1.6\\%$" in all_txt

    # 确认带 BOM 的普通一级标题能正常解析为 heading
    bom_blocks = parse_markdown("\ufeff# 沁园春·雪\n\n北国风光。", embed_images=False)
    assert bom_blocks[0].kind == "heading" and bom_blocks[0].text == "沁园春·雪"


def test_paper_blank_a4_dynamic():
    root = find_project_root()
    cfg = PaperConfig.load("blank_a4", root)
    canvas = PaperCanvas(cfg)
    page = canvas.new_page_rgb()
    assert page.shape == (cfg.page_size[1], cfg.page_size[0], 3)


def test_ai_only_variant_budget_and_deck_shuffle(synthetic_glyph_profile):
    from hwlab.config import ProfileConfig
    from hwlab.glyph.pool import GlyphPool

    profile = ProfileConfig.load(synthetic_glyph_profile)
    profile.model.hanzi_mode = "ai_only"
    profile.model.min_variants = 1
    profile.model.max_variants = 5
    pool = GlyphPool(profile.paths, profile.model)
    # 模拟空缓存下：独现字1张、3次「雪」3张、8次「电」封顶5张
    pool.ai_cache = {"雪": [{"file": "AI_U96EA_v1.png"}, {"file": "AI_U96EA_v2.png"}]}
    _, tasks = pool.compute_variant_tasks(list("孤雪雪雪电电电电电电电电"))
    task_map = {}
    for ch, v in tasks:
        task_map.setdefault(ch, []).append(v)
    assert task_map["孤"] == [1]
    assert task_map["雪"] == [3]  # 增量只补第 3 张！
    assert task_map["电"] == [1, 2, 3, 4, 5]

    # 验证无放回洗牌发牌机：前 5 次 100% 抽遍 0..4 无任何重复，且跨轮边界不连续撞车
    first_round = [pool._draw_variant_index("test_ch", 5) for _ in range(5)]
    assert sorted(first_round) == [0, 1, 2, 3, 4]
    next_draw = pool._draw_variant_index("test_ch", 5)
    assert next_draw != first_round[-1]


def test_physiological_content_warp_produces_distinct_variants():
    from hwlab.model.fontdiffuser_backend import render_content_char

    im0 = np.array(render_content_char("雪", 96, variant_seed=None).convert("L"), dtype=np.float32)
    im1 = np.array(render_content_char("雪", 96, variant_seed=101).convert("L"), dtype=np.float32)
    im2 = np.array(render_content_char("雪", 96, variant_seed=202).convert("L"), dtype=np.float32)
    assert im1.shape == (96, 96) and im2.shape == (96, 96)
    # 确保不同种子产生了真实非零的骨架比例差异，同时保留有效黑墨（未裁飞）
    assert np.abs(im1 - im2).mean() > 2.0
    assert (im1 < 180).sum() > 200 and (im2 < 180).sum() > 200
    assert np.abs(im0 - im1).mean() > 2.0


def test_mcp_jsonrpc_handshake_tools_and_prompts():
    from hwlab.api.mcp_server import handle_jsonrpc_message

    r_init = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert r_init["result"]["serverInfo"]["name"] == "handwriting-lab"

    r_tools = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    tool_names = {t["name"] for t in r_tools["result"]["tools"]}
    assert {"hwlab_doctor", "hwlab_create_workspace", "hwlab_ingest_image", "hwlab_render_markdown", "hwlab_build_qa_sheet", "hwlab_repair_glyphs"}.issubset(tool_names)

    r_prompts = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 3, "method": "prompts/list"})
    prompt_names = {p["name"] for p in r_prompts["result"]["prompts"]}
    assert {"experiment_report_workflow", "glyph_visual_qa_prompt", "auto_ingest_images_prompt"}.issubset(prompt_names)

    r_pget = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 4, "method": "prompts/get", "params": {"name": "glyph_visual_qa_prompt"}})
    assert "手写字形视觉质检官" in r_pget["result"]["messages"][0]["content"]["text"]


def test_image_hint_detection_and_skeleton_fidelity():
    from hwlab.data.ingest import inspect_image_hint
    from hwlab.glyph.qa import compute_skeleton_fidelity
    from hwlab.model.fontdiffuser_backend import render_content_char

    root = find_project_root()
    sheet1 = root / "local" / "filled_sheets" / "sheet_01.jpg"
    if sheet1.exists():
        h = inspect_image_hint(sheet1)
        assert h["hint_category"] == "filled_sheet" and h["has_magenta_markers"] is True
        assert h["sheet_id_guess"] == "sheet_01"

    paper_img = root / "local" / "papers" / "nju_report_paper.jpg"
    if paper_img.exists():
        h2 = inspect_image_hint(paper_img)
        assert h2["hint_category"] == "paper_template"

    # 骨架保真度对标准字自身应接近 1.0，对全白图应为 0.0
    ref = np.array(render_content_char("风", 96).convert("L"), dtype=np.uint8)
    assert compute_skeleton_fidelity(ref, "风")["score"] > 0.95
    assert compute_skeleton_fidelity(np.full((96, 96), 255, dtype=np.uint8), "风")["score"] == 0.0


def test_ids_set_cover_and_style_retrieval():
    from hwlab.data.charsets import PRESET_150_SHEETS
    from hwlab.data.ids_engine import StructureAwareStyleSelector, get_default_ids_engine

    eng = get_default_ids_engine()
    assert eng.decompose("飘").structure == "LR"
    assert "风" in eng.decompose("飘").direct_components
    assert "辶" in eng.decompose("逊").direct_components

    opt300 = eng.select_optimal_charset(target_size=300)
    assert len(opt300) == 300
    cov300 = eng.evaluate_coverage(opt300)
    assert cov300["idc_structures_covered"] == 12
    assert cov300["weighted_component_coverage"] >= 0.90

    hanzi_150 = [c for s in PRESET_150_SHEETS[:3] for c in s["chars"]]
    delta_150 = eng.select_incremental_delta(hanzi_150, add_count=150)
    assert len(delta_150) == 150
    assert len(set(delta_150) & set(hanzi_150)) == 0
    cov_inc = eng.evaluate_coverage(hanzi_150 + delta_150)
    assert cov_inc["idc_structures_covered"] == 12
    assert cov_inc["weighted_component_coverage"] >= 0.88

    # 验证结构检索不会返回极扁字，且为走之底「逊」命中带「辶」的参考字「过/进/这」
    fake_refs = {c: Path(f"U{ord(c):04X}_v1.png") for c in hanzi_150}
    sel = StructureAwareStyleSelector(eng, fake_refs, top_k=4)
    top_xun = [r[0] for r in sel.rank_references("逊")]
    assert any(c in top_xun for c in ("过", "进", "这"))
    assert "一" not in [r[0] for r in sel.rank_references("武")]


def test_mcp_app_and_studio_protocol():
    from hwlab.api.mcp_server import STUDIO_APP_URI, STUDIO_MIME_TYPE, handle_jsonrpc_message

    init = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert "resources" in init["result"]["capabilities"]

    tlist = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    tools = {t["name"]: t for t in tlist["result"]["tools"]}
    assert "hwlab_open_studio" in tools
    assert "hwlab_textbook_search" in tools
    assert "hwlab_textbook_extract" in tools
    assert tools["hwlab_open_studio"]["_meta"]["ui"]["resourceUri"] == STUDIO_APP_URI
    assert tools["hwlab_app_page"]["_meta"]["ui"]["visibility"] == ["app"]

    rlist = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 3, "method": "resources/list", "params": {}})
    assert rlist["result"]["resources"][0]["uri"] == STUDIO_APP_URI

    rread = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 4, "method": "resources/read", "params": {"uri": STUDIO_APP_URI}})
    c0 = rread["result"]["contents"][0]
    assert c0["mimeType"] == STUDIO_MIME_TYPE
    assert "<!doctype html>" in c0["text"].lower()


def test_textbook_toc_range_and_search():
    from hwlab.data.textbook import _compute_chapter_ranges, _score_match

    raw = [[1, "第一章 力学", 10], [2, "实验一 表面张力", 12], [2, "实验二 杨氏模量", 18], [1, "第二章 电学", 25]]
    ch = _compute_chapter_ranges(raw, total_pages=40)
    assert ch[1]["start_page"] == 12 and ch[1]["end_page"] == 17
    assert ch[2]["start_page"] == 18 and ch[2]["end_page"] == 24
    assert ch[3]["start_page"] == 25 and ch[3]["end_page"] == 40
    assert _score_match("杨氏模量", "实验二 用光杠杆法测钢的杨氏模量") > 40.0
    assert _score_match("不存在的实验", "实验二 杨氏模量") == 0.0


def test_export_pdf_append_raw_attachments():
    import tempfile
    import pymupdf
    from PIL import Image
    from hwlab.service import _append_attachments_to_pdf

    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        src_pdf = t / "body.pdf"
        doc = pymupdf.open()
        doc.new_page(width=595, height=842)
        doc.new_page(width=595, height=842)
        doc.save(str(src_pdf))
        doc.close()

        raw_img = t / "raw_record.jpg"
        Image.new("RGB", (800, 1100), (245, 245, 245)).save(str(raw_img))

        out_pdf = t / "merged.pdf"
        info = _append_attachments_to_pdf(src_pdf, out_pdf, [str(raw_img)])
        assert info["body_pages"] == 2
        assert info["appended_pages"] == 1
        assert info["total_pages"] == 3
        chk = pymupdf.open(str(out_pdf))
        assert len(chk) == 3
        chk.close()


def test_hardware_auto_adaptation_all_tiers():
    from hwlab.hardware import (
        build_profile_from_specs,
        recommend_torch_wheel_for_cuda,
        resolve_infer_batch_size,
        resolve_inference_steps,
        resolve_max_variants,
    )

    # 1. 驱动版本 -> PyTorch wheel 精准匹配
    assert recommend_torch_wheel_for_cuda("12.9") == "cu128"
    assert recommend_torch_wheel_for_cuda("12.6") == "cu124"
    assert recommend_torch_wheel_for_cuda("12.2") == "cu121"
    assert recommend_torch_wheel_for_cuda("11.8") == "cu118"
    assert recommend_torch_wheel_for_cuda("11.2") == "cpu"

    # 2. 老架构 4 GB 显卡（无 bf16 -> 自动 fp16，小 batch=4，2x4 梯度累积）
    p4 = build_profile_from_specs("cuda", "GTX 1650", vram_total_gb=4.0, vram_free_gb=3.2, bf16_supported=False, fp16_supported=True)
    assert p4.tier == "cuda_ultra_low" and p4.amp_dtype == "fp16" and p4.recommended_infer_batch == 4
    assert p4.recommended_train_micro_batch == 2 and p4.recommended_train_grad_accum == 4
    # 旧配置写死 batch_size=48 时必须被安全护栏截断！
    assert resolve_infer_batch_size(p4, 48) <= 8

    # 3. 6 GB 笔记本显卡
    p6 = build_profile_from_specs("cuda", "RTX 4050 Laptop", vram_total_gb=6.0, vram_free_gb=4.8, bf16_supported=True, fp16_supported=True)
    assert p6.tier == "cuda_low" and p6.amp_dtype == "bf16" and p6.recommended_infer_batch == 12
    assert p6.recommended_train_micro_batch == 4 and p6.recommended_train_grad_accum == 2

    # 4. 8 GB 主流笔记本（正常空闲 vs 后台被游戏占满仅剩 1.4 GB 空闲）
    p8 = build_profile_from_specs("cuda", "RTX 5060 Laptop", vram_total_gb=8.0, vram_free_gb=6.4, bf16_supported=True, fp16_supported=True)
    assert p8.tier == "cuda_mid" and p8.recommended_infer_batch == 16 and p8.recommended_max_variants == 3
    assert resolve_infer_batch_size(p8, 48) <= 20
    p8_busy = build_profile_from_specs("cuda", "RTX 5060 Laptop", vram_total_gb=8.0, vram_free_gb=1.4, bf16_supported=True, fp16_supported=True)
    assert p8_busy.recommended_infer_batch == 4 and p8_busy.recommended_train_micro_batch == 2

    # 5. Apple Silicon MPS
    pmps = build_profile_from_specs("mps", "Apple M3", system_ram_gb=16.0)
    assert pmps.tier == "mps" and pmps.amp_dtype == "fp16" and pmps.recommended_infer_batch == 8

    # 6. 纯 CPU 轻薄本 + 有 NVIDIA 显卡却误装 CPU 版 PyTorch 的精准诊断
    pcpu = build_profile_from_specs("cpu", "Intel i7", cpu_cores=16, system_ram_gb=16.0)
    assert pcpu.tier == "cpu" and resolve_max_variants(pcpu, 0) == 1 and resolve_inference_steps(pcpu, 0) == 8
    assert pcpu.diagnostic_warning is None

    pmismatch = build_profile_from_specs(
        "cpu", "Intel i7", cpu_cores=16, system_ram_gb=32.0,
        nvidia_smi_gpu="RTX 4060 Laptop", nvidia_driver_cuda="12.6",
    )
    assert pmismatch.diagnostic_warning and "未激活 CUDA" in pmismatch.diagnostic_warning
    assert pmismatch.diagnostic_fix_cmd and "cu124" in pmismatch.diagnostic_fix_cmd


def test_oom_backoff_retry_recovers_gracefully():
    from PIL import Image
    from hwlab.config import ModelConfig, ProfileConfig
    from hwlab.hardware import build_profile_from_specs
    from hwlab.model.fontdiffuser_backend import FontDiffuserBackend

    profile = ProfileConfig.load()
    hw = build_profile_from_specs("cuda", "MockGPU", vram_total_gb=8.0, vram_free_gb=6.0, bf16_supported=True, fp16_supported=True)
    be = FontDiffuserBackend(profile.paths, ModelConfig(batch_size=16), hw_profile=hw)
    be._unet = object()
    be._device = "cpu"
    be._ensure_loaded = lambda: None  # type: ignore[method-assign]

    attempted_sizes = []

    def fake_run_chunk(chunk, **kwargs):
        attempted_sizes.append(len(chunk))
        if len(chunk) > 4:
            raise RuntimeError("CUDA out of memory. Tried to allocate 512 MiB")
        return [Image.new("RGB", (96, 96), (255, 255, 255)) for _ in chunk]

    be._run_chunk = fake_run_chunk  # type: ignore[method-assign]
    out = be.generate_batch(list("测试自动显存退避机制"), [Path("dummy.png")], seed=1)
    assert len(out) == 10
    # 10 -> OOM -> 5 -> OOM -> 2(ok), 2(ok), 2(ok), 2(ok), 2(ok)
    assert attempted_sizes[0] == 10 and attempted_sizes[1] == 5 and attempted_sizes[2] == 2
    assert be._runtime_batch_cap == 2


def test_trainer_grad_accum_equivalence():
    from hwlab.model.trainer import compute_train_micro_batch_and_accum

    assert compute_train_micro_batch_and_accum(8, 8) == (8, 1)
    assert compute_train_micro_batch_and_accum(8, 4) == (4, 2)
    assert compute_train_micro_batch_and_accum(8, 2) == (2, 4)
    micro, acc = compute_train_micro_batch_and_accum(8, 3)
    assert micro <= 3 and micro * acc >= 8


def test_fidelity_score_cache_hit_and_invalidation():
    import tempfile
    from PIL import Image
    from hwlab.glyph.qa import FidelityScoreCache
    from hwlab.model.fontdiffuser_backend import render_content_char

    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        img_p = t / "AI_U98CE_v1.png"
        ref = np.array(render_content_char("风", 96).convert("L"), dtype=np.uint8)
        Image.fromarray(ref).save(img_p)

        calls = {"n": 0}

        def loader(p: Path) -> np.ndarray:
            calls["n"] += 1
            return np.array(Image.open(p).convert("L"), dtype=np.uint8)

        c1 = FidelityScoreCache(t)
        s1 = c1.get_or_compute(img_p, "风", loader)
        c1.save_if_dirty()
        assert calls["n"] == 1 and s1["score"] > 0.95

        # 第二次重新加载持久化 JSON 应 100% 命中缓存、不再调用 loader
        c2 = FidelityScoreCache(t)
        s2 = c2.get_or_compute(img_p, "风", loader)
        assert calls["n"] == 1 and s2["score"] == s1["score"]

        # 覆盖文件（模拟修字替换）后自动失效并重算
        Image.fromarray(np.full((96, 96), 255, dtype=np.uint8)).save(img_p)
        c3 = FidelityScoreCache(t)
        s3 = c3.get_or_compute(img_p, "风", loader)
        assert calls["n"] == 2 and s3["score"] == 0.0


def test_intel_xpu_and_cpu_hybrid_zero_finetune_profile():
    from hwlab.hardware import (
        build_profile_from_specs,
        is_intel_xpu_capable_gpu,
        resolve_hanzi_mode,
        resolve_inference_steps,
    )

    assert is_intel_xpu_capable_gpu(("Intel(R) Arc(TM) Graphics",)) is not None
    assert is_intel_xpu_capable_gpu(("AMD Radeon(TM) 780M Graphics",)) is None

    # Intel Core Ultra / Arc 核显 XPU 档位
    pxpu = build_profile_from_specs("xpu", "Intel Arc Graphics", vram_total_gb=8.0, bf16_supported=True, power_mode="balanced")
    assert pxpu.tier == "xpu" and pxpu.device == "xpu:0" and pxpu.amp_dtype == "bf16"
    assert resolve_hanzi_mode(pxpu, "auto") == "ai_only" and resolve_inference_steps(pxpu, 0) == 10

    # 纯 CPU / AMD 核显轻薄本（支持 oneDNN bf16 vs 老 CPU fp32）
    pcpu_new = build_profile_from_specs(
        "cpu", "AMD Ryzen 7", cpu_cores=16, system_ram_gb=16.0,
        detected_gpus=("AMD Radeon 780M Graphics",), cpu_bf16_fast=True, power_mode="balanced",
    )
    assert pcpu_new.amp_dtype == "bf16" and pcpu_new.recommended_steps == 8
    assert pcpu_new.recommended_hanzi_mode == "hybrid" and pcpu_new.recommend_zero_finetune is True
    assert pcpu_new.safe_cpu_threads <= 12  # 绝不拉满 16 核影响前台日常使用

    # 若机器有 Intel Arc 核显却装了 CPU 版 PyTorch，必须给出原生 xpu 一键升级指引
    pcpu_intel = build_profile_from_specs(
        "cpu", "Intel Core Ultra 7", cpu_cores=16,
        detected_gpus=("Intel(R) Arc(TM) Graphics",), cpu_bf16_fast=True,
    )
    assert pcpu_intel.diagnostic_warning and "XPU" in pcpu_intel.diagnostic_warning
    assert pcpu_intel.diagnostic_fix_cmd and "/whl/xpu" in pcpu_intel.diagnostic_fix_cmd

    # eco 静音模式 batch 减半、线程收紧至 <= 35%
    peco = build_profile_from_specs("cuda", "RTX 4060 Laptop", 8.0, 6.5, True, True, cpu_cores=16, power_mode="eco")
    assert peco.recommended_infer_batch == 8 and peco.safe_cpu_threads <= 6


def test_background_friendly_guard_and_runtime_status():
    import platform
    import tempfile
    from hwlab.runtime import BackgroundFriendlyGuard, RuntimeStatusTracker

    with BackgroundFriendlyGuard("balanced") as g:
        if platform.system() == "Windows":
            assert g.applied_level == "below_normal"
        else:
            assert g.applied_level in ("nice+10", "unsupported")

    with tempfile.TemporaryDirectory() as td:
        tr = RuntimeStatusTracker(Path(td) / "runtime_status.json")
        assert tr.read()["state"] == "idle"
        tr.write({"state": "running", "task": "generate_glyphs", "done": 12, "total": 40, "pct": 30.0})
        cur = tr.read()
        assert cur["state"] == "running" and cur["done"] == 12 and cur["pct"] == 30.0
        tr.mark_idle("done")
        assert tr.read()["state"] == "idle"


def test_deform_conv_bf16_safe_guard():
    import torch
    import torchvision.ops as tv_ops
    from hwlab.model.fontdiffuser_backend import patch_deform_conv_safe

    dcn = tv_ops.DeformConv2d(4, 4, kernel_size=3, padding=1).eval()
    assert patch_deform_conv_safe(dcn, "cpu") == 1
    x = torch.randn(1, 4, 8, 8)
    off = torch.randn(1, 18, 8, 8) * 0.1
    with torch.inference_mode():
        y_fp32 = dcn(x, off)
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            y_bf16 = dcn(x.to(torch.bfloat16), off.to(torch.bfloat16))
    assert y_bf16.dtype == torch.bfloat16
    assert torch.allclose(y_fp32, y_bf16.float(), atol=5e-2)


def test_cpu_hybrid_auto_cuts_ai_tasks(synthetic_glyph_profile):
    from hwlab.config import ModelConfig, ProfileConfig
    from hwlab.glyph.pool import GlyphPool
    from hwlab.hardware import build_profile_from_specs

    profile = ProfileConfig.load(synthetic_glyph_profile)
    sample_text = list("实验测量电流电压磁场光学干涉衍射偏振的是一了在有")
    # 同一文档在 CPU 档 (auto -> hybrid) 需生成的 AI 变体数应远少于 GPU 档 (auto -> ai_only)
    cfg_auto = ModelConfig(hanzi_mode="auto", max_variants=0)

    pool_gpu = GlyphPool(profile.paths, cfg_auto)
    pool_gpu._hw_profile = build_profile_from_specs("cuda", "Mock8G", 8.0, 6.4, True, True)
    pool_gpu.ai_cache = {}
    _, tasks_gpu = pool_gpu.compute_variant_tasks(sample_text)

    pool_cpu = GlyphPool(profile.paths, cfg_auto)
    pool_cpu._hw_profile = build_profile_from_specs("cpu", "MockCPU", cpu_cores=8, cpu_bf16_fast=True)
    pool_cpu.ai_cache = {}
    _, tasks_cpu = pool_cpu.compute_variant_tasks(sample_text)

    assert pool_gpu.effective_hanzi_mode() == "ai_only"
    assert pool_cpu.effective_hanzi_mode() == "hybrid"
    assert len(tasks_cpu) < len(tasks_gpu)


def test_bootstrap_check_and_host_detection(tmp_path):
    from shutil import copytree

    from hwlab.bootstrap import check_base_models, detect_and_configure_hosts

    st = check_base_models()
    assert "ready" in st and "modules" in st
    # Host detection generates ready-to-use files even with apply=False.
    root = find_project_root()
    for template_dir in ("configs/mcp", "plugins/deepseek-harness"):
        copytree(root / template_dir, tmp_path / template_dir)
    h = detect_and_configure_hosts(project_root=tmp_path, apply=False)
    assert "hosts" in h and "codex" in h["hosts"] and "deepseek_harness" in h["hosts"]


def test_studio_auth_cors_and_tool_permissions():
    import json
    import socket
    import tempfile
    import threading
    import time
    import urllib.error
    import urllib.request
    import uvicorn
    from hwlab.api.studio_server import CAPTURE_WRITE_TOOLS, READ_ONLY_TOOLS, create_studio_app
    from hwlab.service import run_preview_local_image, run_read_markdown, run_save_markdown

    app = create_studio_app(
        session_token="local-secret-tok",
        lan_token="lan-secret-tok",
        lan_scope="capture",
    )
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = int(s.getsockname()[1])

    # 重建绑定精确端口 CORS 的 app
    app = create_studio_app(
        session_token="local-secret-tok",
        lan_token="lan-secret-tok",
        lan_scope="capture",
        port=port,
    )
    cfg = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(cfg)
    th = threading.Thread(target=server.run, daemon=True)
    th.start()

    base = f"http://127.0.0.1:{port}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        for _ in range(40):
            try:
                with opener.open(f"{base}/api/health", timeout=1) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(0.1)

        # 1. 不带 ?token= 的 GET / 不得泄漏会话 Token！
        with opener.open(f"{base}/", timeout=3) as r:
            html_anon = r.read().decode("utf-8")
            assert '<meta name="hwlab-token"' not in html_anon
            assert "local-secret-tok" not in html_anon
            assert "no-store" in r.headers.get("Cache-Control", "")

        # 2. 携带启动 ?token=local-secret-tok 访问 GET / 才注入对应 Token
        with opener.open(f"{base}/?token=local-secret-tok", timeout=3) as r:
            html_authed = r.read().decode("utf-8")
            assert '<meta name="hwlab-token" content="local-secret-tok">' in html_authed

        # 3. 未带 Token 调用工具必须返回 401
        req_unauth = urllib.request.Request(
            f"{base}/api/tool/hwlab_status",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            opener.open(req_unauth, timeout=3)
            raise AssertionError("未认证请求不应放行")
        except urllib.error.HTTPError as e:
            assert e.code == 401

        # 4. 携本机令牌调用只读/全权工具成功
        req_ok = urllib.request.Request(
            f"{base}/api/tool/hwlab_status",
            data=b"{}",
            headers={"Content-Type": "application/json", "X-HWLAB-Token": "local-secret-tok"},
            method="POST",
        )
        with opener.open(req_ok, timeout=3) as r:
            body = json.loads(r.read().decode("utf-8"))
            assert body["ok"] is True

        # 5. 双令牌权限隔离：即使走 127.0.0.1 回环，携 lan_token 调用全写工具也必须被 403 拒绝（不靠 IP 盲授全权）
        req_lan_write = urllib.request.Request(
            f"{base}/api/tool/hwlab_app_save_md",
            data=b'{"md_path":"x.md","content":"hi"}',
            headers={"Content-Type": "application/json", "X-HWLAB-Token": "lan-secret-tok"},
            method="POST",
        )
        try:
            opener.open(req_lan_write, timeout=3)
            raise AssertionError("lan_token 不应允许调用高权限写入工具")
        except urllib.error.HTTPError as e:
            assert e.code == 403

        req_lan_ro = urllib.request.Request(
            f"{base}/api/tool/hwlab_status",
            data=b"{}",
            headers={"Content-Type": "application/json", "X-HWLAB-Token": "lan-secret-tok"},
            method="POST",
        )
        with opener.open(req_lan_ro, timeout=3) as r:
            assert json.loads(r.read().decode("utf-8"))["ok"] is True

        # 6. 精确同端口 CORS：拒绝外部域与其他本机端口 (localhost:3000)
        for bad_orig in ("https://evil.example", "http://localhost:3000"):
            req_cors = urllib.request.Request(
                f"{base}/api/health",
                headers={"Origin": bad_orig},
                method="GET",
            )
            with opener.open(req_cors, timeout=3) as r:
                acao = r.headers.get("Access-Control-Allow-Origin")
                assert acao is None or acao != bad_orig and acao != "*"

        assert "hwlab_app_save_char" in CAPTURE_WRITE_TOOLS
        assert "hwlab_status" in READ_ONLY_TOOLS and "hwlab_exp_status" in READ_ONLY_TOOLS
    finally:
        server.should_exit = True
        th.join(timeout=5)

    # 7. 路径沙箱检查：拦截越界系统文件与非白名单扩展名
    try:
        run_read_markdown(r"C:\Windows\win.ini")
        raise AssertionError("系统文件读取必须被路径沙箱拒绝")
    except PermissionError:
        pass
    with tempfile.TemporaryDirectory() as td:
        p_py = Path(td) / "evil.py"
        p_py.write_text("print(1)", encoding="utf-8")
        try:
            run_save_markdown(str(p_py), "hack")
            raise AssertionError("非 Markdown 扩展名写入必须被拦截")
        except PermissionError:
            pass
        try:
            run_preview_local_image(str(p_py))
            raise AssertionError("越界或非图片后缀预览必须被拦截")
        except PermissionError:
            pass


def test_studio_upload_magic_size_and_unique_name():
    import asyncio
    import io
    import tempfile
    from fastapi import HTTPException
    from starlette.datastructures import UploadFile
    from hwlab.api.studio_server import ALLOWED_MATERIAL_EXTS, _stream_save_upload, validate_file_magic

    # 1. 魔数校验：正常过、伪造拦
    assert validate_file_magic(".pdf", b"%PDF-1.7\n...") is True
    assert validate_file_magic(".pdf", b"MZ\x90\x00not_a_pdf") is False
    assert validate_file_magic(".png", b"\x89PNG\r\n\x1a\nxxxx") is True
    assert validate_file_magic(".png", b"<script>alert(1)</script>") is False
    assert validate_file_magic(".md", "# 实验报告\n".encode("utf-8")) is True
    assert validate_file_magic(".md", b"abc\x00binary") is False

    # 2. 流式保存：同名覆盖防护 + 超大拒绝 + 失败无 .part 残留
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        f1 = UploadFile(filename="../../evil/../report.pdf", file=io.BytesIO(b"%PDF-1.7\nhello"))
        f2 = UploadFile(filename="report.pdf", file=io.BytesIO(b"%PDF-1.7\nhello"))
        p1 = asyncio.run(_stream_save_upload(f1, d, frozenset({".pdf"}), 1024))
        p2 = asyncio.run(_stream_save_upload(f2, d, frozenset({".pdf"}), 1024))
        assert p1.exists() and p2.exists() and p1 != p2 and p1.parent == d.resolve()

        f_big = UploadFile(filename="big.pdf", file=io.BytesIO(b"%PDF-1.7\n" + b"a" * 2048))
        try:
            asyncio.run(_stream_save_upload(f_big, d, frozenset({".pdf"}), 512))
            raise AssertionError("超过体积上限应触发 413")
        except HTTPException as exc:
            assert exc.status_code == 413
        assert not list(d.glob("*.part"))
        assert ".png" in ALLOWED_MATERIAL_EXTS


def test_bootstrap_sha256_and_pinned_commit():
    import tempfile
    from hwlab.bootstrap import (
        BASE_CKPT_ZIP_SHA256,
        PINNED_FONTDIFFUSER_COMMIT,
        check_base_models,
        compute_file_sha256,
    )

    assert len(PINNED_FONTDIFFUSER_COMMIT) == 40
    assert len(BASE_CKPT_ZIP_SHA256) == 64
    with tempfile.TemporaryDirectory() as td:
        fp = Path(td) / "sample.bin"
        fp.write_bytes(b"handwriting-lab")
        digest = compute_file_sha256(fp)
        assert len(digest) == 64 and digest == compute_file_sha256(fp)
    st = check_base_models()
    assert st["pinned_commit"] == PINNED_FONTDIFFUSER_COMMIT


def test_all_component_versions_aligned():
    import json
    import re
    import hwlab

    root = find_project_root()
    ver = hwlab.__version__
    pyproj = (root / "pyproject.toml").read_text(encoding="utf-8")
    m = re.search(r'^version\s*=\s*"([^"]+)"', pyproj, re.MULTILINE)
    assert m and m.group(1) == ver
    dsh_pkg = json.loads((root / "plugins" / "deepseek-harness" / "package.json").read_text(encoding="utf-8"))
    web_pkg = json.loads((root / "web" / "package.json").read_text(encoding="utf-8"))
    assert dsh_pkg["version"] == ver
    assert web_pkg["version"] == ver


def test_diagnostics_export_is_bounded_and_omits_private_input():
    import json
    from tempfile import TemporaryDirectory
    from unittest.mock import patch

    from hwlab.api.mcp_server import dispatch_tool
    from hwlab.cli import main

    with TemporaryDirectory() as tmp, patch("hwlab.diagnostics.MAX_EVENTS", 2):
        root = Path(tmp)
        profile = root / "profile.yaml"
        profile.write_text(f"paths:\n  output_dir: '{(root / 'output').as_posix()}'\n", encoding="utf-8")
        for marker in ("private-first.md", "private-second.md", "private-third.md"):
            try:
                dispatch_tool("hwlab_app_save_md", {
                    "profile": str(profile), "md_path": str(root / marker),
                    "content": "private report content", "expected_hash": "invalid",
                }, caller_source="studio_ui")
            except (ValueError, PermissionError):
                pass
            else:
                raise AssertionError("The missing report must fail")
        report = dispatch_tool("hwlab_app_diagnostics", {"profile": str(profile)})
        assert len(report["events"]) == 2
        assert all(event["outcome"] == "failed" for event in report["events"])
        assert all(event["channel"] == "studio_ui" for event in report["events"])
        assert "private-" not in json.dumps(report)
        assert "private report content" not in json.dumps(report)
        assert str(root) not in json.dumps(report)
        target = root / "share.json"
        assert main(["diagnostics", "--profile", str(profile), "--output", str(target)]) == 0
        assert json.loads(target.read_text(encoding="utf-8")) == report









