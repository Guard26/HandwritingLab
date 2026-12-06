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


def test_ai_only_variant_budget_and_deck_shuffle():
    from hwlab.config import ProfileConfig
    from hwlab.glyph.pool import GlyphPool

    profile = ProfileConfig.load()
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
    assert {"glyph_visual_qa_prompt", "auto_ingest_images_prompt"} == prompt_names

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






