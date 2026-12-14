"""Synthetic STEM corpus shared with the offline review tests."""
import json
from pathlib import Path

import numpy as np
import pytest

from hwlab.config import PaperConfig, ProfileConfig
from hwlab.glyph.pool import GlyphPool
from hwlab.render.engine import HandwrittenReportEngine
from hwlab.render.math_ast import collect_chars_from_ast, math_diagnostics, parse_math_ast


def test_stem_structure():
    assert parse_math_ast(r"\sqrt[3]{x}")[0]["index"][0]["val"] == "3"
    assert parse_math_ast(r"\mathrm{m}")[0]["body"][0]["style"] == "upright"
    assert parse_math_ast("m")[0]["style"] == "italic"
    assert parse_math_ast(r"\dddot{x}")[0]["mark"] == "dddot"
    assert parse_math_ast(r"\sum_{i=1}^n")[0]["limits"]


@pytest.mark.parametrize("expr", [r"\begin{matrix}x\end{matrix}", r"\bra{x}", r"\foo{x}",
                                  r"\frac{x}", "x^2^3", r"\sqrt[3{x}", r"\left(x"])
def test_unsupported_math_is_visible(expr):
    assert math_diagnostics("text\n$$"+expr+"$$")[0]["line"] == 2
    with pytest.raises(ValueError):
        parse_math_ast(expr)


def test_stem_ink_and_symbols(synthetic_glyph_profile):
    profile = ProfileConfig.load(synthetic_glyph_profile)
    engine = HandwrittenReportEngine(GlyphPool(profile.paths, profile.model), PaperConfig.load("blank_a4"))
    corpus = json.loads(Path(__file__).with_name("stem.json").read_text("utf8"))
    for sample in corpus:
        nodes = parse_math_ast(sample["tex"])
        chars = collect_chars_from_ast(nodes)
        assert all(c in chars for c in sample["symbols"])
        w, a, d = engine.measure_ast(nodes, 56)
        assert 0 < w < engine.page_w - 200
        before = len(engine.cur_boxes)
        y = engine.cur_y + a + 10
        end = engine.draw_ast(nodes, 190, y, 56)
        assert abs(end-190-w) < 14
        assert engine.cur_boxes[before:]
        assert np.count_nonzero(engine.cur_page[int(y-a):int(y+d),190:int(end)] < 150) > 20
        engine.cur_y = y+d+35


def test_science_claims_match_legacy_names():
    from hwlab.experiment.report_builder import _parse_report_claims
    claims = _parse_report_claims(r"$\phi=999,\epsilon=3,v=3.0\,\mathrm{s}$")
    assert claims["φ"][0]["value"] == 999 and claims["ε"][0]["value"] == 3
    assert claims["v"][0]["unit"] == "s"
    for expr in (r"x^2^\circ", r"\left\|x\right\|"):
        assert math_diagnostics("$"+expr+"$")


def test_roman_unit_products():
    from hwlab.experiment.report_builder import _parse_report_claims, _units_consistent
    v = _parse_report_claims(r"$v=3.0\,\mathrm{m}\,\mathrm {s}^{-1}$")["v"][0]
    assert _units_consistent(v["unit"], "m/s")
    assert not _units_consistent(v["unit"], "m")
    assert not _units_consistent(v["unit"], "cm/s")

def test_review_matches_frozen_figure_and_detects_replacement(synthetic_glyph_profile):
    from PIL import Image
    import hwlab.service as svc

    opts = dict(profile_path=synthetic_glyph_profile)
    ws = svc.run_create_workspace("review", **opts)
    root = Path(ws["workspace_dir"])
    scope = dict(workspace_dir=str(root), **opts)
    svc.run_analyze_experiment(spec={"measurements": [
        {"symbol": "T", "unit": "s", "values": [1, 1.1], "resolution": 0.01}
    ]}, **scope)
    md = Path(svc.run_generate_report_draft(include_sections_1_to_3=False, **scope)["md_path"])
    md.write_text(md.read_text("utf8")+"\n![plot](a.png)\n","utf8")
    actual = root / "figures" / "a.png"
    actual.parent.mkdir(exist_ok=True)
    Image.new("RGB", (180,180), "red").save(actual)
    Image.new("RGB", (180,180), "blue").save(md.parent / "a.png")
    review = svc.run_read_markdown(str(md), **opts)
    figure = next(b for b in review["blocks"] if b["kind"] == "image")
    assert Path(figure["path"]) == actual
    assert svc.run_preview_local_image(str(actual), **opts)["sha256"] == figure["version"]
    Image.new("RGB", (180,180), "green").save(actual)
    with pytest.raises(ValueError, match="图表已改变"):
        svc.run_exp_approve_report(md_path=str(md), expected_figures_hash=review["figures_hash"],
                                   operation_source="studio_ui", **scope)
