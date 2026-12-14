"""Synthetic closing regressions, no personal data or model required."""
import math
from pathlib import Path

import pymupdf
import pytest

from hwlab import service
from hwlab.experiment import analyze_experiment


@pytest.mark.parametrize("draft", [False, True])
def test_orphaned_preview_is_never_reused(tmp_path, synthetic_glyph_profile, draft):
    md = tmp_path / "example.md"
    md.write_text("Synthetic")
    folder = tmp_path / ("x_draft_preview_pages" if draft else "x_pages")
    folder.mkdir()
    original = folder / "page_01.png"
    original.write_bytes(b"protected original")
    render = service.run_preview_markdown if draft else service.run_render_markdown
    result = render(str(md), output_pdf=str(tmp_path / "x.pdf"), no_gpu=True,
                    paper="blank_a4", profile_path=synthetic_glyph_profile)
    assert original.read_bytes() == b"protected original"
    assert Path(result["preview_paths"][0]).parent != folder


def test_exported_copy_cannot_be_mistaken_for_a_body(tmp_path, synthetic_glyph_profile):
    body, record = tmp_path / "body.pdf", tmp_path / "record.pdf"
    for path in (body, record):
        with pymupdf.open() as doc:
            doc.new_page().insert_text((60, 60), path.name)
            doc.save(path)
    export = service.run_export_output
    args = {"profile_path": synthetic_glyph_profile}
    first = export(str(body), append_files=[str(record)], **args)
    for selection in ({"append_files": [str(record)]}, {"append_material_ids": []}):
        with pytest.raises(ValueError, match="已含附件"):
            export(first["exported_path"], **selection, **args)


@pytest.mark.parametrize("x,expr,u", [(1e-12, "1/x", 1e10), (1e-12, "sqrt(x)", 5e-9),
                                      (1e-12, "1e10+x", 1e-14)])
def test_sensitivity_at_disparate_scales(x, expr, u):
    result = analyze_experiment({"constants": {"x": {"value": x, "uncertainty": 1e-14}},
                                 "derived": [{"symbol": "out", "expr": expr}]})
    assert result["derived"][0]["u_c"] == pytest.approx(u, rel=1e-10, abs=0)


@pytest.mark.parametrize("cov", [-0.06, -0.03, 0, 0.04, 0.06])
def test_correlated_diamond_chain(cov):
    # a=x*y, b=a+x, c=a-y, d=2*b-c = x*y+2*x+y. Gradient at (2,3) is (5,3).
    result = analyze_experiment({
        "constants": {"x": {"value": 2, "uncertainty": 0.2}, "y": {"value": 3, "uncertainty": 0.3}},
        "covariances": {"x:y": cov},
        "derived": [{"symbol": s, "expr": e} for s, e in
                    [("a", "x*y"), ("b", "a+x"), ("c", "a-y"), ("d", "2*b-c"), ("out", "d-x*y-2*x-y")]],
    })
    d, out = result["derived"][-2:]
    assert d["u_c"] == pytest.approx(math.sqrt(1.81 + 30*cov))
    assert out["u_c"] == pytest.approx(0, abs=1e-12)


@pytest.mark.parametrize("expr,slope", [
    ("sin(x)", math.cos(.5)), ("cos(x)", -math.sin(.5)), ("tan(x)", 1/math.cos(.5)**2),
    ("asin(x)", 2/math.sqrt(3)), ("acos(x)", -2/math.sqrt(3)), ("atan(x)", .8),
    ("exp(x)", math.exp(.5)), ("log(x)", 2), ("log10(x)", 2/math.log(10)),
    ("abs(-x)", 1), ("x**x", math.sqrt(.5)*(1+math.log(.5))), ("(-x)**3", -.75),
])
def test_function_partials(expr, slope):
    result = analyze_experiment({"constants": {"x": {"value": .5, "uncertainty": .01}},
                                 "derived": [{"symbol": "out", "expr": expr}]})
    node = result["derived"][0]
    assert node["provenance"]["sensitivity_by_source"]["x"] == pytest.approx(slope)
    assert node["u_c"] == pytest.approx(abs(slope)*.01)


def test_previous_approval_status_requests_recalculation(tmp_path):
    from hwlab.experiment import ExperimentWorkflow

    wf = ExperimentWorkflow.load_or_create(tmp_path / "experiment_state.json")
    wf.artifacts["summary"].update(path="old.json", uncertainty_model_version=2)
    wf.artifacts["validation"].update(passed=True, stale=False)
    status = wf.snapshot()
    assert not status["can_render"] and not status["approval_valid"]
    assert "重新分析" in status["approval_stale_reason"]


@pytest.mark.parametrize("expr", ["sqrt(x*x)", "(x*x)**0.5", "asin(1-x*x)", "acos(x*x-1)", "abs(x)"])
def test_singular_outer_derivative_is_not_zero(expr):
    result = analyze_experiment({"constants": {"x": {"value": 0, "uncertainty": .01}},
                                 "derived": [{"symbol": "out", "expr": expr}]})
    assert not result["can_render"]
    assert result["derived"][0]["u_c"] is None
    assert any(issue["code"] == "MATH_DOMAIN_ERROR" for issue in result["issues"])


def test_independent_zero_and_integer_power_have_finite_derivatives():
    result = analyze_experiment({"constants": {"x": {"value": 0, "uncertainty": .01}},
                                 "derived": [{"symbol": "out", "expr": "sqrt(0)+x+x**2"}]})
    assert result["derived"][0]["u_c"] == pytest.approx(.01)
