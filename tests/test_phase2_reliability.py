from pathlib import Path

import pytest
import pymupdf

from hwlab.api.mcp_server import dispatch_tool
from hwlab.service import (
    run_analyze_experiment,
    run_create_workspace,
    run_export_output,
    run_generate_report_draft,
    run_plot_experiment,
    run_manage_materials,
    run_render_markdown,
)


def test_interleaved_experiment_outputs_stay_in_their_workspaces(synthetic_glyph_profile):
    profile = synthetic_glyph_profile

    def generate(name, values):
        workspace = run_create_workspace(name, profile_path=profile)
        root = Path(workspace["workspace_dir"])
        spec = {"title": "周期测量", "measurements": [
            {"name": "周期", "symbol": "T", "unit": "s", "values": values, "instrument_error": 0.005},
        ]}
        run_analyze_experiment(spec=spec, workspace_dir=str(root), profile_path=profile)
        summary = str(root / "analysis_summary.json")
        plots = dispatch_tool("hwlab_plot_experiment", {"summary_path": summary, "profile": profile})
        draft = run_generate_report_draft(summary_path=summary, profile_path=profile)
        return root, Path(draft["md_path"]), Path(plots["figures"][0]["path"])

    first, first_draft, first_figure = generate("Experiment A", [0.50, 0.51])
    original = first_draft.read_bytes(), first_figure.read_bytes()
    second, second_draft, second_figure = generate("Experiment B", [1.50, 1.51])
    assert first_draft.is_relative_to(first) and first_figure.is_relative_to(first)
    assert second_draft.is_relative_to(second) and second_figure.is_relative_to(second)
    assert original == (first_draft.read_bytes(), first_figure.read_bytes())
    assert original != (second_draft.read_bytes(), second_figure.read_bytes())
    with pytest.raises((ValueError, PermissionError)):
        run_plot_experiment(
            summary_path=str(first / "analysis_summary.json"), out_dir=str(second / "figures"), profile_path=profile,
        )


def test_standalone_export_binds_attachments_to_the_rendered_markdown(tmp_path, synthetic_glyph_profile):
    profile = synthetic_glyph_profile
    raw = tmp_path / "raw.pdf"
    with pymupdf.open() as doc:
        doc.new_page().insert_text((72, 72), "SYNTHETIC RAW RECORD")
        doc.save(raw)
    first = tmp_path / "first.md"
    second = tmp_path / "second.md"
    for report in (first, second):
        report.write_text("# Test report\n\nSynthetic body.", encoding="utf-8")
    render = dict(profile_path=profile, no_gpu=True, qa_enabled=False, no_preview=True)
    first_body = run_render_markdown(input_md=str(first), **render)["pdf_path"]
    items = run_manage_materials(action="add_paths", kind="raw_data", paths=[str(raw)], profile_path=profile)
    mid = items["materials"][0]["id"]
    for selector in ({}, {"append_material_ids": [mid]}):
        result = run_export_output(src_pdf=first_body, profile_path=profile, **selector)
        with pymupdf.open(result["exported_path"]) as doc:
            assert len(doc) == result["body_pages"] + 1
            assert "SYNTHETIC RAW RECORD" in doc[-1].get_text()
    assert run_export_output(src_pdf=first_body, append_material_ids=[], profile_path=profile)["appended_pages"] == 0
    second_body = run_render_markdown(input_md=str(second), **render)["pdf_path"]
    assert run_export_output(src_pdf=second_body, profile_path=profile)["appended_pages"] == 0
    with pytest.raises((ValueError, PermissionError)):
        run_export_output(src_pdf=second_body, append_material_ids=[mid], profile_path=profile)


def test_mixed_import_requires_confirmation_and_excludes_handouts(tmp_path, synthetic_glyph_profile):
    profile = synthetic_glyph_profile
    root = Path(run_create_workspace("Mixed materials", profile_path=profile)["workspace_dir"])
    originals = [root / name for name in ("lecture_handout.pdf", "signed_raw_record.pdf", "scan.pdf")]
    for path in originals:
        with pymupdf.open() as doc:
            doc.new_page().insert_text((72, 72), path.stem)
            doc.save(path)
    materials = run_manage_materials(
        action="add_paths", kind="auto", paths=[str(path) for path in originals], profile_path=profile,
    )["materials"]
    assert [(item["kind"], item["append_to_pdf"]) for item in materials] == [
        ("handout", False), ("raw_data", True), ("unclassified", False),
    ]
    body = root / "body.pdf"
    with pymupdf.open() as doc:
        doc.new_page()
        doc.save(body)
    with pytest.raises(ValueError, match="scan.pdf"):
        run_export_output(src_pdf=str(body), profile_path=profile)
    with pytest.raises(ValueError):
        run_manage_materials(action="toggle_append", item_id=materials[0]["id"], append_to_pdf=True, profile_path=profile)
    run_manage_materials(action="set_kind", item_id=materials[2]["id"], kind="handout", profile_path=profile)
    result = run_export_output(src_pdf=str(body), profile_path=profile)
    with pymupdf.open(result["exported_path"]) as exported:
        assert len(exported) == 2
        assert "signed_raw_record" in exported[-1].get_text()
