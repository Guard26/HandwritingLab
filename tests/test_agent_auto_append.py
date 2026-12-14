"""Synthetic Agent approvals and records only. No student data or GPU backend."""
import json
from pathlib import Path

import pymupdf
import pytest
from PIL import Image

from hwlab import service
from hwlab.api.mcp_server import TOOLS_SCHEMA, dispatch_tool
from hwlab.cli import main
from hwlab.render.pdf_export import A4_PORTRAIT
from hwlab.storage import sha256_file, sha256_text


def test_agent_attachment_schema():
    props = {tool["name"]: tool["inputSchema"]["properties"] for tool in TOOLS_SCHEMA}
    for name in ("hwlab_exp_approve_report", "hwlab_render_markdown"):
        for field in ("append_files", "append_material_ids"):
            assert props[name][field]["type"] == "array"
            assert props[name][field]["items"] == {"type": "string"}
    assert props["hwlab_ingest_image"]["append_to_pdf"]["type"] == "boolean"
    omit = props["hwlab_render_markdown"]["no_attachments"]
    assert omit["type"] == "boolean" and omit["default"] is False


def _image(folder, name, color):
    path = folder / name
    Image.new("RGB", (127, 80), color).save(path)
    return str(path)


def _assert_records(path, count, files):
    with pymupdf.open(path) as doc:
        assert len(doc) == count + len(files)
        for page in doc:
            assert sorted((page.rect.width, page.rect.height)) == pytest.approx(A4_PORTRAIT, abs=0.02)
        for i, source in enumerate(files, count):
            image = pymupdf.Pixmap(doc, doc[i].get_images()[0][0])
            with Image.open(source) as original:
                assert image.samples == original.tobytes()


def test_agent_end_to_end_and_reexport(tmp_path, synthetic_glyph_profile, capsys):
    profile = synthetic_glyph_profile

    def call(tool, **args):
        return dispatch_tool("hwlab_" + tool, {"profile": profile, **args})

    ws = call("create_workspace", name="synthetic")
    wid = ws["workspace_id"]
    root = Path(ws["workspace_dir"])
    project = json.loads((root / ".hwlab/project.json").read_text("utf8"))
    assert wid == "ws_" + project["project_id"]
    assert service.run_manage_workspaces("open", directory=str(root), profile_path=profile)["active_workspace_id"] == wid
    items = []
    for name, color in (("04_原始记录1.png", "red"), ("05_原始记录2_签字.png", "green"), ("ppt.png", "blue")):
        result = call("ingest_image", src_path=_image(tmp_path, name, color), category="raw_data")
        assert Path(result["destination"]).parent == root / "raw_photos"
        items.append(result["material"])
    assert json.loads((root / "workspace.json").read_text("utf8"))["materials"] == items
    assert [m["append_to_pdf"] for m in items] == [True, True, False]
    assert all(m["classification_source"] == "ingest" for m in items)
    sources = [m["path"] for m in items[:2]]
    ids = [m["id"] for m in items[:2]]
    scope = {"workspace_dir": str(root)}
    call("analyze_experiment", **scope, spec={"title": "Synthetic test", "measurements": [
        {"symbol": "T", "unit": "s", "values": [0.50, 0.51], "resolution": 0.01},
    ]})
    call("plot_experiment", **scope)
    md = call("generate_report", **scope, include_sections_1_to_3=False)["md_path"]
    assert call("validate_report", md_path=md, state_path=str(root / "experiment_state.json"),
                summary_path=str(root / "analysis_summary.json"), images_dir=str(root / "figures"))["passed"]
    approve = dict(md_path=md, paper="blank_a4", user_quote="仅合成测试，批准定稿")
    render = dict(input_md=md, paper="blank_a4", no_gpu=True, qa_enabled=False)
    with pytest.raises(ValueError):
        call("render_markdown", **render, no_attachments=True)
    approval = call("exp_approve_report", **approve)["approval"]
    frozen = approval["snapshot_attachments"]
    assert len(frozen) == 2
    assert [sha256_file(Path(p)) for p in frozen] == [sha256_file(Path(p)) for p in sources]
    manifest = [(Path(p).name, sha256_file(Path(p))) for p in sources]
    assert approval["approval_manifest"]["attachments_manifest_hash"] == sha256_text(json.dumps(manifest, ensure_ascii=False))
    result = call("render_markdown", **render)
    n = result["body_pages"]
    assert n > 0 and result["appended_pages"] == 2 and result["total_pages"] == n + 2
    assert result["appended_files"] == sources
    assert Path(result["pdf_path"]).stat().st_size < 20_000_000
    _assert_records(result["pdf_path"], n, sources)
    _assert_records(result["body_pdf_path"], n, [])
    Path(result["preview_paths"][0]).rename(root / "orphan.png")
    other = root / "other.md"
    other.write_bytes(Path(md).read_bytes())
    call("app_workspaces", action="bind_md", active_md=str(other), workspace_id=wid)
    switched = call("app_state")
    assert not switched["session"]["last_preview_dir"] and not switched["workflow_status"]["approval_valid"]
    with pytest.raises(ValueError, match="当前报告"):
        call("app_export", workspace_id=wid)
    call("app_workspaces", action="bind_md", active_md=md, workspace_id=wid)
    assert call("app_state")["session"]["cached_render"]
    preview = service.run_get_render_page(str(Path(result["preview_paths"][0]).parent),
                                          page_num=n+2, workspace_id=wid, profile_path=profile)
    assert preview["is_attachment"] and not preview["boxes"]
    assert preview["total_pages"] == n+2 and preview["body_pages"] == n
    for params in ({}, {"src_pdf": result["pdf_path"], "append_material_ids": ids},
                   {"src_pdf": result["body_pdf_path"]}):
        export = call("app_export", workspace_id=wid, **params)
        assert export["total_pages"] == n + 2
        _assert_records(export["exported_path"], n, sources)
    capsys.readouterr()
    assert main(["export", "--workspace-id", wid, "--profile", profile, "--json"]) == 0
    _assert_records(json.loads(capsys.readouterr().out)["exported_path"], n, sources)
    draft = call("preview_markdown", **render, append_files=sources)
    _assert_records(draft["pdf_path"], draft["pages"], [])
    body = call("render_markdown", **render, no_attachments=True)
    assert body["appended_files"] == [] and body["appended_pages"] == 0
    _assert_records(body["pdf_path"], body["body_pages"], [])
    with pytest.raises(PermissionError):
        call("exp_approve_report", **approve, append_material_ids=[items[2]["id"]])
    reordered = call("exp_approve_report", **approve, append_material_ids=ids[::-1])["approval"]
    assert reordered["context"]["attachments"] == sources[::-1]
    with pytest.raises(ValueError, match="顺序"):
        call("render_markdown", **render, append_files=sources)
    final = call("render_markdown", **render, append_files=sources[::-1])
    _assert_records(final["pdf_path"], final["body_pages"], sources[::-1])
    body_path = Path(final["body_pdf_path"])
    body_path.write_bytes(body_path.read_bytes() + b"tampered")
    with pytest.raises(ValueError, match="审批记录"):
        call("app_export", workspace_id=wid, append_material_ids=[])
    state_file = root / "experiment_state.json"
    state = json.loads(state_file.read_text("utf8"))
    original = state_file.read_bytes()
    frozen_path = Path(reordered["snapshot_attachments"][0])
    redirected = tmp_path / frozen_path.name
    redirected.write_bytes(Path(sources[0]).read_bytes())
    state["approval"]["snapshot_attachments"][0] = str(redirected)
    state_file.write_text(json.dumps(state), encoding="utf8")
    with pytest.raises(ValueError, match="快照"):
        call("render_markdown", **render, append_material_ids=ids[::-1])
    state_file.write_bytes(original)
    Path(reordered["snapshot_attachments"][0]).write_bytes(b"tampered")
    with pytest.raises(ValueError, match="快照"):
        call("render_markdown", **render, no_attachments=True)


def test_raw_photos_discovery_at_approval_and_cli(tmp_path, synthetic_glyph_profile, capsys):
    profile = synthetic_glyph_profile
    root = Path(service.run_create_workspace("scan", profile_path=profile)["workspace_dir"])
    photos = root / "raw_photos"
    for flag, name in (("--no-append-to-pdf", "取消_签字.png"), ("--append-to-pdf", "camera.png")):
        assert main(["ingest", _image(tmp_path, name, "blue"), "--category", "raw_data",
                     "--workspace-dir", str(root), flag, "--profile", profile]) == 0
    _image(photos, "原始记录_图表.png", "green")
    _image(photos, "讲义_签字.png", "green")
    _image(photos, "unknown.png", "green")
    _image(photos, "删除_签字.png", "green")
    items = service.run_manage_materials("list", profile_path=profile)["materials"]
    assert [item["append_to_pdf"] for item in items] == [False, True, True]
    service.run_manage_materials("remove", item_id=items[-1]["id"], profile_path=profile)
    scanned = _image(photos, "原始记录_签字.png", "red")
    scope = dict(workspace_dir=str(root), profile_path=profile)
    service.run_analyze_experiment(**scope, spec={"title": "Synthetic test", "measurements": [
        {"symbol": "T", "unit": "s", "values": [0.1, 0.2], "resolution": 0.01},
    ]})
    md = service.run_generate_report_draft(**scope, include_sections_1_to_3=False)["md_path"]
    args = ["--profile", profile, "--paper", "blank_a4", "--json"]
    capsys.readouterr()
    assert main(["exp", "approve", "--report", md, *args]) == 0
    approved = json.loads(capsys.readouterr().out)["approval"]
    assert approved["context"]["attachments"] == [items[1]["path"], scanned]
    assert main(["exp", "approve", "--report", md, "--append", scanned, *args]) == 0
    assert json.loads(capsys.readouterr().out)["approval"]["context"]["attachments"] == [scanned]
    assert main(["render", md, "--no-gpu", "--no-qa", "--append", scanned, *args]) == 0
    assert json.loads(capsys.readouterr().out)["appended_files"] == [scanned]
    assert main(["render", md, "--no-gpu", "--no-qa", "--no-attachments", *args]) == 0
    assert json.loads(capsys.readouterr().out)["appended_pages"] == 0


def test_standalone_explicit_and_previous_receipt(tmp_path, synthetic_glyph_profile):
    md = tmp_path / "notes.md"
    md.write_text("Synthetic", encoding="utf8")
    raw = _image(tmp_path, "camera.png", "purple")
    opts = dict(profile_path=synthetic_glyph_profile, no_gpu=True, paper="blank_a4", qa_enabled=False)
    result = service.run_render_markdown(str(md), append_files=[raw], **opts)
    _assert_records(result["pdf_path"], result["body_pages"], [raw])
    service.run_render_markdown(str(md), no_attachments=True, **opts)
    again = service.run_export_output(result["pdf_path"], profile_path=synthetic_glyph_profile)
    _assert_records(again["exported_path"], result["body_pages"], [raw])


def test_ingest_discoverable_original_only_once(synthetic_glyph_profile):
    scope = dict(profile_path=synthetic_glyph_profile)
    root = Path(service.run_create_workspace("archive", **scope)["workspace_dir"])
    src = _image(root, "签字_原始记录.png", "orange")
    auto = service.run_manage_materials("list", **scope)["materials"][0]
    archived = service.run_ingest_image(src, category="raw_data", **scope)["material"]
    assert archived["id"] == auto["id"] and Path(src).is_file()
    assert service.run_manage_materials("list", **scope)["materials"] == [archived]
    service.run_manage_materials("toggle_append", item_id=auto["id"], append_to_pdf=False, **scope)
    service.run_ingest_image(archived["path"], category="raw_data", **scope)
    items = service.run_manage_materials("list", **scope)["materials"]
    assert len(items) == 1 and not items[0]["append_to_pdf"]
    service.run_manage_materials("remove", item_id=auto["id"], **scope)
    assert service.run_manage_materials("list", **scope)["materials"] == []
