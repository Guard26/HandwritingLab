from pathlib import Path
import json
import socket
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, ProxyHandler, build_opener

import pytest
import pymupdf
import uvicorn

from hwlab.api.mcp_server import TOOLS_SCHEMA, dispatch_tool
from hwlab.api.studio_server import create_studio_app
from hwlab.service import (
    run_analyze_experiment,
    run_create_workspace,
    run_export_output,
    run_generate_report_draft,
    run_plot_experiment,
    run_manage_materials,
    run_render_markdown,
    run_studio_state,
)


@pytest.fixture
def studio_http(synthetic_glyph_profile, request):
    app = create_studio_app(profile_path=synthetic_glyph_profile, session_token="synthetic-local",
                            lan_token="synthetic-lan", lan_scope=getattr(request, "param", "capture"))
    server = uvicorn.Server(uvicorn.Config(app, log_level="error", lifespan="off"))
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        base = f"http://127.0.0.1:{listener.getsockname()[1]}"
        thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        try:
            for _ in range(50):
                if server.started:
                    break
                time.sleep(0.02)
            assert server.started
            opener = build_opener(ProxyHandler({}))

            def post(path, body, token="synthetic-local"):
                return opener.open(Request(
                    base + path, json.dumps(body).encode(),
                    {"Content-Type": "application/json", "X-HWLAB-Token": token},
                ), timeout=10)

            yield post
        finally:
            server.should_exit = True
            thread.join(5)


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
    handout = tmp_path / "lecture.pdf"
    handout.write_bytes(raw.read_bytes())
    run_manage_materials(action="add_paths", kind="handout", paths=[str(handout)], profile_path=profile)
    with pytest.raises(PermissionError):
        run_export_output(src_pdf=first_body, append_files=[str(handout)], profile_path=profile)
    second_body = run_render_markdown(input_md=str(second), **render)["pdf_path"]
    assert run_export_output(src_pdf=first_body, profile_path=profile)["appended_pages"] == 1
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


def test_inline_summaries_keep_their_experiment_scope(synthetic_glyph_profile):
    profile = synthetic_glyph_profile

    def generate(value):
        summary = run_analyze_experiment(spec={
            "title": "同名实验", "measurements": [
                {"symbol": "T", "unit": "s", "values": [value], "resolution": 0.01},
            ],
        }, profile_path=profile)
        summary_file = Path(summary["summary_path"])
        serialized = {key: value for key, value in summary.items() if key != "summary_path"}
        draft = run_generate_report_draft(summary=serialized, profile_path=profile)
        plots = run_plot_experiment(summary=summary, profile_path=profile)
        return [summary_file, Path(draft["md_path"]), Path(plots["figures"][0]["path"])]

    first = generate(0.55)
    contents = [item.read_bytes() for item in first]
    second = generate(0.66)
    assert set(first).isdisjoint(second)
    assert [item.read_bytes() for item in first] == contents


def test_studio_can_approve_standalone_experiment_and_export_its_snapshot(tmp_path, synthetic_glyph_profile, studio_http):
    profile = synthetic_glyph_profile
    directory = tmp_path / "standalone"
    directory.mkdir()
    raw = directory / "raw.pdf"
    with pymupdf.open() as doc:
        doc.new_page().insert_text((72, 72), "STANDALONE FROZEN ATTACHMENT")
        doc.save(raw)
    run_analyze_experiment(spec={"title": "Synthetic Lab", "measurements": [
        {"symbol": "T", "unit": "s", "values": [0.50, 0.51], "resolution": 0.01},
    ]}, workspace_dir=str(directory), profile_path=profile)
    draft = run_generate_report_draft(workspace_dir=str(directory), profile_path=profile, include_sections_1_to_3=False)
    md = draft["md_path"]
    material = run_manage_materials(action="add_paths", kind="raw_data", md_path=md, paths=[str(raw)],
                                    profile_path=profile)["materials"][0]
    assert run_studio_state(md_path=md, profile_path=profile)["workflow_status"]["approval_valid"] is False
    with studio_http("/api/tool/hwlab_app_approve_report", {"md_path": md, "paper": "blank_a4"}) as response:
        approval = json.load(response)["result"]
    assert approval["approval"]["snapshot_attachments"]
    rendered = run_render_markdown(input_md=md, profile_path=profile, paper="blank_a4", no_gpu=True, qa_enabled=False)
    payload = {
        "expected_preview_dir": str(Path(rendered["preview_paths"][0]).parent),
        "append_material_ids": [material["id"]],
    }
    with studio_http("/api/export/pdf", payload) as response:
        with pymupdf.open(stream=response.read(), filetype="pdf") as report:
            assert "STANDALONE FROZEN ATTACHMENT" in report[-1].get_text()
            assert int(response.headers["X-HWLAB-Total-Pages"]) == len(report)
            assert response.headers["X-HWLAB-Attachment-Pages"] == "1"
    with pytest.raises(HTTPError) as denied:
        studio_http("/api/export/pdf", payload, token="synthetic-lan")
    assert denied.value.code == 403
    run_manage_materials(action="remove", item_id=material["id"], md_path=md, profile_path=profile)
    assert not run_studio_state(md_path=md, profile_path=profile)["workflow_status"]["approval_valid"]
    with pytest.raises(ValueError):
        run_export_output(src_pdf=rendered["pdf_path"], profile_path=profile)


def test_render_destination_cannot_replace_an_existing_original(tmp_path, synthetic_glyph_profile):
    source = tmp_path / "report.md"
    source.write_text("# Render target regression", encoding="utf-8")
    original = tmp_path / "original.pdf"
    with pymupdf.open() as doc:
        doc.new_page().insert_text((72, 72), "PROTECTED RECORD")
        doc.save(original)
    before = original.read_bytes()
    with pytest.raises((ValueError, FileExistsError)):
        run_render_markdown(input_md=str(source), output_pdf=str(original), profile_path=synthetic_glyph_profile,
                            no_gpu=True, qa_enabled=False, no_preview=True)
    assert original.read_bytes() == before


def test_open_and_version_project_headers(tmp_path, synthetic_glyph_profile):
    def call(action, **kw):
        return dispatch_tool("hwlab_app_workspaces", dict(profile=synthetic_glyph_profile, action=action, **kw))

    a, b = [tmp_path / name / "same" for name in ("one", "two")]
    for path in (a, b):
        path.mkdir(parents=True)
        (path / "report.md").write_text("# synthetic")
    wid = call("open", directory=str(a))["active_workspace_id"]
    assert (a / ".hwlab/project.json").is_file()
    draft = dict(workspace_id=wid, expected_revision=0, header={"title": "first"})
    call("save_header", **draft)
    with pytest.raises(ValueError):
        call("save_header", **draft)
    assert call("open", directory=str(b))["active_workspace_id"] != wid
    assert call("open", directory=str(a))["active_workspace_id"] == wid
    state = run_studio_state(profile_path=synthetic_glyph_profile)
    assert state["session"]["last_header"]["title"] == "first"
    assert Path(state["session"]["active_md"]).parent == a
    (a / ".hwlab/project.json").write_text(json.dumps({"project_id": "a" * 32}))
    with pytest.raises(ValueError):
        call("open", directory=str(a))
    with pytest.raises(ValueError):
        run_studio_state(profile_path=synthetic_glyph_profile)
    call("open", directory=str(b))
    with pytest.raises(ValueError):
        call("switch", workspace_id=wid)


@pytest.fixture
def header_project(tmp_path, synthetic_glyph_profile):
    """Synthetic approval tests only, with a registered directory and no student data."""
    root = tmp_path / "header-test"
    root.mkdir()
    profile = synthetic_glyph_profile
    wid = dispatch_tool("hwlab_app_workspaces", {
        "profile": profile, "action": "open", "directory": str(root),
    })["active_workspace_id"]
    run_analyze_experiment(spec={"title": "Synthetic Lab", "measurements": [
        {"symbol": "T", "unit": "s", "values": [0.50, 0.51], "resolution": 0.01},
    ]}, workspace_dir=str(root), profile_path=profile)
    draft = run_generate_report_draft(workspace_dir=str(root), profile_path=profile, include_sections_1_to_3=False)
    return dict(profile=profile, workspace_id=wid, md_path=draft["md_path"], paper="blank_a4")


def test_approval_header_roundtrip(header_project, studio_http):
    from hwlab.cli import build_parser

    args = header_project
    profile = args["profile"]
    dispatch_tool("hwlab_app_workspaces", {
        "profile": profile, "workspace_id": args["workspace_id"], "action": "save_header",
        "header": {"title": "H1", "name": "Synthetic"}, "expected_revision": 0,
    })
    endpoint = "/api/tool/hwlab_app_approve_report"
    with pytest.raises(HTTPError) as conflict:
        studio_http(endpoint, dict(args, expected_header_revision=0, header={"title": "old"}))
    assert conflict.value.code == 400 and "表头" in json.load(conflict.value)["detail"]
    with pytest.raises(HTTPError):
        studio_http(endpoint, dict(args, expected_header_revision=1, header={"title": "bad"}, expected_hash="bad"))
    assert run_studio_state(profile_path=profile)["session"]["header_revision"] == 1

    dispatch_tool("hwlab_exp_approve_report", dict(args, header={"title": "H2"}, user_quote="合成回归测试批准"))
    state = run_studio_state(profile_path=profile)
    assert state["workflow_status"]["approval_valid"]
    assert state["session"]["header_revision"] == 2
    assert state["session"]["last_header"] == {"title": "H2", "name": "Synthetic"}
    rendered = run_render_markdown(input_md=args["md_path"], profile_path=profile, paper="blank_a4",
                                   no_gpu=True, qa_enabled=False, no_preview=True)
    assert rendered["header"]["title"] == "H2"
    assert Path(run_export_output(workspace_id=args["workspace_id"], profile_path=profile)["exported_path"]).is_file()
    cli = build_parser().parse_args(["exp", "approve", "--profile", profile, "--report", args["md_path"],
                                     "--paper", "blank_a4", "--header", "title=H3"])
    assert cli.func(cli) == 0
    state = run_studio_state(profile_path=profile)
    assert state["workflow_status"]["approval_valid"]
    assert state["session"]["last_header"]["title"] == "H3"
    assert state["session"]["header_revision"] == 3
    with studio_http(endpoint, dict(args, expected_header_revision=3, header={"title": "H4"})) as response:
        assert json.load(response)["result"]["approval_valid"]
    state = run_studio_state(profile_path=profile)
    assert state["workflow_status"]["approval_valid"]
    assert state["session"]["header_revision"] == 4
    assert state["session"]["last_header"]["title"] == "H4"
    dispatch_tool("hwlab_app_workspaces", {
        "profile": profile, "workspace_id": args["workspace_id"], "action": "save_header",
        "header": {"title": "H5", "name": "Synthetic"}, "expected_revision": 4,
    })
    # A stale client cannot restore the approved header via a render-only override.
    with pytest.raises(ValueError, match="审核"):
        run_render_markdown(input_md=args["md_path"], profile_path=profile, paper="blank_a4",
                            header_overrides={"title": "H4"}, no_gpu=True, qa_enabled=False)


def test_default_header_change_blocks_export_without_draft(header_project):
    args = header_project
    profile = Path(args["profile"])
    dispatch_tool("hwlab_exp_approve_report", dict(args, user_quote="合成回归测试批准"))
    run_render_markdown(input_md=args["md_path"], profile_path=str(profile), paper="blank_a4",
                        no_gpu=True, qa_enabled=False, no_preview=True)
    config = json.loads(profile.read_text("utf8"))
    config["default_header"] = {"title": "new default"}
    profile.write_text(json.dumps(config), encoding="utf8")
    state = run_studio_state(profile_path=str(profile))
    assert not state["workflow_status"]["approval_valid"]
    assert state["session"]["last_header"]["title"] == "new default"
    with pytest.raises(ValueError, match="审核"):
        run_export_output(workspace_id=args["workspace_id"], profile_path=str(profile))


@pytest.mark.parametrize("studio_http", ["full"], indirect=True)
@pytest.mark.parametrize("action", ["choose_dir", " ChOoSe_DiR "])
def test_choose_dir_local_only(studio_http, monkeypatch, action):
    import subprocess
    import sys

    endpoint = "/api/tool/hwlab_app_workspaces"
    body = {"action": action}
    calls = []

    def picker(cmd, **kwargs):
        assert cmd[0] == sys.executable and "-c" in cmd
        assert kwargs["timeout"] == 120 and kwargs["check"]
        calls.append(cmd)
        if len(calls) == 1:
            raise subprocess.TimeoutExpired(cmd, 120)
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps("D:/合成 测试").encode())

    monkeypatch.setattr(subprocess, "run", picker)
    with pytest.raises(HTTPError) as denied:
        studio_http(endpoint, body, token="synthetic-lan")
    assert denied.value.code == 403 and not calls
    with pytest.raises(HTTPError) as timeout:
        studio_http(endpoint, body)
    assert "超时" in json.load(timeout.value)["detail"]
    with studio_http(endpoint, body) as response:
        assert json.load(response)["result"]["directory"] == "D:/合成 测试"
    assert len(calls) == 2


def test_moved_project_recovery(tmp_path, synthetic_glyph_profile, studio_http):
    endpoint = "/api/tool/hwlab_app_workspaces"
    a, b = tmp_path / "first", tmp_path / "second"
    a.mkdir()
    b.mkdir()
    with studio_http(endpoint, dict(action="open", directory=str(b))) as response:
        other = json.load(response)["result"]["active_workspace_id"]
    studio_http(endpoint, dict(action="open", directory=str(a))).close()
    moved = a.rename(tmp_path / "moved")
    with pytest.raises(HTTPError) as missing:
        studio_http("/api/tool/hwlab_app_state", {})
    assert missing.value.code == 400
    with studio_http(endpoint, dict(action="list")) as response:
        assert other in {ws["id"] for ws in json.load(response)["result"]["workspaces"]}
    studio_http(endpoint, dict(action="switch", workspace_id=other)).close()
    assert run_studio_state(profile_path=synthetic_glyph_profile)["active_workspace_id"] == other
    studio_http(endpoint, dict(action="open", directory=str(moved))).close()
    assert Path(run_studio_state(profile_path=synthetic_glyph_profile)["active_workspace"]["workspace_dir"]) == moved
    assert not a.exists()


def test_patch_persists_across_pool_restart(synthetic_glyph_profile):
    from hwlab.config import ProfileConfig
    from hwlab.glyph.pool import GlyphPool

    profile = ProfileConfig.load(synthetic_glyph_profile)
    profile.model.hanzi_mode = "ai_only"
    path = profile.paths.natural_index_path
    data = json.loads(path.read_text("utf8"))
    data["chars"]["入"] = data["chars"]["实"]
    path.write_text(json.dumps(data))
    args = dict(profile=synthetic_glyph_profile, chars="入入")
    dispatch_tool("hwlab_app_patch_chars", args)
    queue = dispatch_tool("hwlab_app_capture_queue", dict(profile=synthetic_glyph_profile, preset="patch"))
    assert queue["chars"] == ["入"]
    pool = GlyphPool(profile.paths, profile.model)
    assert not pool.compute_variant_tasks("入入")[1]
    pool.ai_cache["入"] = [{"file": "unused.png"}]
    pool.get_glyph("入", 48, advance_variant=True)
    assert pool.last_glyph_meta["source"] == "natural"
    dispatch_tool("hwlab_app_patch_chars", dict(args, locked=False))
    assert GlyphPool(profile.paths, profile.model).compute_variant_tasks("入")[1]


def test_registered_draft_preview_isolated_from_approval(studio_http, synthetic_glyph_profile):
    profile = synthetic_glyph_profile
    ws = run_create_workspace("合成草稿", profile_path=profile)
    root = Path(ws["workspace_dir"])
    md = root / "draft.md"
    md.write_text("实测 + 1\n\n" * 42, encoding="utf8")
    args = {"workspace_id": ws["workspace_id"], "input_md": str(md), "no_gpu": True}
    with studio_http("/api/tool/hwlab_preview_markdown", args) as response:
        draft = json.load(response)["result"]
    pages = Path(draft["preview_paths"][0]).parent
    assert draft["is_draft_preview"] and pages.is_relative_to(root)
    assert Path(draft["pdf_path"]).stem.endswith("_draft_preview")
    assert draft["pages"] >= 2
    with studio_http("/api/tool/hwlab_app_page", {
        "workspace_id": ws["workspace_id"], "preview_dir": str(pages), "page_num": 2,
    }) as response:
        page = json.load(response)["result"]
    assert page["page_num"] == 2 and page["total_pages"] == draft["pages"]
    assert page["fallback_hanzi"] and page["fallback_symbols"] and page["boxes"]
    assert not (root / "experiment_state.json").exists()
    session = run_studio_state(profile_path=profile)["session"]
    assert not session["last_pdf"] and not session["last_preview_dir"]
    with pytest.raises(ValueError, match="状态文件"):
        dispatch_tool("hwlab_render_markdown", {**args, "profile": profile})
    with pytest.raises(ValueError, match="草稿预览"):
        dispatch_tool("hwlab_app_export", {
            "workspace_id": ws["workspace_id"], "profile": profile, "src_pdf": draft["pdf_path"],
        })

    other = run_create_workspace("另一合成实验", profile_path=profile)
    with pytest.raises(PermissionError):
        dispatch_tool("hwlab_preview_markdown", {**args, "profile": profile, "workspace_id": other["workspace_id"]})
    with pytest.raises(PermissionError):
        dispatch_tool("hwlab_app_page", {
            "workspace_id": other["workspace_id"], "profile": profile, "preview_dir": str(pages),
        })


@pytest.mark.parametrize("data", [{}, {"chars": None}])
def test_patch_chars_missing_list(synthetic_glyph_profile, data):
    from hwlab.config import ProfileConfig
    from hwlab.glyph.pool import GlyphPool
    from hwlab.service import run_get_capture_queue, run_patch_chars

    profile = ProfileConfig.load(synthetic_glyph_profile)
    (profile.paths.dataset_dir / "patch_chars.json").write_text(json.dumps(data), encoding="utf8")
    assert not GlyphPool(profile.paths, profile.model).locked_chars
    assert run_get_capture_queue("patch", profile_path=synthetic_glyph_profile)["chars"] == []
    assert run_patch_chars("实实", profile_path=synthetic_glyph_profile)["chars"] == ["实"]
    assert GlyphPool(profile.paths, profile.model).locked_chars == {"实"}


def test_draft_keeps_approved_render_receipt(header_project):
    args = header_project
    profile = args["profile"]
    dispatch_tool("hwlab_exp_approve_report", dict(args, user_quote="合成回归测试批准"))
    params = {
        "profile": profile, "workspace_id": args["workspace_id"], "paper": "blank_a4",
        "input_md": args["md_path"], "no_gpu": True,
    }
    formal = dispatch_tool("hwlab_render_markdown", dict(params, qa_enabled=False))
    before = run_studio_state(profile_path=profile)
    draft = dispatch_tool("hwlab_preview_markdown", params)
    after = run_studio_state(profile_path=profile)
    assert draft["pdf_path"] != formal["pdf_path"] == after["session"]["last_pdf"]
    assert after["session"]["last_preview_dir"] == before["session"]["last_preview_dir"]
    assert after["workflow_status"]["approval_valid"]
    assert after["workflow_status"]["approval_hash"] == before["workflow_status"]["approval_hash"]
    with pytest.raises(ValueError, match="预览已更新"):
        dispatch_tool("hwlab_app_export", {
            "profile": profile, "workspace_id": args["workspace_id"],
            "expected_preview_dir": str(Path(draft["preview_paths"][0]).parent),
        })


def test_studio_preview_and_export_schema():
    props = {tool["name"]: tool["inputSchema"]["properties"] for tool in TOOLS_SCHEMA}
    assert props["hwlab_app_export"]["expected_preview_dir"] == {"type": "string"}
    assert props["hwlab_preview_markdown"]["workspace_id"] == {"type": "string"}
