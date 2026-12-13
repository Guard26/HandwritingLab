"""FreeHand trial regressions. All documents, glyphs and approvals are synthetic."""
import base64
import io
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pymupdf
import pytest
from PIL import Image, ImageDraw

from hwlab import service, storage
from hwlab.api import mcp_server as mcp
from hwlab.cli import main
from hwlab.config import ProfileConfig
from hwlab.experiment import ExperimentWorkflow
from hwlab.experiment.report_builder import _parse_report_claims, generate_report_draft, validate_report
from hwlab.glyph.pool import GlyphPool


def rpc(method, **params):
    return mcp.handle_jsonrpc_message({"jsonrpc": "2.0", "id": 1, "method": method, "params": params})["result"]


def test_nonce_is_scoped_to_ui_and_only_upgrades_approval(monkeypatch):
    nonce = mcp._UI_SESSION_NONCE
    html = rpc("resources/read", uri=mcp.STUDIO_APP_URI)["contents"][0]["text"]
    assert re.findall(r'<meta name="hwlab-ui-nonce" content="([^"]+)">', html) == [nonce]
    assert nonce not in mcp.load_studio_html() and nonce not in str(rpc("tools/list"))

    def dispatch(name, args, caller_source):
        assert "_ui_nonce" not in args
        return {"source": caller_source}

    monkeypatch.setattr(mcp, "dispatch_tool", dispatch)
    for tool in ("hwlab_app_approve_report", "hwlab_exp_approve_report", "hwlab_app_state"):
        for token in (nonce, None, "fake", "无效", ["invalid"]):
            args = {"caller_source": "studio_ui"}
            if token is not None:
                args["_ui_nonce"] = token
            result = rpc("tools/call", name=tool, arguments=args)
            expected = "studio_ui" if token == nonce and tool.endswith("approve_report") else "mcp_agent"
            assert result["structuredContent"]["source"] == expected
            assert nonce not in str(result)


@pytest.mark.parametrize("error", [ValueError, FileNotFoundError, FileExistsError, PermissionError])
def test_mcp_domain_error_is_short(monkeypatch, error):
    def fail(*args, **kwargs):
        raise error("合成测试错误\nTraceback (most recent call last):\nprivate")

    monkeypatch.setattr(mcp, "dispatch_tool", fail)
    result = rpc("tools/call", name="hwlab_app_approve_report")
    assert result["isError"] and result["content"][0]["text"] == "操作失败：合成测试错误"


def test_mixed_patch_capture_latest_and_unlock(synthetic_glyph_profile):
    profile = synthetic_glyph_profile
    cfg = ProfileConfig.load(profile)
    chars = "YJ入b9θ°±:。"
    with pytest.raises(ValueError):
        service.run_patch_chars("\x00\t\u200b ", profile_path=profile)
    result = mcp.dispatch_tool("hwlab_app_patch_chars", {"chars": chars + "\t \x00J", "profile": profile})
    assert result["chars"] == list(chars)
    assert service.parse_repair_items([":", "::1"]) == [(":", 0), (":", 1)]
    for i in range(2):
        ink = Image.new("L", (60, 60), 255)
        ImageDraw.Draw(ink).line((10, 10, 35, 45), fill=0, width=3 + i)
        buf = io.BytesIO()
        ink.save(buf, format="PNG")
        for ch in chars:
            service.run_save_handwriting_char(ch, base64.b64encode(buf.getvalue()).decode(), profile)
    queue = mcp.dispatch_tool("hwlab_app_capture_queue", {"preset": "patch", "profile": profile})
    assert queue["chars"] == list(chars)
    pool = GlyphPool(cfg.paths, cfg.model)
    for ch in chars:
        pool.get_glyph(ch, 48)
        assert pool.last_glyph_meta["source"] == "natural"
        assert pool._build_candidates(ch) == [(cfg.paths.chars_natural_dir / f"U{ord(ch):04X}_v2.png", False)]
    assert service.run_patch_chars("YJ", False, profile)["chars"] == list(chars[2:])


def test_fallback_stroke_weight_and_preview_boxes(tmp_path, synthetic_glyph_profile):
    cfg = ProfileConfig.load(synthetic_glyph_profile)
    pool = GlyphPool(cfg.paths, cfg.model)
    masses = []
    for weight in (0.88, 1.18):
        pool.stroke_weight = weight
        masses.append(sum(int((255 - pool.get_glyph(c, 48)[0]).sum()) for c in "YJ"))
    assert masses[1] > masses[0] > 0
    md = tmp_path / "test.md"
    md.write_text("F-YJ1090 入", encoding="utf8")
    result = service.run_preview_markdown(str(md), profile_path=synthetic_glyph_profile)
    assert Path(result["pdf_path"]).parent == tmp_path / ".hwlab/render_cache/drafts"
    page = service.run_get_render_page(str(Path(result["preview_paths"][0]).parent), profile_path=synthetic_glyph_profile)
    assert set("YJ入") <= {b["ch"] for b in page["boxes"] if b["src"] == "fallback"}


def test_output_lock_reentrant_and_exclusive_across_processes(tmp_path):
    target = tmp_path / "output" / "report.pdf"
    code = """
import sys
from hwlab.storage import file_lock
try:
    with file_lock(sys.argv[1], timeout=0.2):
        print('ok')
except TimeoutError:
    print('busy')
"""
    def probe():
        return subprocess.check_output([sys.executable, "-c", code, str(target)], text=True).strip()

    with storage.file_lock(target):
        with storage.file_lock(target):
            assert storage._LOCK_DEPTH[str(target.resolve()).lower()] == 2
            assert not list(target.parent.iterdir())
        assert probe() == "busy"
    assert probe() == "ok"
    assert not list(target.parent.iterdir())


def test_draft_ends_before_attachment_note(tmp_path):
    md = tmp_path / "report.md"
    generate_report_draft({}, md, experiment_meta={"attachment_note": "SYNTHETIC NOTE", "questions": ["问题"]})
    text = md.read_text("utf8")
    assert "## 六、思考题" in text and "七、" not in text and "SYNTHETIC NOTE" not in text


@pytest.mark.parametrize("claim", [
    "Δθ = 71.5 ± 0.5°", r"\Delta\theta = 71.5^\circ",
    r"\Delta \theta = (71.5 \pm 0.5)^{\circ}", "Δθ=71.5deg",
])
def test_greek_assignments_and_degrees(tmp_path, synthetic_glyph_profile, claim):
    report, summary = tmp_path / "report.md", tmp_path / "analysis_summary.json"
    symbols = ["Δθ", "θ_1", "θ_2", "λ", "φ", "μ"]
    summary.write_text(json.dumps({"derived": [
        {"symbol": sym, "unit": "deg", "value": 71.5, "value_str": "71.5", "decimals": 1}
        for sym in symbols
    ]}))
    other = r"$\theta_1=71.5°，θ_2=71.5 deg，\lambda=71.5°，φ=71.5°，\mu=71.5°$"

    def check(line):
        report.write_text(f"$ {line} $\n{other}", encoding="utf8")
        return validate_report(report, summary, profile_path=synthetic_glyph_profile)

    assert _parse_report_claims(claim)["Δθ"][0]["unit"] in {"deg", "°"}
    result = check(claim)
    assert result["passed"], result["errors"]
    assert len(result["checks"]["summary_matched"]) == len(symbols)
    for invalid in ("XΔθ=71.5°", "Δθ=72.0 rad", "Δθ=71.5 m", "Δθ=11.5°"):
        assert not check(invalid)["passed"]


def test_open_approve_export_records_and_rescan(tmp_path, synthetic_glyph_profile, capsys):
    profile = synthetic_glyph_profile
    root = tmp_path / "trial"
    data = root / "Data"
    data.mkdir(parents=True)
    raw = data / "01_原始记录.png"
    pixels = np.random.default_rng(9).integers(0, 256, size=(120, 180, 3), dtype=np.uint8)
    Image.fromarray(pixels).save(raw)
    for name in ("签字讲义.pdf", "raw_data_PPT.pdf", "report_raw_data.png", "raw_record_plot.png",
                 "拟合曲线_原始记录.png", "unknown.png", "raw.pdf", "签字.pptx"):
        (data / name).write_bytes(b"not a record")
    with pymupdf.open() as doc:
        for i in range(2):
            doc.new_page().insert_text((52, 72), f"SYNTHETIC RECORD {i}")
        doc.save(root / "02_raw_record.pdf")

    def open_project():
        return service.run_manage_workspaces("open", directory=str(root), profile_path=profile)["active_workspace"]

    assert main(["workspace", "open", str(root), "--profile", profile]) == 0
    opened_id = capsys.readouterr().out.strip()
    ws = open_project()
    assert opened_id == ws["id"]
    scope = {"workspace_id": ws["id"], "profile_path": profile}
    assert [m["name"] for m in ws["materials"]] == [raw.name, "02_raw_record.pdf"]
    assert all(m["kind"] == "raw_data" and m["append_to_pdf"] for m in ws["materials"])
    assert open_project()["materials"] == ws["materials"]
    wf = ExperimentWorkflow.load_or_create(root / "experiment_state.json", spec={
        "title": "Synthetic approval test",
        "measurements": [{"symbol": "T", "unit": "s", "values": [0.50, 0.51], "resolution": 0.01}],
    })
    wf.run_analysis(out_json=root / "analysis_summary.json")
    md = root / "report.md"
    wf.build_draft(out_md=md, include_sections_1_to_3=False)
    args = dict(profile=profile, workspace_id=ws["id"], md_path=str(md), paper="blank_a4",
                expected_hash=service.run_read_markdown(str(md), **scope)["content_hash"])
    denied = rpc("tools/call", name="hwlab_app_approve_report", arguments=dict(args, _ui_nonce="fake"))
    assert denied["isError"] and "定稿指令" in denied["content"][0]["text"]
    config = json.loads(Path(profile).read_text("utf8"))
    config["render"] = {"strict_ui_approval": True}
    Path(profile).write_text(json.dumps(config), encoding="utf8")
    denied = rpc("tools/call", name="hwlab_exp_approve_report",
                 arguments=dict(args, _ui_nonce="fake", user_quote="合成测试审批"))
    assert denied["isError"] and "strict_ui_approval" in denied["content"][0]["text"]
    approved = rpc("tools/call", name="hwlab_app_approve_report", arguments=dict(args, _ui_nonce=mcp._UI_SESSION_NONCE))
    assert approved["structuredContent"]["approval"]["operation_source"] == "studio_ui"
    state = service.run_studio_state(**scope)
    assert [item["page_count"] for item in state["materials"]] == [1, 2]
    result = service.run_render_markdown(str(md), paper="blank_a4", no_gpu=True, qa_enabled=True, **scope)
    cache = root / ".hwlab/render_cache"
    assert Path(result["pdf_path"]).parent == cache and Path(result["preview_paths"][0]).parent.parent == cache
    assert list(cache.glob("*_qa")) and not list((root / "output").glob("*.pdf"))
    exported = mcp.dispatch_tool("hwlab_app_export", {"workspace_id": ws["id"], "profile": profile})
    assert exported["appended_pages"] == 3
    assert Path(exported["exported_path"]).parent == root / "output"
    with pymupdf.open(exported["exported_path"]) as pdf:
        assert len(pdf) == exported["body_pages"] + 3
        assert "SYNTHETIC RECORD 1" in pdf[-1].get_text()
        image = pymupdf.Pixmap(pdf, pdf[-3].get_images()[0][0])
        assert image.samples == pixels.tobytes()
    assert not list(root.rglob("*.lock"))
    capsys.readouterr()
    assert main(["export", "--profile", profile, "--workspace-id", ws["id"], "--no-attachments", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["appended_pages"] == 0
    with pytest.raises(ValueError, match="顺序"):
        service.run_export_output(append_material_ids=[ws["materials"][1]["id"]], **scope)
    service.run_manage_materials("toggle_append", item_id=ws["materials"][0]["id"], **scope)
    with pytest.raises(ValueError):
        service.run_export_output(append_material_ids=[], **scope)
    service.run_manage_materials("remove", item_id=ws["materials"][1]["id"], **scope)
    Image.fromarray(pixels).save(data / "03_签字.png")
    items = service.run_manage_materials("list", **scope)["materials"]
    assert [(m["name"], m["append_to_pdf"]) for m in items] == [(raw.name, False), ("03_签字.png", True)]
    assert open_project()["materials"] == items


def test_standalone_ordered_lossless_export_and_explicit_path(tmp_path, synthetic_glyph_profile):
    profile = synthetic_glyph_profile
    md = tmp_path / "standalone.md"
    md.write_text("Synthetic standalone", encoding="utf8")
    paths = [tmp_path / f"raw_data_{i}.png" for i in range(2)]
    samples = np.random.default_rng(19).integers(0, 256, (2, 100, 120, 3), dtype=np.uint8)
    for p, pixels in zip(paths, samples):
        Image.fromarray(pixels).save(p)
    items = service.run_manage_materials("add_paths", paths=[str(p) for p in paths],
                                         md_path=str(md), profile_path=profile)["materials"]
    service.run_manage_materials("reorder", ordered_ids=[m["id"] for m in reversed(items)],
                                 md_path=str(md), profile_path=profile)
    opts = dict(profile_path=profile, no_gpu=True, no_preview=True, qa_enabled=False)
    for _ in range(2):
        result = service.run_render_markdown(str(md), **opts)
        assert Path(result["pdf_path"]).parent == tmp_path / ".hwlab/render_cache"
    assert not list((tmp_path / "output").glob("*.pdf"))
    final = service.run_export_output(profile_path=profile, max_pdf_mb=0.01)
    assert final["appended_files"] == [str(p) for p in reversed(paths)]
    assert final["compression_warning"]
    with pymupdf.open(final["exported_path"]) as doc:
        for i, sample in enumerate(samples):
            xref = doc[-1 - i].get_images()[0][0]
            assert pymupdf.Pixmap(doc, xref).samples == sample.tobytes()
    explicit = tmp_path / "explicit.pdf"
    assert Path(service.run_render_markdown(str(md), output_pdf=str(explicit), **opts)["pdf_path"]) == explicit
    assert service.run_export_output(profile_path=profile, append_material_ids=[])["appended_pages"] == 0
