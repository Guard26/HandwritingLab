import json
import shutil
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest
from PIL import Image, ImageDraw

from hwlab import glyph_library as gl
from hwlab.config import ProfileConfig
from hwlab.glyph.pool import GlyphPool
from hwlab.service import run_get_glyph_compare


def synthetic_library(profile):
    cfg = ProfileConfig.load(profile)
    directory = cfg.paths.chars_natural_dir
    chars = {}
    for i, ch in enumerate("入入人ω°:AaO0qg"):
        image = Image.new("L", (48, 48), 255)
        ImageDraw.Draw(image).line((4, 5+i, 36, 39), fill=0, width=3)
        image.save(directory / f"{i}.png")
        chars.setdefault(ch, []).append({"file": f"{i}.png", "source": "pen"})
    chars["未"] = [{"file": "0.png"}]
    chars["扫"] = [{"file": "0.png", "sheet": 1}]
    cfg.paths.natural_index_path.write_text(json.dumps({"chars": chars}), "utf8")
    (cfg.paths.dataset_dir / "patch_chars.json").write_text(json.dumps({"chars":["入"]}))
    cache = cfg.paths.glyph_cache_dir
    cache.mkdir(exist_ok=True)
    shutil.copyfile(directory / "2.png", cache / "other.png")
    (cache / "cache_index.json").write_text(json.dumps({"入":[{"file":"other.png"}]}))
    return cfg, gl.Library(cfg.paths.dataset_dir, cache)


def test_exchange_and_legacy_lock(tmp_path, synthetic_glyph_profile):
    cfg, lib = synthetic_library(synthetic_glyph_profile)
    files = {p:p.read_bytes() for p in lib.dataset.rglob("*") if p.is_file()}
    labels = "入人ω°:AaO0qg扫"
    target = tmp_path / "library.zip"
    manifest = lib.export(target, labels)
    assert len(manifest["samples"]) == len(labels) + 1
    assert manifest["samples"][-1]["source"] == "scan"
    assert set(row["source"] for row in manifest["samples"]) == {"pen","scan"}
    archive = tmp_path / "copy.zip"
    assert lib.export(archive, labels) == manifest
    with pytest.raises(FileExistsError):
        lib.export(target, labels)
    with pytest.raises(KeyError):
        lib.export(tmp_path / "unknown.zip", ["未"])
    row, data = gl.read(target, "入")
    assert data == (lib.directory/"1.png").read_bytes()
    assert row["id"] == manifest["locks"]["入"]
    assert data != gl.read(target, "人")[1]
    for label in labels:
        assert gl.read(target, label)[0]["text"] == label
    with pytest.raises(KeyError):
        gl.read(target, "缺")
    assert all(path.read_bytes() == content for path,content in files.items())
    with ZipFile(target) as z:
        assert str(tmp_path).encode() not in z.read("manifest.json")
    copied = tmp_path / "other"
    copied.mkdir()
    shutil.copy(gl.__file__, copied / "glyphs.py")
    shutil.move(archive, copied / "moved.zip")
    subprocess.run([sys.executable, "-S", "-c",
                    "from glyphs import read; assert read('moved.zip',chr(20837))[0]['id']=='"+row["id"]+"'"],
                   cwd=copied, check=True)
    cfg.model.hanzi_mode = "ai_only"
    pool = GlyphPool(cfg.paths, cfg.model)
    pool.get_glyph("入", 64)
    assert pool.last_glyph_meta["sample_id"] == row["id"]
    assert run_get_glyph_compare(["入:1"], synthetic_glyph_profile)["items"][0]["sample_id"] == row["id"]


def test_opt_in_and_broken_locks(tmp_path, synthetic_glyph_profile):
    _, lib = synthetic_library(synthetic_glyph_profile)
    data = lib.export(tmp_path/"all.zip", ["入", "未"], include_ai=True, include_unknown=True)
    assert [r["source"] for r in data["samples"]] == ["pen", "pen", "ai", "unknown"]
    data["locks"]["入"] = data["samples"][2]["id"]
    with ZipFile(tmp_path/"bad.zip", "x") as z:
        z.writestr("manifest.json", json.dumps(data))
    with pytest.raises(ValueError):
        gl.read(tmp_path/"bad.zip", "入")

def test_specific_lock_survives_patch_and_old_box(synthetic_glyph_profile):
    from hwlab.service import run_patch_chars
    cfg, lib = synthetic_library(synthetic_glyph_profile)
    first, last = [r for r, _, _ in lib.records("入")]
    patch = cfg.paths.dataset_dir / "patch_chars.json"
    patch.write_text(json.dumps({"chars":["入"],"locks":{"入":first["id"]}}))
    run_patch_chars("人", profile_path=synthetic_glyph_profile)
    pool = GlyphPool(cfg.paths, cfg.model)
    pool.get_glyph("入",48)
    assert pool.last_glyph_meta["sample_id"] == first["id"]
    item = run_get_glyph_compare(["入"],synthetic_glyph_profile,[last])["items"][0]
    assert item["sample_id"] == last["id"]
    with pytest.raises(ValueError, match="旧样本"):
        run_get_glyph_compare(["入"],synthetic_glyph_profile,[dict(last,sha256="0"*64)])

def test_studio_library_actions_and_no_overwrite(tmp_path, synthetic_glyph_profile):
    import base64
    from hwlab.api.mcp_server import dispatch_tool
    from hwlab.service import run_save_handwriting_char

    profile = synthetic_glyph_profile
    cfg, lib = synthetic_library(profile)
    def call(action, **args):
        return dispatch_tool("hwlab_app_library", {"profile":profile,"action":action, **args},
                             caller_source="studio_ui")

    with pytest.raises(PermissionError):
        dispatch_tool("hwlab_app_library", {"profile":profile, "action":"list"})
    rows = call("candidates", text="入")["items"]
    assert len(rows)==3 and rows[1]["locked"]
    call("lock", text="入", sample_id=rows[0]["id"])
    assert call("candidates", text="入")["items"][0]["locked"]
    with pytest.raises(ValueError):
        call("lock", text="入", sample_id=rows[2]["id"])
    call("undo",text="入")
    assert call("candidates",text="入")["items"][1]["locked"]
    original = lib.directory/"U03C9_v2.png"
    original.write_bytes(b"do not replace")
    ink=(lib.directory/"0.png").read_bytes()
    entry=run_save_handwriting_char("ω",base64.b64encode(ink).decode(),profile)
    assert original.read_bytes()==b"do not replace"
    call("lock",text="ω",sample_id=entry["id"])
    exported=call("export",labels=["ω","入"])
    path=tmp_path/"hand.zip"
    path.write_bytes(base64.b64decode(exported["archive"]))
    assert gl.read(path,"ω")[0]["id"]==entry["id"]
    assert gl.read(path,"入")[0]["id"]==rows[1]["id"]
    call("unlock",text="入")
    assert not any(row["locked"] for row in call("candidates",text="入")["items"])
