import json
from pathlib import Path

import numpy as np
import pytest

from hwlab.assets import migrate_home
from hwlab.config import ProfileConfig
from hwlab.experiment import ExperimentWorkflow
from hwlab.render.effects import draw_hand_hline, draw_hand_sqrt_hook
from hwlab.glyph.normalizer import normalize_glyph_metrics


def test_home_custom_dataset_and_incomplete_copy(tmp_path):
    from PIL import Image
    src = tmp_path / "local"
    target = tmp_path / "new"
    glyphs = src / "my_dataset" / "chars_natural"
    glyphs.mkdir(parents=True)
    (src / "profile.yaml").write_text("paths: {dataset_dir: local/my_dataset}")
    (glyphs / "natural_index.json").write_text(json.dumps({"chars": {"入": [{"file": "z.png"}]}}))
    with pytest.raises(ValueError):
        migrate_home(src, target)
    assert not target.exists()
    Image.new("L", (20, 20)).save(glyphs / "z.png")
    assert migrate_home(src, target)["verified"] == 3


def test_home_copy_and_rollback(tmp_path, monkeypatch):
    old = tmp_path / "local"
    old.mkdir()
    (old / "profile.yaml").write_text("paths: {dataset_dir: local/dataset}")
    (old / "dataset").mkdir()
    (old / "dataset/example").write_bytes(b"example")
    target = tmp_path / "new"
    assert migrate_home(old, target)["verified"] == 2
    monkeypatch.setenv("HWLAB_HOME", str(target))
    assert ProfileConfig.load(project_root=tmp_path).paths.dataset_dir == target / "dataset"
    with pytest.raises(FileExistsError):
        migrate_home(old, target)
    monkeypatch.delenv("HWLAB_HOME")
    assert ProfileConfig.load(project_root=tmp_path).paths.dataset_dir == old / "dataset"
    assert (old / "dataset/example").read_bytes() == b"example"


@pytest.mark.parametrize("name", ["input.json", "calculate.py", "environment.json", "results.json"])
def test_package_approval_dependencies(tmp_path, name, synthetic_glyph_profile):
    wf = ExperimentWorkflow.load_or_create(tmp_path / "experiment_state.json", spec={
        "title": "Synthetic", "measurements": [{"symbol": "T", "unit": "s", "values": [1, 2], "resolution": 0.1}]
    })
    wf.run_analysis()
    package = tmp_path / "calc"
    package.mkdir()
    (package / "input.json").write_text(json.dumps(wf.spec))
    (package / "environment.json").write_text('{"python":"3.12"}')
    (package / "calculate.py").write_text("raise RuntimeError('never execute')")
    (package / "results.json").write_text('{"external": 1.5}')
    wf.import_results("calc")
    draft = wf.build_draft(include_sections_1_to_3=False)
    assert "external = 1.5" in Path(draft["md_path"]).read_text("utf8")
    report = Path(draft["md_path"])
    original = report.read_text("utf8")
    for altered in (original.rstrip() + "9", original + original):
        report.write_text(altered, "utf8")
        with pytest.raises(ValueError, match="自定义结果"):
            wf.run_validate(profile_path=synthetic_glyph_profile)
    report.write_text(original, "utf8")
    wf.run_validate(profile_path=synthetic_glyph_profile)
    wf.approve_report(operation_source="studio_ui", decision_basis="synthetic test")
    assert wf.snapshot()["approval_valid"]
    (package / name).write_text("changed")
    wf = ExperimentWorkflow.load_or_create(wf.state_path)
    assert not wf.snapshot()["approval_valid"]
    with pytest.raises(ValueError):
        wf.assert_ready_for_render(require_approval=True)


@pytest.mark.parametrize("em", [34, 48, 68])
def test_math_strokes_and_thin_digit(em):
    canvas = np.full((120, 220, 3), 255, np.uint8)
    width = 3.75 * (em / 68) ** 0.35
    draw_hand_hline(canvas, 50, 200, 20, width)
    draw_hand_sqrt_hook(canvas, 10, 18, 40, em, width)
    ink = (255 - canvas[:, 65:185, 0].astype(float)) / 233
    assert abs(ink.sum(axis=0).mean() - width) < 0.65
    assert np.all(ink.max(axis=0) > 0.6)
    assert np.all(canvas[22:15+em, :52, 0].min(axis=1) < 160)
    raw = np.full((90, 40), 255, np.uint8)
    raw[5:85, 19:22] = 0
    digit = normalize_glyph_metrics(raw, "1", em, 80)[0]
    assert digit.shape[0] > 10 and np.all(digit[2:-2].min(axis=1) < 160)
