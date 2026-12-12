import json

import pytest
from PIL import Image, ImageDraw


@pytest.fixture
def synthetic_glyph_profile(tmp_path):
    dataset = tmp_path / "dataset"
    glyphs = dataset / "chars_natural"
    glyphs.mkdir(parents=True)
    image = Image.new("L", (48, 48), 255)
    ImageDraw.Draw(image).line([(10, 12), (32, 12), (17, 36)], fill=0, width=3)
    image.save(glyphs / "synthetic.png")
    (glyphs / "natural_index.json").write_text(
        json.dumps({"chars": {"实": [{"file": "synthetic.png"}]}, "compounds": {}}),
        encoding="utf-8",
    )
    profile = tmp_path / "profile.yaml"
    profile.write_text(json.dumps({"paths": {
        "dataset_dir": str(dataset),
        "glyph_cache_dir": str(tmp_path / "cache"),
        "output_dir": str(tmp_path / "output"),
    }}), encoding="utf-8")
    return str(profile)
