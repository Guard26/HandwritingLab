import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import pymupdf
import pytest

from hwlab.config import PaperConfig, ProfileConfig
from hwlab.glyph.pool import GlyphPool
from hwlab.render.engine import HandwrittenReportEngine
from hwlab.render.pdf_export import A4_LANDSCAPE, A4_PORTRAIT, _is_a4, write_image_pdf
from hwlab.service import _append_attachments_to_pdf, run_export_output, run_preview_markdown


def _assert_a4(page, expected=A4_PORTRAIT):
    assert (page.rect.width, page.rect.height) == pytest.approx(expected, abs=0.02)


def test_export_cannot_replace_original_or_existing_file(tmp_path, profile):
    body, original = (tmp_path / name for name in ("body.pdf", "raw.pdf"))
    for path in (body, original):
        with pymupdf.open() as doc:
            doc.new_page()
            doc.save(path)
    original_bytes = original.read_bytes()
    args = dict(src_pdf=str(body), target_dir=str(tmp_path), append_files=[str(original)], profile_path=profile)
    with pytest.raises((ValueError, FileExistsError)):
        run_export_output(**args, filename=original.name)
    assert original.read_bytes() == original_bytes
    with pytest.raises((ValueError, FileExistsError)):
        run_export_output(**args, filename=body.name)
    first = run_export_output(**args)
    second = run_export_output(**args)
    assert first["exported_path"] != second["exported_path"]
    assert original.read_bytes() == original_bytes
    assert all(result["total_pages"] == 2 for result in (first, second))


def test_export_reports_ordered_page_ranges_and_refuses_missing_attachments(tmp_path, profile, capsys):
    from hwlab.api.mcp_server import dispatch_tool
    from hwlab.cli import main

    body, first, second = (tmp_path / name for name in ("body.pdf", "first.pdf", "second.pdf"))
    for path, count in ((body, 1), (first, 2), (second, 1)):
        with pymupdf.open() as doc:
            for index in range(count):
                doc.new_page().insert_text((72, 72), f"{path.stem}:{index + 1}")
            doc.save(path)
    args = dict(src_pdf=str(body), append_files=[str(second), str(first)], profile_path=profile)
    first.rename(tmp_path / "moved.pdf")
    target = tmp_path / "final.pdf"
    with pytest.raises(FileNotFoundError, match="first.pdf"):
        run_export_output(**args, filename=target.name, target_dir=str(tmp_path))
    assert not target.exists()
    (tmp_path / "moved.pdf").rename(first)
    result = run_export_output(**args, filename=target.name, target_dir=str(tmp_path))
    assert [(entry["name"], entry["first_page"], entry["last_page"]) for entry in result["attachment_pages"]] == [
        ("second.pdf", 2, 2), ("first.pdf", 3, 4),
    ]
    with pymupdf.open(result["exported_path"]) as pdf:
        assert [page.get_text().strip() for page in pdf] == ["body:1", "second:1", "first:1", "first:2"]
        assert result["total_pages"] == len(pdf)
    mcp = dispatch_tool("hwlab_app_export", {
        "src_pdf": str(body), "append_files": [str(second), str(first)],
        "target_dir": str(tmp_path), "filename": "mcp.pdf", "profile": profile,
    })
    assert mcp["attachment_pages"] == result["attachment_pages"]
    assert main(["export", "--pdf", str(body), "--profile", profile, "--target-dir", str(tmp_path),
                 "--filename", "cli.pdf", "--append", str(second), "--append", str(first), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["attachment_pages"] == result["attachment_pages"]


@pytest.fixture
def profile(tmp_path):
    paths = {key: str(tmp_path / key) for key in (
        "templates_dir", "filled_sheets_dir", "dataset_dir", "glyph_cache_dir",
        "personal_ckpt_dir", "output_dir",
    )}
    glyphs = Path(paths["dataset_dir"]) / "chars_natural"
    glyphs.mkdir(parents=True)
    (glyphs / "natural_index.json").write_text('{"chars": {}, "compounds": {}}', encoding="utf-8")
    path = tmp_path / "profile.yaml"
    path.write_text(json.dumps({"paths": paths, "render": {"max_pdf_mb": 0.75}}), encoding="utf-8")
    return str(path)


@pytest.mark.parametrize(("paper_name", "pixels"), [("nju_physics", (2052, 3000)), ("blank_a4", (2052, 2902))])
def test_render_a4_preserves_canvas(tmp_path, profile, paper_name, pixels):
    config = ProfileConfig.load(profile)
    paper = PaperConfig.load(paper_name, config.project_root)
    engine = HandwrittenReportEngine(GlyphPool(config.paths, config.model), paper)
    engine.add_paragraph("Test 123")
    original_boxes = json.loads(json.dumps(engine.page_boxes))
    assert original_boxes[0]

    output = tmp_path / "body.pdf"
    preview = tmp_path / "preview"
    result = engine.save(output, preview_dir=preview, dpi=180, max_pdf_mb=0)

    assert result["compressed"] is False and result["max_pdf_mb"] == 0
    with pymupdf.open(output) as pdf:
        assert len(pdf) == len(engine.pages)
        for page in pdf:
            _assert_a4(page)
            image, = page.get_image_info()
            bounds = pymupdf.Rect(image["bbox"])
            assert bounds.width / bounds.height == pytest.approx(pixels[0] / pixels[1], rel=1e-6)
            assert (bounds.x0 + bounds.x1) / 2 == pytest.approx(page.rect.width / 2, abs=0.01)
            assert (bounds.y0 + bounds.y1) / 2 == pytest.approx(page.rect.height / 2, abs=0.01)
            assert (image["width"], image["height"]) == pixels
    with Image.open(preview / "page_01.png") as png:
        assert png.size == pixels
        np.testing.assert_array_equal(np.asarray(png), engine.pages[0])
    assert json.loads((preview / "layout_boxes.json").read_text(encoding="utf-8")) == {
        "page_size": list(pixels), "pages_count": len(engine.pages), "paper": paper_name, "pages": original_boxes,
    }


def test_draft_preview_uses_profile_pdf_limit(tmp_path, profile):
    markdown = tmp_path / "report.md"
    markdown.write_text("# Draft\n\nTest 123", encoding="utf-8")
    result = run_preview_markdown(str(markdown), profile_path=profile, paper="nju_physics")
    assert result["is_draft_preview"] and result["page_format"] == "A4"
    assert result["max_pdf_mb"] == 0.75
    assert Path(result["pdf_path"]).stat().st_size < 750_000
    with pymupdf.open(result["pdf_path"]) as pdf:
        for page in pdf:
            _assert_a4(page)


def test_append_photos_exif_and_non_a4_pdf(tmp_path):
    body, letter, output = (tmp_path / name for name in ("body.pdf", "letter.pdf", "final.pdf"))
    with pymupdf.open() as pdf:
        pdf.new_page(width=610, height=890).insert_text((72, 72), "Body")
        pdf.save(body)
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=612, height=792)
        page.insert_text((72, 72), "Letter vector text")
        rotated = pdf.new_page(width=612, height=792)
        rotated.insert_text((72, 72), "Rotated vector text")
        rotated.set_rotation(90)
        pdf.new_page(width=1000, height=1500)
        pdf.save(letter)

    photo = Image.new("RGB", (300, 120), "blue")
    ImageDraw.Draw(photo).rectangle((0, 0, 149, 119), fill="red")
    landscape = tmp_path / "landscape.png"
    portrait = tmp_path / "portrait.jpg"
    photo.save(landscape)
    exif = photo.getexif()
    exif[274] = 6
    photo.save(portrait, exif=exif)
    result = _append_attachments_to_pdf(body, output, [str(landscape), str(portrait), str(letter)])
    assert (result["body_pages"], result["appended_pages"], result["total_pages"]) == (1, 5, 6)
    assert result["page_format"] == "A4" and result["compressed"] is False
    assert result["compression_info"]["passes"] == 0

    with pymupdf.open(output) as pdf:
        for page, size in zip(pdf, (A4_PORTRAIT, A4_LANDSCAPE, A4_PORTRAIT, A4_PORTRAIT, A4_LANDSCAPE, A4_PORTRAIT)):
            _assert_a4(page, size)
        for index, aspect in ((1, 300 / 120), (2, 120 / 300)):
            image, = pdf[index].get_image_info()
            bounds = pymupdf.Rect(image["bbox"])
            inset = pdf[index].rect + (24, 24, -24, -24)
            assert (inset + (-0.01, -0.01, 0.01, 0.01)).contains(bounds)
            assert bounds.width / bounds.height == pytest.approx(aspect, rel=1e-6)
        oriented = pdf[2].get_pixmap()
        assert oriented.pixel(300, 200)[0] > 230
        assert oriented.pixel(300, 600)[2] > 230
        assert pdf[3].get_text().strip() == "Letter vector text"
        rotated_block, = pdf[4].get_text("dict")["blocks"]
        assert rotated_block["lines"][0]["dir"] == pytest.approx((0, 1))


def test_rounded_a4_is_kept_as_a_native_page(tmp_path):
    body, attachment, output = (tmp_path / name for name in ("body.pdf", "native.pdf", "final.pdf"))
    with pymupdf.open() as pdf:
        assert _is_a4(pdf.new_page(width=A4_PORTRAIT[0], height=A4_PORTRAIT[1]))
        assert not _is_a4(pdf.new_page(width=612, height=792))
        assert not _is_a4(pdf.new_page(width=603, height=882))
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        assert _is_a4(page)
        page.insert_text((40, 50), "Native A4")
        page.add_rect_annot(pymupdf.Rect(35, 35, 95, 55))
        pdf.save(attachment)
    _append_attachments_to_pdf(attachment, body, [])
    assert body.read_bytes() == attachment.read_bytes()
    result = _append_attachments_to_pdf(body, output, [str(attachment)])
    assert not result["compressed"]
    with pymupdf.open(output) as pdf:
        assert len(pdf) == 2
        for page in pdf:
            assert (page.rect.width, page.rect.height) == (595, 842)
            assert page.first_annot is not None
            assert page.get_text().strip() == "Native A4"


def test_small_attachment_does_not_skip_full_resolution_compression(tmp_path):
    body, photo, alone, merged = (tmp_path / name for name in ("body.pdf", "photo.png", "alone.pdf", "merged.pdf"))
    rng = np.random.default_rng(54)
    pixels = (1100, 1550)
    image = Image.fromarray(rng.integers(0, 256, (pixels[1], pixels[0], 3), dtype=np.uint8))
    write_image_pdf([image], body, 86, 0)
    Image.fromarray(rng.integers(0, 256, (180, 190, 3), dtype=np.uint8)).save(photo)
    limit = int(body.stat().st_size * 0.90)

    body_info = _append_attachments_to_pdf(body, alone, [], max_pdf_mb=limit / 1_000_000)["compression_info"]
    merged_info = _append_attachments_to_pdf(body, merged, [str(photo)], max_pdf_mb=limit / 1_000_000)["compression_info"]
    assert body_info["final_jpeg_quality"] == merged_info["final_jpeg_quality"] == 80
    assert body_info["final_dpi"] is None and merged_info["final_dpi"] is None
    assert 0 < merged_info["original_bytes"] - body_info["original_bytes"] < 50_000
    assert merged_info["final_bytes"] == merged.stat().st_size < merged_info["limit_bytes"] == limit
    assert merged_info["final_size_mb"] == round(merged.stat().st_size / 1_000_000, 3)
    with pymupdf.open(alone) as alone_pdf, pymupdf.open(merged) as merged_pdf:
        assert alone_pdf[0].get_pixmap().samples == merged_pdf[0].get_pixmap().samples
        raster, = merged_pdf[0].get_image_info()
        assert (raster["width"], raster["height"]) == pixels


def test_compression_preserves_body_and_vector_text(tmp_path):
    body, scans, output = (tmp_path / name for name in ("body.pdf", "scans.pdf", "final.pdf"))
    pattern = np.random.default_rng(23)
    # Synthetic noisy full-page scans are stored uncompressed for this test.
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=A4_PORTRAIT[0], height=A4_PORTRAIT[1])
        body_image = Image.new("RGB", (300, 400), "#f5f4eb")
        ImageDraw.Draw(body_image).text((20, 30), "Handwritten body sample", fill="black")
        stream = io.BytesIO()
        body_image.save(stream, format="JPEG", quality=86)
        page.insert_image(page.rect, stream=stream.getvalue())
        pdf.save(body)
    with pymupdf.open() as pdf:
        for index in range(2):
            page = pdf.new_page(width=700, height=1000)
            samples = pattern.integers(0, 256, (1600, 1120), dtype=np.uint8)
            pix = pymupdf.Pixmap(pymupdf.csGRAY, 1120, 1600, samples.tobytes(), False)
            page.insert_image(page.rect, pixmap=pix)
            page.insert_text((40, 75), f"Scan {index + 1}", fontsize=24)
        pdf.save(scans)

    result = _append_attachments_to_pdf(body, output, [str(scans)], max_pdf_mb=0.5)
    info = result["compression_info"]
    assert info["original_size_mb"] > 1.5
    assert result["compressed"] is True and 1 <= info["passes"] <= 8
    assert output.stat().st_size < 500_000
    assert "compression_warning" not in result
    with pymupdf.open(output) as pdf, pymupdf.open(body) as original:
        assert len(pdf) == 3
        assert pdf[0].get_pixmap().samples == original[0].get_pixmap().samples
        for index, page in enumerate(pdf):
            _assert_a4(page)
            assert page.get_pixmap().width > 590
            if index:
                assert page.get_text().strip() == f"Scan {index}"


def test_default_limit_is_strictly_below_decimal_20_mb(tmp_path):
    body = tmp_path / "large.pdf"
    output = tmp_path / "final.pdf"
    random = np.random.default_rng(31)
    with pymupdf.open() as pdf:
        for _ in range(2):
            page = pdf.new_page(width=A4_PORTRAIT[0], height=A4_PORTRAIT[1])
            samples = random.integers(0, 256, size=(2250, 1600, 3), dtype=np.uint8)
            image = pymupdf.Pixmap(pymupdf.csRGB, 1600, 2250, samples.tobytes(), False)
            page.insert_image(page.rect, pixmap=image)
        pdf.save(body)
    assert body.stat().st_size > 20 * 1024 * 1024
    result = _append_attachments_to_pdf(body, output, [])
    assert result["max_pdf_mb"] == 20.0
    assert result["compressed"] is True
    assert output.stat().st_size < 20_000_000
    with pymupdf.open(output) as pdf:
        assert len(pdf) == 2
        for page in pdf:
            _assert_a4(page)
            assert page.get_pixmap().width >= 595
    assert not list(tmp_path.glob(".hwlab_pdf_*"))


@pytest.mark.parametrize("fractions", [(0.80, 0.95), (0.60, 0.82)])
def test_rotated_a4_masked_scan_can_be_rasterized(tmp_path, fractions):
    body, scan, output = (tmp_path / name for name in ("body.pdf", "scan.pdf", "final.pdf"))
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((72, 72), "Body")
        pdf.save(body)
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=A4_PORTRAIT[0], height=A4_PORTRAIT[1])
        width, height = 1000, 1500
        image = pymupdf.Pixmap(pymupdf.csGRAY, width, height, bytes(width * height), False)
        alpha = np.random.default_rng(12).integers(0, 256, (height, width), dtype=np.uint8)
        mask = pymupdf.Pixmap(pymupdf.csGRAY, width, height, alpha.tobytes(), False)
        bounds = pymupdf.Rect(30, 25, 30 + page.rect.width * fractions[0], 25 + page.rect.height * fractions[1])
        page.insert_image(bounds, stream=image.tobytes(), mask=mask.tobytes(), keep_proportion=False)
        page.set_rotation(90)
        pdf.save(scan)

    with pymupdf.open(scan) as pdf:
        page = pdf[0]
        raster, = page.get_image_info()
        assert raster["bbox"] == pytest.approx(tuple(bounds), abs=0.01)
        visual_bounds = pymupdf.Rect(raster["bbox"]) * page.rotation_matrix
        assert page.rect.contains(visual_bounds)
    result = _append_attachments_to_pdf(body, output, [str(scan)], max_pdf_mb=0.1)
    assert result["compressed"] and output.stat().st_size < 100_000
    assert result["compression_info"]["final_dpi"] is not None
    with pymupdf.open(output) as pdf:
        assert len(pdf) == 2
        assert (pdf[0].rect.width, pdf[0].rect.height) == (595, 842)
        _assert_a4(pdf[1], A4_LANDSCAPE)
        assert pdf[0].get_text().strip() == "Body"
        assert len(pdf[1].get_images()) == 1


def test_repaired_xref_with_readable_page_is_accepted(tmp_path):
    body, attachment, output = (tmp_path / name for name in ("body.pdf", "scan.pdf", "out.pdf"))
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((50, 80), "Recovered scan")
        pdf.save(body)
    source = body.read_bytes()
    offset = source.rindex(b"startxref") + len(b"startxref")
    attachment.write_bytes(source[:offset] + b"\n1\n%%EOF\n")
    with pymupdf.open(attachment) as pdf:
        assert pdf.is_repaired
        assert pdf[0].get_text().strip() == "Recovered scan"
    result = _append_attachments_to_pdf(body, output, [str(attachment)])
    assert result["appended_pages"] == 1
    with pymupdf.open(output) as pdf:
        assert not pdf.is_repaired
        assert pdf[1].get_text().strip() == "Recovered scan"
    repaired = tmp_path / "repaired.pdf"
    damaged_bytes = attachment.read_bytes()
    _append_attachments_to_pdf(attachment, repaired, [])
    assert attachment.read_bytes() == damaged_bytes
    with pymupdf.open(repaired) as pdf:
        assert not pdf.is_repaired
        assert pdf[0].get_text().strip() == "Recovered scan"


@pytest.mark.parametrize("damage", ["garbage", "encrypted", "truncated"])
def test_bad_attachment_leaves_destination_intact(tmp_path, damage):
    body, attachment, destination = (tmp_path / name for name in ("body.pdf", "bad.pdf", "final.pdf"))
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((50, 80), "Scan")
        pdf.save(body)
        if damage == "encrypted":
            pdf.save(attachment, encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="test", owner_pw="owner")
    if damage == "garbage":
        attachment.write_bytes(b"not a PDF")
    elif damage == "truncated":
        source = body.read_bytes()
        content_offset = source.index(b"\nstream\n") + len(b"\nstream\n")
        attachment.write_bytes(source[:content_offset + 12])
    destination.write_bytes(b"previous export")
    with pytest.raises(ValueError, match=r"PDF 附件 bad\.pdf.*(损坏|加密)"):
        _append_attachments_to_pdf(body, destination, [str(attachment)])
    assert destination.read_bytes() == b"previous export"
    assert not list(tmp_path.glob(".hwlab_pdf_*"))


@pytest.mark.parametrize("invalid_limit", [True, False, "20", [], float("inf"), float("nan")])
def test_invalid_pdf_limit_raises_explicit_value_error(tmp_path, invalid_limit):
    with pytest.raises(ValueError, match="max_pdf_mb 必须是有限数值"):
        _append_attachments_to_pdf(tmp_path / "body.pdf", tmp_path / "final.pdf", [], max_pdf_mb=invalid_limit)


def test_impossibly_small_limit_returns_best_pdf_with_warning(tmp_path):
    body, destination = (tmp_path / name for name in ("body.pdf", "final.pdf"))
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((72, 72), "Vector text")
        pdf.save(body)
    result = _append_attachments_to_pdf(body, destination, [], max_pdf_mb=0.000001)
    assert result["compression_warning"] == result["compression_info"]["warning"]
    assert not result["compressed"]
    with pymupdf.open(destination) as pdf:
        assert (pdf[0].rect.width, pdf[0].rect.height) == (595, 842)
        assert pdf[0].get_text().strip() == "Vector text"
