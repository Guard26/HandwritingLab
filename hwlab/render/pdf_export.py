"""Write A4 PDFs and limit their size without changing the source files."""

from __future__ import annotations

import io
import math
import os
import shutil
import tempfile
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import Any, Iterator, Sequence

from PIL import Image, ImageOps

A4_PORTRAIT = (595.28, 841.89)
A4_LANDSCAPE = A4_PORTRAIT[::-1]
DEFAULT_MAX_PDF_MB = 20.0
_MB = 1_000_000
_SAVE_OPTIONS = {"garbage": 4, "deflate": True}
_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
_COMPRESSION_STEPS = (
    (80, None), (72, None), (72, 240), (64, 200),
    (56, 170), (48, 145), (40, 115), (28, 72),
)


@contextmanager
def _temporary_pdf(destination: Path) -> Iterator[Path]:
    with tempfile.NamedTemporaryFile(prefix=".hwlab_pdf_", suffix=".pdf", dir=destination.parent, delete=False) as temp:
        path = Path(temp.name)
    try:
        yield path
    finally:
        path.unlink(missing_ok=True)


def _a4_size(width: float, height: float, landscape_ratio: float = 1.0) -> tuple[float, float]:
    return A4_LANDSCAPE if width > height * landscape_ratio else A4_PORTRAIT


def _is_a4_rect(rect: Any) -> bool:
    width, height = _a4_size(rect.width, rect.height)
    return abs(rect.width - width) <= 1.0 and abs(rect.height - height) <= 1.0


def _is_a4(page: Any) -> bool:
    return _is_a4_rect(page.rect) and _is_a4_rect(page.mediabox)


def _jpeg(image: Image.Image, quality: int) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=quality, optimize=True)
    return buf.getvalue()


def _add_image_page(doc: Any, image: Image.Image, quality: int | None, margin: float = 0) -> None:
    import pymupdf

    width, height = _a4_size(image.width, image.height, 1.18)
    page = doc.new_page(width=width, height=height)
    area = pymupdf.Rect(margin, margin, width - margin, height - margin)
    if quality is None:
        data = io.BytesIO()
        image.save(data, format="PNG")
        stream = data.getvalue()
    else:
        stream = _jpeg(image, quality)
    page.insert_image(area, stream=stream, keep_proportion=True)


def _append_pdf_pages(dst: Any, src: Any) -> None:
    # show_pdf_page imports page content. Bake visible annotations and form
    # fields first so they also appear on pages that require resizing.
    if any(not _is_a4(page) and (page.first_annot or page.first_widget) for page in src):
        src.bake()

    first_a4 = None
    for index, page in enumerate(src):
        if _is_a4(page):
            if first_a4 is None:
                first_a4 = index
            continue
        if first_a4 is not None:
            dst.insert_pdf(src, from_page=first_a4, to_page=index - 1)
            first_a4 = None
        width, height = _a4_size(page.rect.width, page.rect.height)
        target = dst.new_page(width=width, height=height)
        if page.get_contents():
            rotation = page.rotation
            # Embed the visible crop, then apply the original viewer rotation.
            page.set_rotation(0)
            try:
                target.show_pdf_page(target.rect, src, index, keep_proportion=True, rotate=-rotation)
            finally:
                page.set_rotation(rotation)
    if first_a4 is not None:
        dst.insert_pdf(src, from_page=first_a4, to_page=len(src) - 1)


@contextmanager
def _open_pdf(path: Path, body: bytes | None = None, *, attachment: bool = False) -> Iterator[Any]:
    import pymupdf

    label = f"PDF 附件 {path.name}" if attachment else f"正文 PDF {path.name}"
    try:
        doc = pymupdf.open(stream=body, filetype="pdf") if body is not None else pymupdf.open(path)
    except (RuntimeError, ValueError) as exc:
        raise ValueError(f"{label} 无法读取，文件可能已损坏") from exc
    with doc:
        if doc.needs_pass or (doc.metadata or {}).get("encryption"):
            raise ValueError(f"{label} 已加密，请使用未加密的 PDF")
        if not doc.is_pdf or not len(doc):
            raise ValueError(f"{label} 已损坏或没有可用页面")
        if doc.is_repaired:
            try:
                has_content = False
                for page in doc:
                    # A bad xref can be repaired even when a truncated page
                    # stream cannot. Check the recovered drawing operations.
                    has_content |= bool(page.get_bboxlog() or page.first_annot or page.first_widget)
            except (RuntimeError, ValueError) as exc:
                raise ValueError(f"{label} 页面内容无法读取，文件可能已损坏") from exc
            if not has_content:
                raise ValueError(f"{label} 已损坏，未能恢复页面内容")
        yield doc


def _append_file(doc: Any, path: Path, preserve_records: bool) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"附件已丢失: {path.name}")
    ext = path.suffix.lower()
    if ext == ".pdf":
        with _open_pdf(path, attachment=True) as src:
            _append_pdf_pages(doc, src)
    elif ext in _IMAGE_EXTENSIONS:
        try:
            with Image.open(path) as image:
                oriented = ImageOps.exif_transpose(image).convert("RGBA")
                rgb = Image.new("RGB", oriented.size, "white")
                rgb.paste(oriented, mask=oriented.getchannel("A"))
                _add_image_page(doc, rgb, quality=None if preserve_records else 90, margin=24)
        except OSError as exc:
            if exc.errno:
                raise
            raise ValueError(f"图片附件 {path.name} 无法读取，文件可能已损坏") from exc
    else:
        raise ValueError(f"不支持追加此附件格式: {ext}")


@dataclass
class _Raster:
    xref: int
    page: int
    size: int
    dpi: float
    in_body: bool


def _rasters(doc: Any, body_pages: int, scan_threshold: int) -> list[_Raster]:
    """Find large image streams and scan-heavy pages with masked images."""
    import pymupdf

    images: dict[int, _Raster] = {}
    scans: list[_Raster] = []
    for page in doc:
        page_rect = page.rect
        page_area = page_rect.get_area()
        if page_area <= 0:
            continue
        in_body = page.number < body_pages
        for info in page.get_image_info(xrefs=True):
            xref = info["xref"]
            a, b, c, d, _, _ = info["transform"]
            dpi = min(72 * info["width"] / max(math.hypot(a, b), 1),
                      72 * info["height"] / max(math.hypot(c, d), 1))
            if xref:
                if xref in images:
                    asset = images[xref]
                    asset.dpi = min(asset.dpi, dpi)
                    asset.in_body |= in_body
                    continue
                size = _stream_size(doc, xref)
                masks = [doc.xref_get_key(xref, key) for key in ("SMask", "Mask", "ImageMask")]
                if all(kind == "null" or value == "false" for kind, value in masks):
                    if size >= 8_192:
                        images[xref] = _Raster(xref, page.number, size, dpi, in_body)
                    continue
                size += sum(_stream_size(doc, int(value.split()[0])) for kind, value in masks if kind == "xref")
                # Oversized transparent images can dominate even a partial page.
                min_coverage = 0.40
            else:
                # Inline images have no replaceable object. Only flatten a
                # scan when the image occupies most of its visible page.
                size = info["size"]
                min_coverage = 0.70
            # PyMuPDF reports image bounds before page rotation. Compare the
            # visible image and page in the same, rotated coordinate system.
            bounds = pymupdf.Rect(info["bbox"]) * page.rotation_matrix
            coverage = (bounds & page_rect).get_area() / page_area
            if size >= scan_threshold and coverage >= min_coverage:
                scans.append(_Raster(0, page.number, size, dpi, in_body))
                break
    return sorted([*images.values(), *scans], key=lambda asset: (asset.in_body, -asset.size))


def _stream_size(doc: Any, xref: int) -> int:
    kind, value = doc.xref_get_key(xref, "Length")
    return int(value) if kind == "int" else len(doc.xref_stream_raw(xref) or b"")


def _replace_raster(doc: Any, scratch: Any, asset: _Raster, quality: int, dpi: int | None) -> int:
    import pymupdf

    if asset.xref:
        pix = pymupdf.Pixmap(doc, asset.xref)
        if pix.colorspace is None or pix.alpha:
            return 0
        if pix.colorspace.n == 4:
            pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
        image = Image.frombytes("L" if pix.colorspace.n == 1 else "RGB", (pix.width, pix.height), pix.samples)
        if dpi and dpi < asset.dpi:
            scale = dpi / asset.dpi
            image = image.resize((max(1, round(pix.width * scale)), max(1, round(pix.height * scale))),
                                 Image.Resampling.LANCZOS)
        data = _jpeg(image, quality)
        if len(data) >= asset.size:
            return 0
        new_xref = scratch.insert_image(scratch.rect, stream=data)
        # Change the image object in place to keep its clipping, positioning
        # and surrounding vector objects, including on pages sharing the image.
        doc.xref_copy(new_xref, asset.xref)
    else:
        if dpi is None:
            return 0
        source = doc[asset.page]
        pix = source.get_pixmap(dpi=max(1, round(min(dpi, asset.dpi))), alpha=False)
        data = _jpeg(Image.frombytes("RGB", (pix.width, pix.height), pix.samples), quality)
        if len(data) >= asset.size:
            return 0
        width, height = _a4_size(source.rect.width, source.rect.height)
        doc.delete_page(asset.page)
        page = doc.new_page(pno=asset.page, width=width, height=height)
        page.insert_image(page.rect, stream=data, keep_proportion=True)
    return asset.size - len(data)


def _limit_bytes(max_mb: float) -> int | None:
    if isinstance(max_mb, bool) or not isinstance(max_mb, Real):
        raise ValueError("max_pdf_mb 必须是有限数值")
    try:
        if math.isfinite(max_mb):
            return int(max_mb * _MB) if max_mb > 0 else None
    except OverflowError as exc:
        raise ValueError("max_pdf_mb 超出可表示的字节范围") from exc
    raise ValueError("max_pdf_mb 必须是有限数值")


def _metadata(
    original: int, final: int, max_mb: float, passes: int = 0,
    quality: int | None = None, dpi: int | None = None, warning: str | None = None,
) -> dict[str, Any]:
    limit = _limit_bytes(max_mb)
    max_mb = float(max(0.0, max_mb))
    info = {
        "original_bytes": original,
        "final_bytes": final,
        "limit_bytes": limit,
        "original_size_mb": round(original / _MB, 3),
        "final_size_mb": round(final / _MB, 3),
        "target_max_mb": max_mb,
        "passes": passes,
        "final_jpeg_quality": quality,
        "final_dpi": dpi,
    }
    result = {
        "page_format": "A4", "max_pdf_mb": max_mb,
        "compressed": final < original, "compression_info": info,
    }
    if warning:
        info["warning"] = warning
        result["compression_warning"] = warning
    return result


def _publish_pdf(candidate: Path, destination: Path, overwrite: bool, expected_pages: int) -> None:
    import pymupdf

    with pymupdf.open(candidate) as verified:
        if verified.is_repaired or len(verified) != expected_pages:
            raise ValueError(f"导出页数校验失败，预期 {expected_pages} 页，实际 {len(verified)} 页")
    if overwrite:
        candidate.replace(destination)
    elif os.name == "nt":
        candidate.rename(destination)  # Windows rename fails if the target already exists.
    else:
        os.link(candidate, destination)  # Publish atomically without replacing an existing file.


def _finish_pdf(
    baseline: Path, destination: Path, body_pages: int, max_mb: float, initial_quality: int | None = None,
    *, expected_pages: int, overwrite: bool = True, preserve_records: bool = False,
) -> dict[str, Any]:
    import pymupdf

    hard_limit = _limit_bytes(max_mb)
    original = baseline.stat().st_size
    best, best_size = baseline, original
    passes, best_quality, best_dpi = 0, initial_quality, None
    warning = None
    with ExitStack() as temporary_files:
        if hard_limit is None or original < hard_limit:
            _publish_pdf(baseline, destination, overwrite, expected_pages)
            return _metadata(original, original, max_mb, quality=initial_quality)
        target = max(1, int(hard_limit * 0.96))
        candidate = temporary_files.enter_context(_temporary_pdf(destination))
        smallest = temporary_files.enter_context(_temporary_pdf(destination))
        with pymupdf.open(baseline) as doc:
            assets = _rasters(doc, body_pages, max(32_768, target // len(doc) // 3))
            if preserve_records:
                # Deduplication can share image streams between the body and a record.
                protected = {info["xref"] for i in range(body_pages, len(doc))
                             for info in doc[i].get_image_info(xrefs=True)}
                assets = [a for a in assets if a.in_body and (not a.xref or a.xref not in protected)]
        attachments = [asset for asset in assets if not asset.in_body]
        attempts = []
        if len(attachments) < len(assets) and sum(asset.size for asset in attachments) > original - hard_limit:
            # Give large attachments a chance on their own. If the actual
            # savings fall short, restart with the gentlest settings for the body.
            attempts.extend((index, attachments) for index in range(3))
        if assets:
            attempts.extend((index, assets) for index in range(len(_COMPRESSION_STEPS)))
        for index, selected in attempts:
            quality, nominal_dpi = _COMPRESSION_STEPS[index]
            # Keep the early passes gentle. Large overruns lower the DPI cap
            # faster in the later passes, with a fixed final floor.
            ratio = math.sqrt(target / best_size)
            dpi = round(nominal_dpi * max(0.8, min(1.0, ratio))) if nominal_dpi and index >= 3 else nominal_dpi
            dpi = max(72, dpi) if dpi is not None else None
            saved = 0
            with pymupdf.open(baseline) as doc:
                scratch_number = len(doc)
                doc.new_page()
                for asset in selected:
                    # Keep the scratch page disposable even when a scan page
                    # is removed and recreated at its original index.
                    saved += _replace_raster(doc, doc[scratch_number], asset, quality, dpi)
                    if original - saved <= target:
                        break
                if not saved or (selected is attachments and original - saved >= hard_limit):
                    continue
                doc.delete_page(scratch_number)
                doc.save(candidate, **_SAVE_OPTIONS)
            passes += 1
            size = candidate.stat().st_size
            if size < best_size:
                candidate.replace(smallest)
                best, best_size = smallest, size
                best_quality, best_dpi = quality, dpi
            if best_size < hard_limit:
                break
        if best_size >= hard_limit:
            warning = f"保留页面和最低图像清晰度后，PDF 为 {best_size} 字节，未能严格低于 {hard_limit} 字节。"
        _publish_pdf(best, destination, overwrite, expected_pages)
    return _metadata(original, best_size, max_mb, passes, best_quality, best_dpi, warning)


def write_image_pdf(
    images: Sequence[Image.Image], destination: Path, quality: int, max_mb: float,
    *, overwrite: bool = True,
) -> dict[str, Any]:
    import pymupdf

    _limit_bytes(max_mb)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with _temporary_pdf(destination) as baseline:
        with pymupdf.open() as doc:
            for image in images:
                _add_image_page(doc, image, quality)
            doc.save(baseline, **_SAVE_OPTIONS)
        return _finish_pdf(baseline, destination, len(images), max_mb, quality,
                           expected_pages=len(images), overwrite=overwrite)


# A delivered copy has no trusted receipt linking it to a clean body.
_MERGED_MARKER = "HandwritingLab:merged-records:v1"


def export_pdf(
    source: Path, destination: Path, attachments: Sequence[str], body: bytes | None,
    max_mb: float, *, overwrite: bool = False, preserve_records: bool = False,
) -> dict[str, Any]:
    import pymupdf

    hard_limit = _limit_bytes(max_mb)
    inputs = [source, *(Path(path).expanduser() for path in attachments)]
    if any(
        destination.resolve() == path.resolve()
        or (destination.exists() and path.exists() and destination.samefile(path))
        for path in inputs
    ):
        raise ValueError("导出文件不能覆盖正文或原始附件，请指定其他文件名")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with _temporary_pdf(destination) as baseline:
        attachment_pages = []
        with _open_pdf(source, body) as src:
            if (src.metadata or {}).get("keywords") == _MERGED_MARKER:
                raise ValueError("该 PDF 已含附件，请使用原始渲染回执或纯正文重新导出")
            body_pages = len(src)
            is_a4 = all(_is_a4(page) for page in src)
            size = len(body) if body is not None else source.stat().st_size
            copy_only = (
                not attachments and is_a4 and not src.is_repaired
                and (hard_limit is None or size < hard_limit)
            )
            if copy_only:
                if body is not None:
                    baseline.write_bytes(body)
                else:
                    shutil.copy2(source, baseline)
                total_pages = body_pages
            elif is_a4 and not attachments:
                # Keep metadata and bookmarks when the page boxes already fit.
                src.save(baseline, **_SAVE_OPTIONS)
                total_pages = body_pages
            else:
                with pymupdf.open() as doc:
                    _append_pdf_pages(doc, src)
                    for path in attachments:
                        previous_pages = len(doc)
                        _append_file(doc, Path(path).expanduser().resolve(), preserve_records)
                        attachment_pages.append({
                            "name": Path(path).name, "first_page": previous_pages + 1,
                            "last_page": len(doc), "page_count": len(doc) - previous_pages,
                        })
                    total_pages = len(doc)
                    if attachments:
                        doc.set_metadata({"keywords": _MERGED_MARKER})
                    doc.save(baseline, **_SAVE_OPTIONS)
        info = _finish_pdf(baseline, destination, body_pages, max_mb,
                           expected_pages=total_pages, overwrite=overwrite, preserve_records=preserve_records)
    return {
        "body_pages": body_pages, "appended_pages": total_pages - body_pages, "total_pages": total_pages,
        "attachment_pages": attachment_pages, **info,
    }
