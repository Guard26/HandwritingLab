"""
图片版 PDF 实验书管理与按章极速切图引擎 (TextbookStore)
专为纯扫描图片版大学物理实验教材设计：
1. 自动解析 PDF 内置书签目录 (TOC)，计算每章精准起止页码；无书签扫描书亦支持导出目录页供 AI 建索或手动页码提取；
2. 支持中文关键词/实验编号模糊检索章节，毫秒级定位目标实验；
3. 按需以 PyMuPDF 0.2s 仅将目标实验的 4~10 页切为高清 PNG，供多模态 AI 直接看原书扫描公式与电路图，零 OCR 乱码。
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


def _require_pymupdf():
    try:
        import pymupdf  # type: ignore
        return pymupdf
    except ImportError as exc:
        raise RuntimeError(
            "未安装 PyMuPDF，无法解析或切图 PDF 实验书。请运行 `pip install pymupdf`。"
        ) from exc


def _slugify(name: str) -> str:
    cleaned = re.sub(r"[^\w\u4e00-\u9fff-]+", "_", name).strip("_")
    return cleaned[:48] or "textbook"


def _compute_chapter_ranges(raw_toc: Sequence[Sequence[Any]], total_pages: int) -> List[Dict[str, Any]]:
    """根据 PyMuPDF get_toc() 的 [level, title, page_1based] 计算每条目的精准起止页码。"""
    entries: List[Dict[str, Any]] = []
    for idx, item in enumerate(raw_toc):
        if len(item) < 3:
            continue
        level = int(item[0])
        title = re.sub(r"\s+", " ", str(item[1])).strip()
        start_p = max(1, min(total_pages, int(item[2])))
        entries.append(
            {
                "id": f"ch_{idx + 1:03d}",
                "level": level,
                "title": title,
                "start_page": start_p,
                "end_page": start_p,
            }
        )

    for i, cur in enumerate(entries):
        end_p = total_pages
        for j in range(i + 1, len(entries)):
            nxt = entries[j]
            if nxt["level"] <= cur["level"]:
                # 同级或更高级下一节开始前的一页（至少包含起始页自身）
                end_p = max(cur["start_page"], nxt["start_page"] - 1)
                break
        cur["end_page"] = min(total_pages, max(cur["start_page"], end_p))
        cur["page_count"] = cur["end_page"] - cur["start_page"] + 1
    return entries


def _score_match(query: str, title: str) -> float:
    """计算查询词与章节标题的相关度分数（0 表示不命中）。"""
    q = re.sub(r"\s+", "", query).lower()
    t = re.sub(r"\s+", "", title).lower()
    if not q:
        return 1.0
    if q == t:
        return 100.0
    if q in t:
        return 80.0 - min(20.0, (len(t) - len(q)) * 0.4)

    # 按空白/标点拆词，支持多关键词任意顺序命中
    tokens = [tok for tok in re.split(r"[\s,，、/+-]+", query.strip().lower()) if tok]
    if len(tokens) > 1 and all(tok in t for tok in tokens):
        return 68.0

    # 中文/英文字符集合重合度（支持如“杨氏模量”匹配“用光杠杆法测钢的杨氏模量”或“RLC暂态”匹配“RLC电路的暂态特性”）
    q_chars = [c for c in q if c.isalnum() or ("\u4e00" <= c <= "\u9fff")]
    if not q_chars:
        return 0.0
    hits = sum(1 for c in q_chars if c in t)
    ratio = hits / len(q_chars)
    if ratio >= 0.75:
        return 45.0 * ratio
    return 0.0


class TextbookStore:
    """本地实验书库管理（全量保存在 local/textbooks/，不污染 Git）。"""

    def __init__(self, textbooks_dir: Path):
        self.root = Path(textbooks_dir).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root / "books_index.json"

    def _load_index(self) -> Dict[str, Any]:
        if not self.index_path.exists():
            return {"books": []}
        try:
            return json.loads(self.index_path.read_text(encoding="utf-8"))
        except Exception:
            return {"books": []}

    def _save_index(self, data: Dict[str, Any]) -> None:
        self.index_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    def _resolve_pdf_path(self, book: Dict[str, Any]) -> Path:
        raw = book.get("pdf_file", "")
        p = Path(raw)
        if p.is_absolute() and p.exists():
            return p
        rel = self.root / raw
        if rel.exists():
            return rel
        raise FileNotFoundError(f"找不到已登记的实验书 PDF: {raw}")

    def import_pdf(
        self,
        src_pdf: str | Path,
        title: Optional[str] = None,
        copy_file: bool = True,
        custom_toc: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """导入一本 PDF 实验书并自动解析书签目录。"""
        pymupdf = _require_pymupdf()
        src = Path(src_pdf).resolve()
        if not src.exists():
            raise FileNotFoundError(f"未找到 PDF 文件: {src}")

        raw_stem = re.sub(r"_\d{6,}.*$", "", src.stem).strip() or src.stem
        book_title = (title or raw_stem).strip()
        book_id = f"{_slugify(book_title)}_{hashlib.md5(str(src).encode('utf-8')).hexdigest()[:6]}"

        if copy_file:
            dst_name = f"{book_id}.pdf"
            dst_path = self.root / dst_name
            if dst_path.resolve() != src:
                shutil.copy2(src, dst_path)
            stored_ref = dst_name
            open_path = dst_path
        else:
            stored_ref = str(src)
            open_path = src

        doc = pymupdf.open(str(open_path))
        try:
            total_pages = len(doc)
            raw_toc = doc.get_toc()
            sample_text_len = sum(len(doc[i].get_text("text").strip()) for i in range(min(5, total_pages)))
        finally:
            doc.close()

        if custom_toc:
            chapters = []
            for idx, c in enumerate(custom_toc):
                sp = max(1, min(total_pages, int(c["start_page"])))
                ep = max(sp, min(total_pages, int(c.get("end_page", sp))))
                chapters.append(
                    {
                        "id": f"ch_{idx + 1:03d}",
                        "level": int(c.get("level", 2)),
                        "title": str(c["title"]).strip(),
                        "start_page": sp,
                        "end_page": ep,
                        "page_count": ep - sp + 1,
                    }
                )
        else:
            chapters = _compute_chapter_ranges(raw_toc, total_pages)

        entry = {
            "id": book_id,
            "title": book_title,
            "source_name": src.name,
            "pdf_file": stored_ref,
            "total_pages": total_pages,
            "is_scanned_pdf": sample_text_len < 30,
            "has_toc": len(chapters) > 0,
            "chapter_count": len(chapters),
            "imported_at": int(time.time()),
            "chapters": chapters,
        }

        idx_data = self._load_index()
        books = [b for b in idx_data.get("books", []) if b.get("id") != book_id and b.get("title") != book_title]
        books.insert(0, entry)
        idx_data["books"] = books
        self._save_index(idx_data)
        return entry

    def set_toc(self, book_id: str, chapters: List[Dict[str, Any]]) -> Dict[str, Any]:
        """为无内置书签的扫描 PDF 写入/更新人工或 AI 识别后的目录索引。"""
        idx_data = self._load_index()
        for b in idx_data.get("books", []):
            if b.get("id") == book_id:
                total = int(b.get("total_pages", 1))
                normed = []
                for i, c in enumerate(chapters):
                    sp = max(1, min(total, int(c["start_page"])))
                    ep = max(sp, min(total, int(c.get("end_page", sp))))
                    normed.append(
                        {
                            "id": f"ch_{i + 1:03d}",
                            "level": int(c.get("level", 2)),
                            "title": str(c["title"]).strip(),
                            "start_page": sp,
                            "end_page": ep,
                            "page_count": ep - sp + 1,
                        }
                    )
                b["chapters"] = normed
                b["has_toc"] = len(normed) > 0
                b["chapter_count"] = len(normed)
                self._save_index(idx_data)
                return b
        raise KeyError(f"未找到实验书 ID: {book_id}")

    def list_books(self, include_chapters: bool = False) -> List[Dict[str, Any]]:
        idx_data = self._load_index()
        out = []
        for b in idx_data.get("books", []):
            item = {k: v for k, v in b.items() if k != "chapters"}
            if include_chapters:
                item["chapters"] = b.get("chapters", [])
            out.append(item)
        return out

    def get_book(self, book_id: Optional[str] = None) -> Dict[str, Any]:
        idx_data = self._load_index()
        books = idx_data.get("books", [])
        if not books:
            raise FileNotFoundError("实验书库为空，请先导入一本物理实验书 PDF。")
        if not book_id:
            return books[0]
        for b in books:
            if b.get("id") == book_id or b.get("title") == book_id:
                return b
        raise KeyError(f"未找到实验书: {book_id}")

    def search_chapters(
        self,
        query: str = "",
        book_id: Optional[str] = None,
        limit: int = 25,
    ) -> List[Dict[str, Any]]:
        """在指定或全部实验书中按关键词检索实验章节。"""
        idx_data = self._load_index()
        books = idx_data.get("books", [])
        if book_id:
            books = [b for b in books if b.get("id") == book_id or b.get("title") == book_id]

        scored: List[Tuple[float, int, Dict[str, Any]]] = []
        for b in books:
            for order_i, ch in enumerate(b.get("chapters", [])):
                s = _score_match(query, ch["title"])
                if s > 0:
                    scored.append(
                        (
                            s,
                            order_i,
                            {
                                "book_id": b["id"],
                                "book_title": b["title"],
                                **ch,
                            },
                        )
                    )
        if query.strip():
            scored.sort(key=lambda x: (-x[0], x[1]))
        else:
            scored.sort(key=lambda x: x[1])
        return [x[2] for x in scored[: max(1, int(limit))]]

    def extract_pages(
        self,
        book_id: Optional[str] = None,
        start_page: Optional[int] = None,
        end_page: Optional[int] = None,
        query: Optional[str] = None,
        out_dir: Optional[str | Path] = None,
        dpi: int = 160,
        max_pages: int = 20,
    ) -> Dict[str, Any]:
        """
        将目标实验章节或指定页码范围切为高清 PNG，供多模态 AI 直接阅读原书扫描公式与思考题。
        支持直接传 query（自动命中最佳章节）或显式传 start_page / end_page。
        """
        pymupdf = _require_pymupdf()
        book = self.get_book(book_id)
        pdf_path = self._resolve_pdf_path(book)
        total = int(book["total_pages"])

        matched_chapter: Optional[Dict[str, Any]] = None
        if start_page is None and query:
            hits = self.search_chapters(query=query, book_id=book["id"], limit=5)
            if not hits:
                raise ValueError(f"在《{book['title']}》目录中未找到匹配“{query}”的章节")
            matched_chapter = hits[0]
            start_page = int(matched_chapter["start_page"])
            end_page = int(matched_chapter["end_page"])

        if start_page is None:
            raise ValueError("请提供 query（实验名称）或 start_page（起始页码）。")

        sp = max(1, min(total, int(start_page)))
        ep = max(sp, min(total, int(end_page if end_page is not None else sp)))
        if ep - sp + 1 > max_pages:
            ep = sp + max_pages - 1

        if out_dir is not None:
            dst_dir = Path(out_dir).resolve()
        else:
            slug = _slugify(matched_chapter["title"] if matched_chapter else f"p{sp}_p{ep}")
            dst_dir = (self.root / "extracted" / f"{book['id']}_{slug}").resolve()
        dst_dir.mkdir(parents=True, exist_ok=True)

        t0 = time.perf_counter()
        doc = pymupdf.open(str(pdf_path))
        saved_files: List[str] = []
        try:
            for pno in range(sp, ep + 1):
                pix = doc[pno - 1].get_pixmap(dpi=int(dpi))
                p_out = dst_dir / f"book_p{pno:03d}.png"
                pix.save(str(p_out))
                saved_files.append(str(p_out))
        finally:
            doc.close()

        return {
            "book_id": book["id"],
            "book_title": book["title"],
            "matched_chapter": matched_chapter,
            "start_page": sp,
            "end_page": ep,
            "page_count": len(saved_files),
            "dpi": int(dpi),
            "out_dir": str(dst_dir),
            "image_paths": saved_files,
            "elapsed_seconds": round(time.perf_counter() - t0, 3),
        }

    def render_page_png(self, book_id: Optional[str], page_num: int, dpi: int = 110) -> bytes:
        """内存直出单页 PNG 字节流，用于前端界面按需预览书页。"""
        pymupdf = _require_pymupdf()
        book = self.get_book(book_id)
        pdf_path = self._resolve_pdf_path(book)
        doc = pymupdf.open(str(pdf_path))
        try:
            pno = max(1, min(len(doc), int(page_num)))
            pix = doc[pno - 1].get_pixmap(dpi=int(dpi))
            return pix.tobytes("png")
        finally:
            doc.close()
