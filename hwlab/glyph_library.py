"""FreeHand-Glyphs 0.1. Standalone standard-library reader and legacy adapter.

This module reads trusted local handwriting archives. It never extracts files,
imports an archive into a dataset, or writes to the source library.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import struct
import tempfile
import uuid
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

FORMAT = "freehand-glyphs"
VERSION = "0.1"
PERSONAL = ("pen", "scan")
SOURCES = (*PERSONAL, "ai", "unknown")
PNG = b"\x89PNG\r\n\x1a\n"


def _json(path):
    return json.loads(path.read_text("utf-8-sig")) if path.is_file() else {}


def _digest(data):
    if len(data) < 33 or not data.startswith(PNG) or data[12:16] != b"IHDR":
        raise ValueError("不是可交换的 PNG 字形")
    width, height = struct.unpack(">II", data[16:24])
    if not width or not height or width * height > 16_777_216:
        raise ValueError("字形尺寸异常")
    return hashlib.sha256(data).hexdigest()


def sample_id(text, entry, ai=False, compound=False):
    if entry.get("id"):
        return str(uuid.UUID(entry["id"]))
    # The legacy index is read-only. Its persistent filename is independent
    # of the absolute home directory or the current order of the candidates.
    key = [FORMAT, text, ai, compound, entry["file"].replace("\\", "/").split("/")[-1]]
    return str(uuid.uuid5(uuid.NAMESPACE_URL, json.dumps(key, ensure_ascii=False)))


def source_of(entry, ai=False):
    if ai:
        return "ai"
    source = entry.get("source", "scan" if entry.get("sheet") is not None else "unknown")
    return source if source in SOURCES else "unknown"


def preferred(text, entries, prefs):
    """Legacy patch lists explicitly select the last natural candidate."""
    locked = prefs.get("locks", {}).get(text)
    if locked:
        for entry in entries:
            if sample_id(text, entry) == locked:
                return entry
        raise ValueError(f"字符 {text} 的锁定样本已失效，请重新选择")
    if text in prefs.get("chars", []) and entries:
        return entries[-1]
    return None


def candidates(text, natural, generated, prefs, ai_only=False):
    chosen = preferred(text, natural, prefs)
    if chosen is not None:
        return [(chosen, False)]
    if ai_only and generated:
        return [(item, True) for item in generated]
    return [(item, False) for item in natural] + [(item, True) for item in generated]


def asset_path(directory, name):
    base = Path(directory).resolve()
    path = Path(name)
    for candidate in (base / path, base / path.name, base / "compounds" / path.name):
        full = candidate.resolve()
        if full.is_relative_to(base) and full.is_file() and full.suffix.lower() == ".png":
            return full
    raise FileNotFoundError(f"字形不存在或不在字库目录中：{path.name}")


class Library:
    def __init__(self, dataset, cache=None):
        self.dataset = Path(dataset)
        self.directory = self.dataset / "chars_natural"
        self.index = _json(self.directory / "natural_index.json")
        self.chars = self.index.get("chars", {})
        self.compounds = self.index.get("compounds", {})
        self.prefs = _json(self.dataset / "patch_chars.json")
        self.cache = Path(cache) if cache else None
        self.ai = _json(self.cache / "cache_index.json") if self.cache else {}

    def records(self, text, *, include_ai=False, include_unknown=False, compound=False):
        natural = (self.compounds if compound else self.chars).get(text, [])
        pinned = None if compound else preferred(text, natural, self.prefs)
        entries = [(item, False) for item in natural]
        if include_ai and not compound:
            entries += [(item, True) for item in self.ai.get(text, [])]
        if pinned and not include_unknown and source_of(pinned) == "unknown":
            raise ValueError(f"锁定字形 {text} 的来源待核实，未导出其他候选")
        for item, ai in entries:
            source = source_of(item, ai)
            if (source == "unknown" and not include_unknown) or (source == "ai" and not include_ai):
                continue
            path = asset_path(self.cache if ai else self.directory, item["file"])
            data = path.read_bytes()
            digest = _digest(data)
            row = dict(id=sample_id(text, item, ai, compound), text=text, source=source,
                       png=f"png/{digest}.png", sha256=digest)
            if compound:
                row["kind"] = "compound"
            metrics = item.get("metrics") or {}
            allowed = {k: metrics[k] for k in ("baseline", "bounds", "top_accent", "italic_correction", "advance")
                       if k in metrics and isinstance(metrics[k], (list, int, float))
                       and all(type(v) in (int, float) for v in (metrics[k] if isinstance(metrics[k], list) else [metrics[k]]))}
            if allowed:
                row["metrics"] = allowed
            yield row, data, item is pinned

    def export(self, target, texts, *, include_ai=False, include_unknown=False, commands=None):
        """Export only the requested labels. Never write through a destination."""
        target = Path(target)
        if target.exists() or target.is_symlink():
            raise FileExistsError(target)
        if not target.parent.is_dir():
            raise FileNotFoundError(target.parent)
        manifest = dict(format=FORMAT, version=VERSION, samples=[], locks={})
        seen, blobs = set(), set()
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            staged = Path(tmp) / "library.zip"
            with ZipFile(staged, "x", compression=ZIP_DEFLATED) as archive:
                for text in dict.fromkeys(texts):
                    count = 0
                    for compound in (False, True):
                        for row, data, pinned in self.records(text, include_ai=include_ai,
                                                              include_unknown=include_unknown, compound=compound):
                            if row["id"] in seen:
                                raise ValueError("重复样本 ID")
                            seen.add(row["id"])
                            count += 1
                            if row["png"] not in blobs:
                                archive.writestr(row["png"], data)
                                blobs.add(row["png"])
                            if pinned and row["source"] in PERSONAL:
                                manifest["locks"][text] = row["id"]
                            manifest["samples"].append(row)
                    if not count:
                        raise KeyError(f"缺少可导出的样本：{text}，请检查来源或选择范围")
                if not seen:
                    raise ValueError("请先选择字形")
                if commands:
                    labels = {row["text"] for row in manifest["samples"]}
                    manifest["latex"] = {cmd: label for cmd, label in commands.items()
                                         if label in labels and re.fullmatch(r"\\[a-zA-Z]+", cmd)}
                archive.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False).encode())
            # Exclusive hard-link publication on the same filesystem.
            os.link(staged, target)
        return manifest


def read(target, text, sample=None):
    """Return the pinned or specified sample and the original PNG, without extraction."""
    with ZipFile(target) as archive:
        info = archive.infolist()
        if len(info) > 50001 or len({f.filename for f in info}) != len(info):
            raise ValueError("字库条数过多或重名")
        if sum(f.file_size for f in info) > 2**30 or any(f.file_size > 32*2**20 for f in info):
            raise ValueError("字库文件过大")
        manifest = json.loads(archive.read("manifest.json").decode("utf8"))
        if manifest.get("format") != FORMAT or manifest.get("version") != VERSION:
            raise ValueError("不支持的交换格式")
        by_id = {}
        for row in manifest["samples"]:
            rid = str(uuid.UUID(row["id"]))
            if rid in by_id or rid != row["id"] or not row["text"] or row["source"] not in SOURCES:
                raise ValueError("重复或无效的字形记录")
            digest = row["sha256"]
            if not re.fullmatch("[0-9a-f]{64}", digest) or row["png"] != f"png/{digest}.png":
                raise ValueError("无效的内容引用")
            by_id[rid] = row
        for label, rid in manifest["locks"].items():
            if rid not in by_id or by_id[rid]["text"] != label or by_id[rid]["source"] not in PERSONAL:
                raise ValueError("失效的字形锁")
        requested = sample or manifest["locks"].get(text)
        for row in by_id.values():
            if row["text"] == text and (not requested or row["id"] == requested):
                data = archive.read(row["png"])
                if _digest(data) != row["sha256"]:
                    raise ValueError("PNG 摘要不匹配")
                return row, data
        raise KeyError(text)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="FreeHand 只读导出个人字库")
    parser.add_argument("dataset", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("labels", nargs="+")
    parser.add_argument("--include-unknown", action="store_true")
    parser.add_argument("--ai-cache", type=Path, help="仅在显式指定时包含该目录中的 AI 字形")
    args = parser.parse_args()
    manifest = Library(args.dataset, args.ai_cache).export(
        args.target, args.labels, include_unknown=args.include_unknown, include_ai=bool(args.ai_cache))
    print(len(manifest["samples"]))
