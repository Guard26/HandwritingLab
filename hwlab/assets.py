"""Copy personal assets to a new home without changing the active profile."""
import json
import shutil
from pathlib import Path

import yaml
from PIL import Image

from hwlab.storage import sha256_file


def migrate_home(source, destination):
    src = Path(source).resolve(strict=True)
    dst = Path(destination).resolve()
    if not src.is_dir() or src == dst or src in dst.parents or dst in src.parents:
        raise ValueError("请使用独立的新数据目录")
    if dst.exists():
        raise FileExistsError(dst)
    names = ("profile.yaml", "dataset", "ckpt", "papers", "templates", "filled_sheets",
             "textbooks", "custom_rules.md", "glyph_cache")
    files = {}

    def collect(path):
        if path.is_symlink() or path.resolve() != path:
            raise ValueError(f"请先确认外部链接: {path}")
        if path.is_dir():
            for child in path.iterdir():
                collect(child)
        elif path.is_file():
            files[path.relative_to(src)] = sha256_file(path)

    for name in names:
        collect(src / name)
    if not files:
        raise ValueError("未找到可迁移的个人资产")
    dst.mkdir(parents=True)
    for rel, digest in files.items():
        target = dst / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        with (src / rel).open("rb") as incoming, target.open("xb") as outgoing:
            shutil.copyfileobj(incoming, outgoing)
        if sha256_file(target) != digest or sha256_file(src / rel) != digest:
            raise ValueError(f"复制校验失败: {rel}")
        if target.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
            with Image.open(target) as image:
                image.verify()
        if rel.name == "natural_index.json":
            index = json.loads(target.read_text("utf8"))
            for group in ("chars", "compounds"):
                for entries in index.get(group, {}).values():
                    for entry in entries:
                        path = Path(entry["file"])
                        if not any(p.resolve().is_relative_to(dst) and p.is_file() for p in (
                            target.parent / path, target.parent / path.name, target.parent / "compounds" / path.name
                        )):
                            raise ValueError(f"字库引用未迁移: {path.name}")
        if rel.name == "profile.yaml":
            config = yaml.safe_load(target.read_text("utf8")) or {}
            for key, raw in config.get("paths", {}).items():
                if raw and Path(raw).is_absolute() and Path(raw).resolve().is_relative_to(src):
                    if src.name != "local":
                        raise ValueError(f"请将绝对路径改为 local/ 相对路径后重试: {key}")
    return {"verified": len(files), "home": str(dst), "source_retained": str(src),
            "sha256": {str(k): v for k, v in files.items()}}
