"""Copy personal assets to a new home without changing the active profile."""
import json
import shutil
import tempfile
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
    names = set(names)
    profile = src / "profile.yaml"
    if profile.is_file():
        if profile.resolve() != profile:
            raise ValueError("配置文件不得重定向")
        config = yaml.safe_load(profile.read_text("utf8")) or {}
        for key, raw in config.get("paths", {}).items():
            if key not in {"dataset_dir", "personal_ckpt_dir", "templates_dir", "filled_sheets_dir", "glyph_cache_dir"} or not raw:
                continue
            path = Path(raw)
            if path.is_absolute():
                if not path.is_relative_to(src) or src.name != "local":
                    raise ValueError(f"请先处理外部资产目录: {key}")
                path = path.relative_to(src)
            elif path.parts[:1] == ("local",):
                path = Path(*path.parts[1:])
            else:
                raise ValueError(f"请先处理非 local 资产路径: {key}")
            if not path.parts or ".." in path.parts:
                raise ValueError(f"无法迁移越界路径: {key}")
            names.add(str(path))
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
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dst.parent) as temp:
        stage = Path(temp) / "data"
        _copy_verified(src, stage, files)
        original = files.copy()
        files.clear()
        for name in names:
            collect(src / name)
        if files != original:
            raise ValueError("复制时源文件发生变化")
        if dst.exists():
            raise FileExistsError(dst)
        stage.rename(dst)
    return {"verified": len(files), "home": str(dst), "source_retained": str(src),
            "sha256": {str(k): v for k, v in files.items()}}


def _copy_verified(src, dst, files):
    for rel in files:
        target = dst / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        with (src / rel).open("rb") as incoming, target.open("xb") as outgoing:
            shutil.copyfileobj(incoming, outgoing)
    for rel, digest in files.items():
        target = dst / rel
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
