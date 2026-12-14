"""
科学实验报告 Markdown 解析器 -> 标准化 Document IR。
专为手抄实验报告与通用科学 Markdown 设计：
1. 自动过滤含「无需抄写 / 衔接与贴图指引」的草稿提示引用块，以及冗余文档包装顶标题；
2. 同时支持标准 `![图注](path)` 与中文实验报告 `> 【贴图位置...】...` 语法，自动匹配 --images-dir 下的高清 PNG 图表/三线表；
3. 精准剥离行内 **粗体** / `code` 标记且绝不误伤 $...$ 公式内容；
4. 完整支持 1-4 级标题、多级无序/有序列表、单行与多行（含缩进）块级公式 `$$...$$`。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set


@dataclass
class DocBlock:
    kind: str  # "heading" | "paragraph" | "math" | "image" | "spacer"
    text: str = ""
    level: int = 1
    indent: float = 2.0  # 首行缩进 (EM 单位)
    prefix: str = ""     # 列表前缀（如 "• " / "- " / "1. "）
    image_path: Optional[Path] = None
    line: int = 0
    extra: Dict[str, object] = field(default_factory=dict)


def _strip_inline_markdown(text: str) -> str:
    """在保护 `$...$` 行内数学公式的前提下，清理 **bold** / *italic* / `code`（兼容跨公式加粗如 `**$1.6\\%$**`）。"""
    saved_math: List[str] = []

    def _stash(m: re.Match) -> str:
        idx = len(saved_math)
        saved_math.append(m.group(0))
        return f"\x00M{idx}\x00"

    masked = re.sub(r"\$[^$\n]+\$", _stash, text)
    masked = re.sub(r"\*\*([^*]+)\*\*", r"\1", masked)
    masked = re.sub(r"__([^_]+)__", r"\1", masked)
    masked = re.sub(r"`([^`]+)`", r"\1", masked)
    masked = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", masked)

    def _restore(m: re.Match) -> str:
        return saved_math[int(m.group(1))]

    return re.sub(r"\x00M(\d+)\x00", _restore, masked).strip()


def _natural_sort_key(p: Path):
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", p.name)]


def _match_images_for_placeholder(line: str, images_dir: Optional[Path], used: Set[Path]) -> List[Path]:
    """
    解析 `> 【贴图位置...】...` 行中引用的图表文件名或「表1 / 图13～图16」范围，
    在 images_dir 中按出现顺序匹配对应 PNG/JPG 文件。
    """
    if images_dir is None or not images_dir.exists():
        return []

    all_imgs = sorted(
        [p for ext in ("*.png", "*.jpg", "*.jpeg", "*.webp") for p in images_dir.glob(ext)],
        key=_natural_sort_key,
    )
    matched: List[Path] = []

    def _add(p: Path):
        if p not in used:
            used.add(p)
            matched.append(p)

    # 1) 显式点名的文件名（如 `表1_RC串联电路稳态测量数据.png`）
    for fname in re.findall(r"([A-Za-z0-9_\u4e00-\u9fff\-]+\.(?:png|jpg|jpeg|webp))", line, flags=re.IGNORECASE):
        cand = images_dir / fname
        if cand.exists():
            _add(cand)
        else:
            for p in all_imgs:
                if p.name == fname:
                    _add(p)

    # 2) 编号范围（如 `图13`～`图16` 或 图13-16）
    for label, start_s, end_s in re.findall(r"(图|表)\s*(\d+)\s*`?\s*[～~\-–—到至]\s*`?\s*(?:图|表)?\s*(\d+)", line):
        s_num, e_num = int(start_s), int(end_s)
        for num in range(s_num, e_num + 1):
            pat = re.compile(rf"^{label}\s*{num}(?!\d)")
            for p in all_imgs:
                if pat.search(p.stem):
                    _add(p)

    # 3) 单独提及的编号（如 `表1`、`图13`）
    for label, num_s in re.findall(r"(图|表)\s*(\d+)", line):
        pat = re.compile(rf"^{label}\s*{int(num_s)}(?!\d)")
        for p in all_imgs:
            if pat.search(p.stem):
                _add(p)

    return matched


def parse_markdown(
    md_text: str,
    md_dir: Optional[Path] = None,
    images_dir: Optional[Path] = None,
    embed_images: bool = True,
    skip_draft_notes: bool = True,
    frozen_images: bool = False,
) -> List[DocBlock]:
    """将 Markdown 全文解析为结构化 DocBlock 列表。"""
    md_text = md_text.lstrip("\ufeff")
    lines = md_text.splitlines()
    blocks: List[DocBlock] = []
    used_images: Set[Path] = set()

    has_h2 = any(re.match(r"^\s*##\s+", ln) for ln in lines)
    i = 0
    n = len(lines)

    while i < n:
        source_line = i + 1
        raw_line = lines[i]
        stripped = raw_line.strip()

        if not stripped:
            i += 1
            continue

        # HTML 注释（含结构化数值溯源锚点 <!-- hwlab:... -->）：不排版渲染
        if stripped.startswith("<!--"):
            while i < n and "-->" not in lines[i]:
                i += 1
            i += 1
            continue

        # 水平分隔线 --- -> 段落轻量呼吸间距
        if re.match(r"^[-*_]{3,}$", stripped):
            blocks.append(DocBlock(line=source_line, kind="spacer", extra={"height": 18}))
            i += 1
            continue

        # 引用块 `> ...`：区分「贴图占位」与「无需抄写指引」
        if stripped.startswith(">"):
            quote_lines = []
            while i < n and lines[i].strip().startswith(">"):
                quote_lines.append(lines[i].strip().lstrip(">").strip())
                i += 1
            joined = "\n".join(quote_lines)

            # 贴图位置行
            if "【贴图" in joined or "贴图位置" in joined:
                if embed_images:
                    imgs = _match_images_for_placeholder(joined, images_dir, used_images)
                    for img_p in imgs:
                        is_table = img_p.stem.startswith("表")
                        blocks.append(
                            DocBlock(line=source_line,
                                kind="image",
                                text=img_p.stem,
                                image_path=img_p,
                                extra={"is_table": is_table},
                            )
                        )
                continue

            # 过滤“衔接与贴图指引（无需抄写）”等草稿元注释
            if skip_draft_notes and any(k in joined for k in ("无需抄写", "衔接与贴图", "不用抄写", "仅供参考")):
                continue

            # 普通引用块按缩进段落输出
            for ql in quote_lines:
                if ql:
                    blocks.append(DocBlock(line=source_line, kind="paragraph", text=_strip_inline_markdown(ql), indent=1.5))
            continue

        # 块级数学公式 `$$...$$`（兼容列表内带前导空格的缩进公式）
        if stripped.startswith("$$"):
            if stripped.endswith("$$") and len(stripped) > 4:
                expr = stripped[2:-2].strip()
                if expr:
                    blocks.append(DocBlock(line=source_line, kind="math", text=expr))
                i += 1
                continue
            # 多行 $$ ... $$
            math_lines = [stripped[2:].strip()]
            i += 1
            while i < n:
                cur_s = lines[i].strip()
                if cur_s.endswith("$$"):
                    tail = cur_s[:-2].strip()
                    if tail:
                        math_lines.append(tail)
                    i += 1
                    break
                math_lines.append(cur_s)
                i += 1
            expr = " ".join(x for x in math_lines if x).strip()
            if expr:
                blocks.append(DocBlock(line=source_line, kind="math", text=expr))
            continue

        # 标准 Markdown 图片行 `![alt](path)`
        img_m = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", stripped)
        if img_m:
            if embed_images:
                alt, rel = img_m.group(1).strip(), img_m.group(2).strip()
                cand_list = [Path(rel)]
                if md_dir is not None:
                    cand_list.append(md_dir / rel)
                if images_dir is not None:
                    cand_list.append(images_dir / Path(rel).name)
                if frozen_images:
                    cand_list = [images_dir / Path(rel).name] if images_dir else []
                    if not any(p.is_file() for p in cand_list):
                        raise ValueError(f"审批快照中缺少图表: {rel}")
                img_p = next((c.resolve() for c in cand_list if c.exists()), None)
                if img_p is not None and img_p not in used_images:
                    used_images.add(img_p)
                    blocks.append(
                        DocBlock(line=source_line,
                            kind="image",
                            text=alt or img_p.stem,
                            image_path=img_p,
                            extra={"is_table": (alt.startswith("表") or img_p.stem.startswith("表"))},
                        )
                    )
            i += 1
            continue

        # 标题 # / ## / ### / ####
        hdr_m = re.match(r"^(#{1,4})\s+(.+)$", stripped)
        if hdr_m:
            lvl = len(hdr_m.group(1))
            title_txt = _strip_inline_markdown(hdr_m.group(2))
            # 跳过手抄补写稿的包装一级标题（若下文已含正式二级章节标题）
            if skip_draft_notes and lvl == 1 and has_h2 and any(k in title_txt for k in ("手抄", "补写稿", "草稿")):
                i += 1
                continue
            # 若存在 ## 作为主标题，将其映射为视觉一级标题，### 为二级，#### 为三级
            eff_lvl = max(1, lvl - 1) if (skip_draft_notes and has_h2 and any(k in md_text[:200] for k in ("手抄", "补写稿"))) else lvl
            blocks.append(DocBlock(line=source_line, kind="heading", text=title_txt, level=eff_lvl))
            i += 1
            continue

        # 无序列表 `- ` 或 `* `（支持两级缩进）
        ul_m = re.match(r"^(\s*)[-*+]\s+(.+)$", raw_line)
        if ul_m:
            lead_spaces = len(ul_m.group(1).expandtabs(2))
            body = _strip_inline_markdown(ul_m.group(2))
            if lead_spaces >= 2:
                blocks.append(DocBlock(line=source_line, kind="paragraph", text=body, indent=1.6, prefix="- "))
            else:
                blocks.append(DocBlock(line=source_line, kind="paragraph", text=body, indent=0.6, prefix="· "))
            i += 1
            continue

        # 有序列表 `1. `
        ol_m = re.match(r"^(\s*)(\d+\.)\s+(.+)$", raw_line)
        if ol_m:
            lead_spaces = len(ol_m.group(1).expandtabs(2))
            num_prefix = ol_m.group(2) + " "
            body = _strip_inline_markdown(ol_m.group(3))
            ind = 1.6 if lead_spaces >= 2 else 0.8
            blocks.append(DocBlock(line=source_line, kind="paragraph", text=body, indent=ind, prefix=num_prefix))
            i += 1
            continue

        # 列表项下的续行缩进文本（例如 `    最终结果：$Q_{\text{exp}} = ...$`）
        lead_spaces = len(raw_line) - len(raw_line.lstrip(" \t"))
        body = _strip_inline_markdown(stripped)
        if lead_spaces >= 2:
            blocks.append(DocBlock(line=source_line, kind="paragraph", text=body, indent=1.8))
        else:
            blocks.append(DocBlock(line=source_line, kind="paragraph", text=body, indent=2.0))
        i += 1

    return blocks
