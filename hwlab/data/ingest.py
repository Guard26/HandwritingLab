"""
Agent 智能建夹与图片资产自动归类模块 (Workspace & Smart Asset Ingest)

配合多模态 Agent（Antigravity / Codex / Claude / DeepSeek）实现“扔进一堆图 -> 自动建好文件夹 -> 视觉识别分类 -> 规范命名归档”：
1. create_workspace(): 一键创建规范实验/文档工作区目录树（raw_photos / figures / reports / output）；
2. inspect_image_hint(): 零 VLM 成本的本地图像特征初判（检测四角品红靶标 -> 100% 识别已写采字表；结合长宽比、白底占比提示 paper_template / figure / raw_data）；
3. ingest_asset(): 按 Agent 视觉确认后的类别，安全复制/移动并规范命名落盘到对应标准目录。
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from hwlab.config import personal_home
from hwlab.config import ProfileConfig
from hwlab.data.extractor import detect_magenta_markers

VALID_CATEGORIES = ("filled_sheet", "paper_template", "figure", "table", "raw_data", "handout")


def create_workspace(base_dir: Path, name: str) -> Dict[str, Any]:
    """创建规范化单次实验/文档工作区目录结构。"""
    safe_name = re.sub(r'[<>:"/\\|?*]+', "_", name).strip()
    if not safe_name.rstrip(". "):
        raise ValueError("工作区名称不能为空。")
    ws_dir = Path(base_dir).resolve() / safe_name
    subdirs = {
        "raw_photos": ws_dir / "raw_photos",
        "figures": ws_dir / "figures",
        "reports": ws_dir / "reports",
        "output": ws_dir / "output",
    }
    for d in subdirs.values():
        d.mkdir(parents=True, exist_ok=True)

    meta_path = ws_dir / "workspace.json"
    meta = {
        "name": safe_name,
        "workspace_dir": str(ws_dir),
        "subdirs": {k: str(v) for k, v in subdirs.items()},
    }
    if not meta_path.exists():
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def inspect_image_hint(img_path: Path) -> Dict[str, Any]:
    """
    本地轻量启发式预判图片类型（供 Agent 结合自身多模态视觉能力快速分类）：
    - 检出 4 个品红定位靶标 -> 高置信度 `filled_sheet`
    - 竖版高分辨率纯白纸（aspect ~ 0.65~0.76, 白底 > 80%）-> 提示 `paper_template`
    - 横版纯白底高清图（白底 > 75%）-> 提示 `figure` 或 `table`
    - 其他自然光照/非纯白底 -> 提示 `raw_data`（如实验数据手写拍照、示波器拍屏）
    """
    img_path = Path(img_path).resolve()
    if not img_path.exists():
        raise FileNotFoundError(f"图片不存在: {img_path}")

    bgr = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        return {"path": str(img_path), "readable": False, "hint": "unknown"}

    h, w = bgr.shape[:2]
    aspect = round(w / max(h, 1), 3)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    white_ratio = round(float((gray > 235).mean()), 3)
    has_markers = detect_magenta_markers(bgr) is not None

    # 从文件名尝试提取 sheet_XX
    sheet_m = re.search(r"sheet_0*(\d+)", img_path.name, re.IGNORECASE)
    sheet_guess = f"sheet_{int(sheet_m.group(1)):02d}" if sheet_m else None

    if has_markers:
        hint = "filled_sheet"
        confidence = "high"
        reason = "检测到四角品红透视定位靶标，属于标准手写采字表"
    elif 0.62 <= aspect <= 0.78 and white_ratio >= 0.78 and h >= 1400:
        hint = "paper_template"
        confidence = "medium"
        reason = "高分辨率竖版白底纸张（接近 A4 比例），疑似空白报告纸模板"
    elif white_ratio >= 0.72 and aspect > 0.85:
        hint = "figure"
        confidence = "medium"
        reason = "横版高白底图像，疑似曲线图或三线表 PNG"
    else:
        hint = "raw_data"
        confidence = "low"
        reason = "自然光照或仪器界面图像，疑似原始实验数据照片/示波器拍屏，建议由 Agent 视觉确认"

    return {
        "path": str(img_path),
        "filename": img_path.name,
        "readable": True,
        "width": w,
        "height": h,
        "aspect": aspect,
        "white_ratio": white_ratio,
        "has_magenta_markers": has_markers,
        "sheet_id_guess": sheet_guess,
        "hint_category": hint,
        "confidence": confidence,
        "reason": reason,
    }


def ingest_asset(
    src_path: Path,
    category: str,
    profile: ProfileConfig,
    workspace_dir: Optional[Path] = None,
    sheet_id: Optional[str] = None,
    target_name: Optional[str] = None,
    move: bool = False,
) -> Dict[str, Any]:
    """
    将用户发来的单张图片按规范分类归档到目标文件夹。
    category:
      - filled_sheet   -> local/filled_sheets/sheet_XX.<ext>
      - paper_template -> local/papers/<target_name or stem>.<ext>
      - figure / table -> <workspace_dir>/figures/ (或 local/output/figures/)
      - raw_data / handout -> <workspace_dir>/raw_photos/ (或 local/output/raw_photos/)
    """
    src_path = Path(src_path).resolve()
    if not src_path.exists():
        raise FileNotFoundError(f"源文件不存在: {src_path}")
    if category not in VALID_CATEGORIES:
        raise ValueError(f"不支持的分类 '{category}'，可选: {VALID_CATEGORIES}")

    ext = src_path.suffix.lower() or ".png"
    next_action = ""

    if category == "filled_sheet":
        dst_dir = profile.paths.filled_sheets_dir
        dst_dir.mkdir(parents=True, exist_ok=True)
        if sheet_id:
            m = re.search(r"(\d+)", str(sheet_id))
            sid = f"sheet_{int(m.group(1)):02d}" if m else sheet_id
        else:
            m = re.search(r"sheet_0*(\d+)", src_path.name, re.IGNORECASE)
            if m:
                sid = f"sheet_{int(m.group(1)):02d}"
            else:
                # 取已有最大编号 + 1，防止存在缺号（如 sheet_01, sheet_03）时覆盖原文件
                max_num = 0
                for ex in dst_dir.glob("sheet_*.*"):
                    em = re.search(r"sheet_0*(\d+)", ex.name, re.IGNORECASE)
                    if em:
                        max_num = max(max_num, int(em.group(1)))
                sid = f"sheet_{max_num + 1:02d}"
        dst_path = dst_dir / f"{sid}{ext}"
        next_action = "可运行 `hwlab sheet extract` 自动透视纠偏并切片入库"

    elif category == "paper_template":
        dst_dir = personal_home(profile.project_root) / "papers"
        dst_dir.mkdir(parents=True, exist_ok=True)
        stem = re.sub(r'[<>:"/\\|?*]+', "_", (target_name or src_path.stem)).strip()
        dst_path = dst_dir / f"{stem}{ext}"
        next_action = "可在 configs/papers/ 中新增或绑定对应 YAML 版心与页眉坐标配置"

    else:
        base = Path(workspace_dir).resolve() if workspace_dir else profile.paths.output_dir
        figure = category in ("figure", "table")
        dst_dir = base / ("figures" if figure else "raw_photos")
        if dst_dir.resolve() != dst_dir:
            raise PermissionError("归档目录不能重定向")
        dst_dir.mkdir(parents=True, exist_ok=True)
        fname = target_name or src_path.name
        if Path(fname).name != fname or fname in (".", ".."):
            raise ValueError("归档名称必须为单个文件名")
        if not Path(fname).suffix:
            fname += ext
        dst_path = dst_dir / fname
        if dst_path == src_path:
            return {"source": str(src_path), "destination": str(dst_path), "category": category,
                    "operation": "register", "next_action": "请核对实验材料的分类及附页选择"}
        if dst_path.exists() or dst_path.is_symlink():
            raise FileExistsError("归档目标已存在，请使用新文件名以保留原件")
        next_action = (f"渲染报告时传入 `--images-dir {dst_dir}` 即可自动 Multiply 嵌入" if figure
                       else "请核对实验材料的分类及附页选择")

    if move:
        shutil.move(str(src_path), str(dst_path))
    else:
        shutil.copy2(str(src_path), str(dst_path))

    return {
        "source": str(src_path),
        "destination": str(dst_path),
        "category": category,
        "operation": "move" if move else "copy",
        "next_action": next_action,
    }
