"""
自动透视纠偏 + 浅蓝网分离 + 一体化单字/复合角标切片管线。
修复旧版复现断链：一次运行同步产出 chars_96 / chars_128 / chars_natural / natural_index.json / 质检拼图，
且索引内全部采用相对路径，搬迁目录永不失效。
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from hwlab.config import is_cjk as is_cjk_char


def detect_magenta_markers(bgr: np.ndarray) -> Optional[np.ndarray]:
    """检测四角纯品红定位靶标中心点，返回按 [TL, TR, BR, BL] 排序的 4 点坐标。"""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([135, 110, 110]), np.array([175, 255, 255]))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(mask)
    candidates = []
    img_area = bgr.shape[0] * bgr.shape[1]
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        w = stats[i, cv2.CC_STAT_WIDTH]
        h = stats[i, cv2.CC_STAT_HEIGHT]
        if area < img_area * 1e-5 or area > img_area * 0.02:
            continue
        aspect = w / max(h, 1)
        if 0.6 <= aspect <= 1.6:
            candidates.append(centroids[i])

    if len(candidates) < 4:
        return None

    h_img, w_img = bgr.shape[:2]
    corners = np.array([[0, 0], [w_img, 0], [w_img, h_img], [0, h_img]], dtype=np.float32)
    pts = np.array(candidates, dtype=np.float32)
    chosen = [pts[int(np.argmin(np.linalg.norm(pts - corner, axis=1)))] for corner in corners]
    return np.array(chosen, dtype=np.float32)


def extract_black_ink(cell_bgr: np.ndarray) -> np.ndarray:
    """仅保留中性低饱和度黑色墨水，100% 滤除浅蓝/蓝色参考线与纸底。"""
    b = cell_bgr[:, :, 0].astype(np.int16)
    r = cell_bgr[:, :, 2].astype(np.int16)
    gray = cv2.cvtColor(cell_bgr, cv2.COLOR_BGR2GRAY)
    is_ink = (gray < 185) & ((b - r) < 28)

    out = np.full_like(gray, 255)
    ink_vals = np.clip((gray.astype(np.float32) - 25.0) * (255.0 / 165.0), 0, 255).astype(np.uint8)
    out[is_ink] = ink_vals[is_ink]

    bin_mask = (out < 245).astype(np.uint8)
    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(bin_mask)
    for i in range(1, num_l):
        if stats[i, cv2.CC_STAT_AREA] <= 2:
            out[labels == i] = 255
    return out


def crop_natural_glyph(gray_img: np.ndarray, border_trim: int = 6, pad: int = 2) -> Tuple[Optional[np.ndarray], Optional[Dict[str, Any]]]:
    """紧致裁切原比例单字（不做拉伸缩放），返回 (crop_gray, geom)。"""
    h, w = gray_img.shape
    inner = gray_img[border_trim : h - border_trim, border_trim : w - border_trim]
    ch_h, ch_w = inner.shape
    ys, xs = np.where(inner < 235)
    if len(xs) < 3:
        return None, None

    x0, x1 = max(0, int(xs.min()) - pad), min(ch_w, int(xs.max()) + pad + 1)
    y0, y1 = max(0, int(ys.min()) - pad), min(ch_h, int(ys.max()) + pad + 1)
    glyph = inner[y0:y1, x0:x1]
    gh, gw = glyph.shape
    geom = {
        "w": int(gw),
        "h": int(gh),
        "box_w": int(ch_w),
        "box_h": int(ch_h),
        "rel_w": round(gw / max(ch_w, 1), 4),
        "rel_h": round(gh / max(ch_h, 1), 4),
        "rel_cy": round(((y0 + y1) / 2.0) / max(ch_h, 1), 4),
    }
    return glyph, geom


def fit_square_glyph(glyph: np.ndarray, target_size: int = 128, pad_ratio: float = 0.14) -> np.ndarray:
    """将紧致单字等比居中缩放到 target_size x target_size 白底方图。"""
    gh, gw = glyph.shape
    max_side = int(target_size * (1.0 - 2.0 * pad_ratio))
    scale = min(max_side / max(gw, 1), max_side / max(gh, 1))
    nw = max(1, int(round(gw * scale)))
    nh = max(1, int(round(gh * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(glyph, (nw, nh), interpolation=interp)

    canvas = np.full((target_size, target_size), 255, dtype=np.uint8)
    ox = (target_size - nw) // 2
    oy = (target_size - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized
    return canvas


def safe_token_code(token: str, kind: str, variant_idx: int) -> str:
    if kind == "char" and len(token) == 1:
        return f"U{ord(token):04X}_v{variant_idx}"
    digest = hashlib.md5(token.encode("utf-8")).hexdigest()[:8].upper()
    safe_label = re.sub(r"[^A-Za-z0-9]+", "_", token).strip("_")[:16]
    return f"CMP_{safe_label}_{digest}_v{variant_idx}"


def extract_all_sheets(
    template_manifest_path: Path,
    filled_sheets_dir: Path,
    dataset_dir: Path,
) -> Dict[str, Any]:
    """
    从 filled_sheets_dir 自动匹配所有 sheet_XX 图片，一次性产出：
      - chars_96/（训练用）
      - chars_128/（归档用）
      - chars_natural/ + natural_index.json（排版直出用，含普通字符与复合角标）
      - previews/preview_sheet_XX.png（10x5 质检拼图）
      - dataset_manifest.json
    """
    template_manifest_path = Path(template_manifest_path)
    filled_sheets_dir = Path(filled_sheets_dir)
    dataset_dir = Path(dataset_dir)

    with open(template_manifest_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    out_128 = dataset_dir / "chars_128"
    out_96 = dataset_dir / "chars_96"
    out_nat = dataset_dir / "chars_natural"
    out_cmp = out_nat / "compounds"
    out_prev = dataset_dir / "previews"
    for d in (out_128, out_96, out_nat, out_cmp, out_prev):
        d.mkdir(parents=True, exist_ok=True)

    dst_w = int(meta["canvas"]["width"])
    dst_h = int(meta["canvas"]["height"])
    dst_pts = np.array(meta["markers"], dtype=np.float32)
    cols = int(meta["grid"]["cols"])
    rows = int(meta["grid"]["rows"])
    sheets_by_id = {s["id"]: s for s in meta["sheets"]}

    img_files: List[Path] = []
    for ext in ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.webp"):
        img_files.extend(filled_sheets_dir.glob(ext))
    img_files = sorted(set(img_files))

    if not img_files:
        raise FileNotFoundError(f"未在 {filled_sheets_dir} 中发现已书写的采集表图片。")

    variant_counter: Dict[Tuple[str, str], int] = {}
    records: List[Dict[str, Any]] = []
    natural_chars: Dict[str, List[Dict[str, Any]]] = {}
    natural_compounds: Dict[str, List[Dict[str, Any]]] = {}
    hanzi_heights: List[int] = []
    box_h_ref = 204

    for img_path in img_files:
        m = re.search(r"sheet_0*(\d+)", img_path.name, re.IGNORECASE)
        if not m:
            print(f"[Extractor] 跳过未命名 sheet_XX 的文件: {img_path.name}")
            continue
        sid = f"sheet_{int(m.group(1)):02d}"
        if sid not in sheets_by_id:
            print(f"[Extractor] 跳过清单中未定义的页码 {sid}: {img_path.name}")
            continue
        sheet = sheets_by_id[sid]

        bgr = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            print(f"[Extractor] 无法解码图片: {img_path}")
            continue

        src_pts = detect_magenta_markers(bgr)
        if src_pts is not None:
            H, _ = cv2.findHomography(src_pts, dst_pts)
            aligned = cv2.warpPerspective(bgr, H, (dst_w, dst_h), borderValue=(255, 255, 255))
            print(f"[{sid}] 四角品红靶标自动透视校正成功: {img_path.name}")
        else:
            aligned = cv2.resize(bgr, (dst_w, dst_h), interpolation=cv2.INTER_AREA)
            print(f"[{sid}] 未检出全部四角靶标，已退回整图缩放对齐: {img_path.name}")

        preview_cells: List[np.ndarray] = []
        extracted = 0
        for cell in sheet["cells"]:
            x0, y0, x1, y1 = cell["write_box"]
            kind = cell.get("kind", "char")
            token = cell.get("token", cell.get("char", ""))
            patch = aligned[y0:y1, x0:x1]
            ink = extract_black_ink(patch)
            nat_glyph, geom = crop_natural_glyph(ink)
            if nat_glyph is None or geom is None:
                preview_cells.append(np.full((128, 128), 240, dtype=np.uint8))
                continue

            box_h_ref = geom["box_h"]
            key_pair = (kind, token)
            variant_counter[key_pair] = variant_counter.get(key_pair, 0) + 1
            v_idx = variant_counter[key_pair]
            code = safe_token_code(token, kind, v_idx)

            g128 = fit_square_glyph(nat_glyph, target_size=128)
            g96 = fit_square_glyph(nat_glyph, target_size=96)

            if kind == "compound":
                nat_path = out_cmp / f"{code}.png"
                Image.fromarray(nat_glyph).save(nat_path)
                rel_nat = nat_path.relative_to(out_nat).as_posix()
                natural_compounds.setdefault(token, []).append({
                    "file": rel_nat,
                    "w": geom["w"],
                    "h": geom["h"],
                    "rel_cy": geom["rel_cy"],
                    "sheet": sid,
                })
                preview_cells.append(g128)
                extracted += 1
                continue

            p128 = out_128 / f"{code}.png"
            p96 = out_96 / f"{code}.png"
            pnat = out_nat / f"{code}.png"
            Image.fromarray(g128).save(p128)
            Image.fromarray(g96).save(p96)
            Image.fromarray(nat_glyph).save(pnat)

            if is_cjk_char(token):
                hanzi_heights.append(geom["h"])

            natural_chars.setdefault(token, []).append({
                "file": pnat.relative_to(out_nat).as_posix(),
                "w": geom["w"],
                "h": geom["h"],
                "rel_cy": geom["rel_cy"],
                "sheet": sid,
            })
            records.append({
                "char": token,
                "unicode": f"U+{ord(token):04X}" if len(token) == 1 else token,
                "variant": v_idx,
                "sheet": sid,
                "cell_index": cell["index"],
                "geom": {
                    "rel_w": geom["rel_w"],
                    "rel_h": geom["rel_h"],
                    "rel_cy": geom["rel_cy"],
                },
                "file_128": p128.relative_to(dataset_dir).as_posix(),
                "file_96": p96.relative_to(dataset_dir).as_posix(),
                "file_natural": pnat.relative_to(dataset_dir).as_posix(),
            })
            preview_cells.append(g128)
            extracted += 1

        # 补足空位拼装质检图
        total_slots = cols * rows
        while len(preview_cells) < total_slots:
            preview_cells.append(np.full((128, 128), 248, dtype=np.uint8))
        rows_img = []
        for r in range(rows):
            row_tiles = [
                cv2.copyMakeBorder(preview_cells[r * cols + c], 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=180)
                for c in range(cols)
            ]
            rows_img.append(np.hstack(row_tiles))
        prev_path = out_prev / f"preview_{sid}.png"
        Image.fromarray(np.vstack(rows_img)).save(prev_path)
        print(f"[{sid}] 成功切出 {extracted}/{len(sheet['cells'])} 格，质检图: {prev_path}")

    median_hanzi_h = float(np.median(hanzi_heights)) if hanzi_heights else 110.0
    natural_index = {
        "version": 2,
        "median_hanzi_h": round(median_hanzi_h, 2),
        "box_h": int(box_h_ref),
        "chars": natural_chars,
        "compounds": natural_compounds,
    }
    nat_index_path = out_nat / "natural_index.json"
    with open(nat_index_path, "w", encoding="utf-8") as f:
        json.dump(natural_index, f, ensure_ascii=False, indent=2)

    manifest_path = dataset_dir / "dataset_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    summary = {
        "total_chars": len(records),
        "unique_chars": len(natural_chars),
        "unique_compounds": len(natural_compounds),
        "median_hanzi_h": round(median_hanzi_h, 2),
        "natural_index_path": str(nat_index_path),
    }
    print(f"[Extractor] 完成！共提取 {len(records)} 个单字（{len(natural_chars)} 唯一字符，{len(natural_compounds)} 复合角标），汉字中位高 {median_hanzi_h:.1f} px")
    return summary
