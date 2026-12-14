"""
HandwritingLab 统一应用服务层 (Application Facade / Single Source of Truth)

将全部高层业务编排逻辑收拢于此，彻底消除 CLI / MCP / 未来 Phase 3 FastAPI 之间的代码重复与参数漂移：
  - run_doctor
  - run_create_workspace
  - run_ingest_image
  - run_generate_sheet
  - run_extract_sheets
  - run_sheet_coverage
  - run_train
  - run_render_markdown
  - run_build_qa_sheet
  - run_repair_glyphs
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
import random
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Tuple, Union

from PIL import Image

from hwlab import __version__
from hwlab.config import personal_home
from hwlab.config import PaperConfig, ProfileConfig, find_system_font_path
from hwlab.data.charsets import extract_frequent_compounds_from_md
from hwlab.data.extractor import extract_all_sheets
from hwlab.data.ids_engine import get_default_ids_engine
from hwlab.data.ingest import create_workspace, ingest_asset, inspect_image_hint
from hwlab.data.template_gen import generate_templates
from hwlab.data.textbook import TextbookStore
from hwlab.glyph.pool import GlyphPool
from hwlab.glyph.normalizer import is_cjk
from hwlab.glyph.qa import FidelityScoreCache, build_qa_sheets, compute_skeleton_fidelity, repair_glyphs
from hwlab.hardware import detect_hardware, resolve_max_variants
from hwlab.model.fontdiffuser_backend import FontDiffuserBackend, render_content_char
from hwlab.render.engine import HandwrittenReportEngine, collect_document_chars
from hwlab.render.markdown_parser import parse_markdown
from hwlab.render.math_ast import checked_source, math_diagnostics
from hwlab.runtime import RuntimeStatusTracker, get_power_policy
from hwlab.storage import (
    atomic_write_json,
    atomic_write_text,
    compute_figures_stat_signature,
    file_lock,
    read_json_safe,
    save_json_with_revision,
    sha256_bytes,
    sha256_file,
    sha256_text,
)


# ===================== 常驻进程热模型缓存（Studio / MCP 免重复冷加载 + 空闲自动归还显存） =====================

class _PersistentBackendPool:
    """线程安全常驻模型缓存：连续渲染/框选修字免 3~5s 冷加载，空闲超时自动释放全部显存。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._enabled = False
        self._idle_ttl = 300.0
        self._key: Optional[Tuple[Any, ...]] = None
        self._backend: Optional[FontDiffuserBackend] = None
        self._timer: Optional[threading.Timer] = None

    def configure(self, enabled: bool, idle_ttl_seconds: float = 300.0) -> None:
        with self._lock:
            self._enabled = bool(enabled)
            self._idle_ttl = max(30.0, float(idle_ttl_seconds))
            if not self._enabled:
                self._release_locked()

    def _cancel_timer_locked(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None

    def _arm_timer_locked(self) -> None:
        self._cancel_timer_locked()
        if not self._enabled or self._backend is None:
            return
        t = threading.Timer(self._idle_ttl, self.invalidate)
        t.daemon = True
        t.start()
        self._timer = t

    def _release_locked(self) -> None:
        self._cancel_timer_locked()
        if self._backend is not None:
            try:
                self._backend.close()
            except Exception:
                pass
            self._backend = None
            self._key = None

    def invalidate(self) -> None:
        with self._lock:
            self._release_locked()

    def acquire(self, profile: ProfileConfig) -> Tuple[Optional[FontDiffuserBackend], bool]:
        """若常驻缓存已启用则返回 (shared_backend, True)，否则返回 (None, False)。"""
        with self._lock:
            if not self._enabled:
                return None, False
            self._cancel_timer_locked()
            p = profile.paths
            m = profile.model
            # 校验个人权重文件 mtime，防止用户外部替换权重后读到旧模型
            unet_st = p.personal_ckpt_dir / "unet.safetensors"
            unet_pt = p.personal_ckpt_dir / "unet.pth"
            ckpt_mtime = (
                unet_st.stat().st_mtime_ns if unet_st.exists()
                else (unet_pt.stat().st_mtime_ns if unet_pt.exists() else 0)
            )
            key = (
                str(p.personal_ckpt_dir),
                str(p.base_ckpt_dir),
                ckpt_mtime,
                m.resolution,
                m.device,
                m.precision,
                m.use_bf16,
            )
            if self._backend is not None and self._key == key:
                # 同步可能变化的轻量运行配置（如 steps / split_cfg / batch_size）
                self._backend.cfg = m
                return self._backend, True
            self._release_locked()
            be = FontDiffuserBackend(p, m)
            self._backend = be
            self._key = key
            return be, True

    def touch(self) -> None:
        with self._lock:
            self._arm_timer_locked()


_BACKEND_POOL = _PersistentBackendPool()


def enable_persistent_backend_cache(enabled: bool = True, idle_ttl_seconds: float = 300.0) -> None:
    """在常驻服务（hwlab studio / hwlab mcp）启用或关闭热模型缓存。"""
    _BACKEND_POOL.configure(enabled=enabled, idle_ttl_seconds=idle_ttl_seconds)


def invalidate_backend_cache() -> None:
    """立即卸载常驻热模型并释放显存（微调新权重后自动调用）。"""
    _BACKEND_POOL.invalidate()


def parse_repair_items(raw_items: Sequence[str]) -> List[Tuple[str, int]]:
    """解析 ['风:0', '飘:1', '武'] 为 [(char, variant_idx_1based_or_0), ...]。"""
    targets: List[Tuple[str, int]] = []
    for tok in raw_items:
        s = tok.strip()
        if not s:
            continue
        if ":" in s and len(s) > 1:
            ch_part, v_part = s.rsplit(":", 1)
            ch = ch_part.strip()
            v = int(v_part.strip()) if v_part.strip().isdigit() else 0
            if len(ch) == 1:
                targets.append((ch, v))
        else:
            for ch in s:
                targets.append((ch, 0))
    return targets


def _dir_size_mb(d: Path) -> float:
    if not d.exists():
        return 0.0
    return round(sum(f.stat().st_size for f in d.rglob("*") if f.is_file()) / (1024 * 1024), 2)


def run_status(profile_path: Optional[str] = None) -> Dict[str, Any]:
    """读取当前后台渲染/微调任务的实时进度、耗时、ETA 与硬件档位。"""
    profile = ProfileConfig.load(profile_path)
    return RuntimeStatusTracker(profile.paths.runtime_status_path).read()


def run_doctor(profile_path: Optional[str] = None) -> Dict[str, Any]:
    profile = ProfileConfig.load(profile_path)
    p = profile.paths

    hw = detect_hardware(profile.model.device, profile.model.power_mode)
    gpu_info: Dict[str, Any] = {
        "available": hw.backend in ("cuda", "xpu", "mps"),
        "backend": hw.backend,
        "tier": hw.tier,
        "name": hw.device_name if hw.backend in ("cuda", "xpu", "mps") else None,
        "vram_gb": hw.vram_total_gb,
        "vram_free_gb": hw.vram_free_gb,
        "bf16_supported": hw.bf16_supported,
        "fp16_supported": hw.fp16_supported,
        "cpu_bf16_fast": hw.cpu_bf16_fast,
        "amp_dtype": hw.amp_dtype,
        "power_mode": hw.power_mode,
        "safe_cpu_threads": hw.safe_cpu_threads,
        "recommended_batch": hw.recommended_infer_batch,
        "recommended_steps": hw.recommended_steps,
        "recommended_max_variants": hw.recommended_max_variants,
        "recommended_hanzi_mode": hw.recommended_hanzi_mode,
        "recommend_zero_finetune": hw.recommend_zero_finetune,
        "diagnostic_warning": hw.diagnostic_warning,
        "diagnostic_fix_cmd": hw.diagnostic_fix_cmd,
    }

    has_personal = (
        (p.personal_ckpt_dir / "unet.safetensors").exists()
        or (p.personal_ckpt_dir / "unet.pth").exists()
    )
    has_base_ce = (
        (p.base_ckpt_dir / "content_encoder.safetensors").exists()
        or (p.base_ckpt_dir / "content_encoder.pth").exists()
    )
    has_base_all = (
        has_base_ce
        and ((p.base_ckpt_dir / "unet.safetensors").exists() or (p.base_ckpt_dir / "unet.pth").exists())
        and ((p.base_ckpt_dir / "style_encoder.safetensors").exists() or (p.base_ckpt_dir / "style_encoder.pth").exists())
    )

    nat_chars, nat_compounds = 0, 0
    if p.natural_index_path.exists():
        nat = json.loads(p.natural_index_path.read_text(encoding="utf-8"))
        nat_chars = len(nat.get("chars", {}))
        nat_compounds = len(nat.get("compounds", {}))

    cache_meta = p.glyph_cache_dir / "cache_index.json"
    ai_cached = len(json.loads(cache_meta.read_text(encoding="utf-8"))) if cache_meta.exists() else 0

    try:
        paper_cfg = PaperConfig.load(profile.render.paper, profile.project_root)
        paper_info: Dict[str, Any] = {
            "name": paper_cfg.name,
            "background_exists": True if paper_cfg.background_image is None else paper_cfg.background_image.exists(),
            "background_image": str(paper_cfg.background_image) if paper_cfg.background_image else None,
        }
    except Exception as exc:
        paper_info = {"error": str(exc)}

    from hwlab.bootstrap import PINNED_FONTDIFFUSER_COMMIT, get_fontdiffuser_commit

    fd_commit = get_fontdiffuser_commit(p.fontdiffuser_dir)
    torch_ver = None
    try:
        import torch

        torch_ver = str(torch.__version__)
    except Exception:
        pass

    return {
        "version": __version__,
        "versions": {
            "core": __version__,
            "torch": torch_ver,
            "fontdiffuser_commit": fd_commit,
            "pinned_fontdiffuser_commit": PINNED_FONTDIFFUSER_COMMIT,
        },
        "project_root": str(profile.project_root),
        "profile_path": str(profile.profile_path),
        "hardware": hw.to_dict(),
        "gpu": gpu_info,
        "fonts": {k: find_system_font_path(k) for k in ("song", "sans", "sans_bold", "kai")},
        "models": {
            "fontdiffuser_repo": p.fontdiffuser_dir.exists(),
            "base_content_encoder": has_base_ce,
            "base_models_ready": bool(p.fontdiffuser_dir.exists() and has_base_all),
            "personal_ckpt_ready": has_personal,
            "zero_finetune_ready": bool(p.fontdiffuser_dir.exists() and has_base_all and nat_chars >= 1),
            "personal_ckpt_dir": str(p.personal_ckpt_dir),
            "personal_ckpt_mb": _dir_size_mb(p.personal_ckpt_dir),
        },
        "glyphs": {
            "natural_index_ready": p.natural_index_path.exists(),
            "natural_unique_chars": nat_chars,
            "natural_compounds": nat_compounds,
            "ai_cached_chars": ai_cached,
        },
        "paper": paper_info,
    }


def run_create_workspace(
    name: str,
    base_dir: Optional[str] = None,
    profile_path: Optional[str] = None,
    activate: bool = True,
) -> Dict[str, Any]:
    profile = ProfileConfig.load(profile_path)
    parent = Path(base_dir).resolve() if base_dir else profile.paths.output_dir
    res = create_workspace(parent, name)
    ws_dir = Path(res["workspace_dir"]).resolve()
    ws_id = _register_workspace(
        profile=profile,
        name=str(name).strip() or ws_dir.name,
        workspace_dir=ws_dir,
        activate=activate,
        project_id=_project_id(ws_dir),
    )
    return {**res, "workspace_id": ws_id, "active": bool(activate)}


def _effective_header(profile, ws):
    return {**profile.default_header, **ws.get("draft_header", {})}


def _project_header(profile, md_path):
    wid = _resolve_workspace_for_path(profile, md_path)
    ws = _load_workspace_registry(profile)["workspaces"].get(wid, {})
    return _effective_header(profile, ws)


_picker_lock = threading.Lock()
# Tk must be created and destroyed on the main thread, never a Studio worker.
_PICK_DIRECTORY = """
import json
import tkinter as tk
from tkinter.filedialog import askdirectory

window = tk.Tk()
try:
    window.withdraw()
    window.attributes("-topmost", True)
    print(json.dumps(askdirectory(parent=window, mustexist=True) or ""))
finally:
    window.destroy()
"""


def _choose_directory() -> str:
    if not _picker_lock.acquire(blocking=False):
        raise ValueError("目录选择窗口已打开，请先完成选择")
    try:
        result = subprocess.run(
            [sys.executable, "-I", "-c", _PICK_DIRECTORY],
            capture_output=True, timeout=120, check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return json.loads(result.stdout)
    except subprocess.TimeoutExpired as exc:
        raise ValueError("选择目录超时，请重试或输入完整路径") from exc
    except (OSError, subprocess.CalledProcessError, ValueError) as exc:
        raise ValueError("系统目录选择器不可用，请输入完整路径") from exc
    finally:
        _picker_lock.release()


def _project_id(root: Path) -> str:
    from uuid import UUID, uuid4

    meta = root / ".hwlab" / "project.json"
    if meta.parent.resolve() != meta.parent or meta.resolve() != meta:
        raise ValueError("项目元数据不能重定向")
    meta.parent.mkdir(exist_ok=True)
    with file_lock(meta):
        if not meta.exists():
            atomic_write_json(meta, {"project_id": uuid4().hex})
        return UUID(json.loads(meta.read_text("utf8"))["project_id"]).hex


def run_manage_workspaces(
    action: str = "list",
    workspace_id: Optional[str] = None,
    active_md: Optional[str] = None,
    profile_path: Optional[str] = None,
    directory: Optional[str] = None,
    header: Optional[Dict[str, str]] = None,
    expected_revision: Optional[int] = None,
) -> Dict[str, Any]:
    """管理与切换隔离的实验工作区（list / switch / current / bind_md）。"""
    profile = ProfileConfig.load(profile_path)
    act = str(action or "list").strip().lower()
    if act == "choose_dir":
        return {"directory": _choose_directory()}
    if act == "open":
        if not directory or not Path(directory).is_absolute():
            raise ValueError("请选择已有实验目录的绝对路径")
        root = Path(directory).resolve(strict=True)
        if not root.is_dir() or root == root.parent or root == Path.home() or _is_sensitive_system_dir(root):
            raise ValueError("请选择独立实验目录")
        _register_workspace(profile, root.name, root, project_id=_project_id(root))
    rf = _workspaces_file(profile)
    with file_lock(rf):
        reg = _load_workspace_registry(profile)
        wss = reg.setdefault("workspaces", {})

        if act == "scan":
            target_id = workspace_id or reg.get("active_workspace_id")
            if target_id and target_id not in wss:
                raise ValueError("指定实验工作区不存在或已失效")
            if target_id and _discover_raw_records(_checked_project(wss[target_id])):
                _save_workspace_registry(profile, reg, wss[target_id])
        if act == "save_header":
            ws = _checked_project(wss[workspace_id])
            if expected_revision != ws.get("header_revision", 0):
                raise ValueError("表头已更新，请重新加载后合并修改")
            if not isinstance(header, dict) or not all(isinstance(v, str) for v in header.values()):
                raise ValueError("表头格式错误")
            ws.update(draft_header=header, header_revision=expected_revision + 1)
            _save_workspace_registry(profile, reg)
            return {"header_revision": ws["header_revision"]}
        if act == "switch":
            if not workspace_id or workspace_id not in wss:
                raise KeyError(f"找不到目标实验工作区: {workspace_id}")
            _checked_project(wss[workspace_id])
            reg["active_workspace_id"] = workspace_id
            wss[workspace_id]["updated_at"] = int(time.time())
            _save_workspace_registry(profile, reg)
        elif act == "bind_md" and active_md:
            eff_id = workspace_id or reg.get("active_workspace_id")
            if eff_id and eff_id in wss:
                md_p = str(Path(active_md).expanduser().resolve())
                _resolve_workspace_for_path(profile, md_p, eff_id)
                if not Path(md_p).is_file() or Path(md_p).suffix.lower() != ".md":
                    raise ValueError("请选择已有 Markdown 报告")
                wss[eff_id]["active_md"] = md_p
                wss[eff_id]["updated_at"] = int(time.time())
                _save_workspace_registry(profile, reg)

    cur_id = reg.get("active_workspace_id")
    cur_ws = wss.get(cur_id) if cur_id else None
    ws_list = sorted(wss.values(), key=lambda x: int(x.get("updated_at") or x.get("created_at") or 0), reverse=True)
    return {"active_workspace_id": cur_id, "active_workspace": cur_ws, "workspaces": ws_list}


def run_ingest_image(
    src_path: str,
    category: Optional[str] = None,
    workspace_dir: Optional[str] = None,
    sheet_id: Optional[str] = None,
    target_name: Optional[str] = None,
    move: bool = False,
    dry_run: bool = False,
    profile_path: Optional[str] = None,
    append_to_pdf: Optional[bool] = None,
) -> Dict[str, Any]:
    profile = ProfileConfig.load(profile_path)
    src = Path(src_path).resolve()
    hint = inspect_image_hint(src)
    if dry_run or (not category and append_to_pdf is not True):
        return {"mode": "dry_run_hint", **hint}
    ws = Path(workspace_dir).resolve() if workspace_dir else None
    if append_to_pdf is not None and not isinstance(append_to_pdf, bool):
        raise ValueError("append_to_pdf 必须为布尔值")
    if append_to_pdf is True:
        category = "raw_data"
    if category in ("raw_data", "figure", "table", "handout"):
        if ws and not _resolve_workspace_for_path(profile, ws):
            if ws == ws.parent or ws == Path.home() or _is_sensitive_system_dir(ws):
                raise ValueError("请选择独立实验目录")
            ws.mkdir(parents=True, exist_ok=True)
            _register_workspace(profile, ws.name, ws, activate=False, project_id=_project_id(ws))
        with file_lock(_workspaces_file(profile)):
            reg = _load_workspace_registry(profile)
            wid = _resolve_workspace_for_path(profile, ws) if ws else reg.get("active_workspace_id")
            if wid:
                project = _checked_project(reg["workspaces"][wid])
                root = Path(project["workspace_dir"])
                if ws and root != ws:
                    raise ValueError("请指定已注册工作区根目录")
                owner = _resolve_workspace_for_path(profile, src)
                if owner and owner != wid:
                    raise PermissionError("材料属于其他实验工作区")
                target = Path(target_name or src.name)
                excluded = any(_infer_material_kind(p) == "handout" or _excluded_record_name(p)
                               for p in (src, target))
                raw = category == "raw_data" and (append_to_pdf is True or not excluded)
                selected = raw and append_to_pdf is not False
                if selected and (target.suffix or src.suffix or ".png").lower() not in _APPENDABLE_MATERIAL_EXTS:
                    raise ValueError("原始记录格式不支持追加至 PDF")
                res = ingest_asset(src, category, profile, root, sheet_id, target_name, move)
                item = _material_entry(Path(res["destination"]), "raw_data" if raw else "handout", "ingest", selected)
                _register_ingested_material(project, src, item, append_to_pdf)
                project["updated_at"] = int(time.time())
                _save_workspace_registry(profile, reg, project)
                return {"mode": "ingested", "hint": hint["hint_category"], **res,
                        "workspace_id": wid, "material": item}
    res = ingest_asset(
        src_path=src,
        category=category,
        profile=profile,
        workspace_dir=ws,
        sheet_id=sheet_id,
        target_name=target_name,
        move=move,
    )
    return {"mode": "ingested", "hint": hint["hint_category"], **res}


def run_generate_sheet(
    preset: str = "150",
    from_md: Optional[str] = None,
    compound_only: bool = False,
    top_k: int = 25,
    variants: int = 2,
    extra_chars: Optional[str] = None,
    out_dir: Optional[str] = None,
    profile_path: Optional[str] = None,
) -> Dict[str, Any]:
    profile = ProfileConfig.load(profile_path)
    dst_dir = Path(out_dir).resolve() if out_dir else profile.paths.templates_dir
    md_p = Path(from_md).resolve() if from_md else None

    extracted_compounds: List[Dict[str, Any]] = []
    if md_p is not None:
        if not md_p.exists():
            raise FileNotFoundError(f"未找到 Markdown 文件: {md_p}")
        comps = extract_frequent_compounds_from_md(md_p.read_text(encoding="utf-8-sig"), top_k=top_k)
        extracted_compounds = [{"key": c.key, "count": c.count} for c in comps]

    existing_hanzi: Optional[List[str]] = None
    if preset == "300-delta" and profile.paths.natural_index_path.exists():
        nat = json.loads(profile.paths.natural_index_path.read_text(encoding="utf-8"))
        existing_hanzi = list(nat.get("chars", {}).keys())

    manifest = generate_templates(
        out_dir=dst_dir,
        preset=preset,
        from_md=md_p,
        compound_only=compound_only,
        compound_top_k=top_k,
        compound_variants=variants,
        extra_chars=list(extra_chars) if extra_chars else None,
        existing_hanzi=existing_hanzi,
    )
    return {
        "manifest": str(manifest),
        "out_dir": str(dst_dir),
        "preset": preset,
        "compounds_extracted": extracted_compounds,
    }


def run_extract_sheets(
    manifest: Optional[str] = None,
    filled_dir: Optional[str] = None,
    dataset_dir: Optional[str] = None,
    profile_path: Optional[str] = None,
) -> Dict[str, Any]:
    profile = ProfileConfig.load(profile_path)
    m_p = Path(manifest).resolve() if manifest else profile.paths.template_manifest_path
    f_d = Path(filled_dir).resolve() if filled_dir else profile.paths.filled_sheets_dir
    d_d = Path(dataset_dir).resolve() if dataset_dir else profile.paths.dataset_dir
    return extract_all_sheets(m_p, f_d, d_d)


def run_sheet_coverage(profile_path: Optional[str] = None) -> Dict[str, Any]:
    profile = ProfileConfig.load(profile_path)
    eng = get_default_ids_engine()
    if profile.paths.natural_index_path.exists():
        nat = json.loads(profile.paths.natural_index_path.read_text(encoding="utf-8"))
        chars = list(nat.get("chars", {}).keys())
    else:
        chars = []
    return eng.evaluate_coverage(chars)


def run_train(
    steps: int = 600,
    batch_size: int = 8,
    eval_every: int = 150,
    save_all_steps: bool = False,
    power_mode: Optional[str] = None,
    profile_path: Optional[str] = None,
) -> Dict[str, Any]:
    from hwlab.model.trainer import finetune_personal_model

    profile = ProfileConfig.load(profile_path)
    if power_mode:
        profile.model.power_mode = power_mode
    # 训练前先释放可能常驻的推理模型，把全部显存让给微调训练
    invalidate_backend_cache()
    out_ckpt = finetune_personal_model(
        paths=profile.paths,
        model_cfg=profile.model,
        max_steps=steps,
        batch_size=batch_size,
        eval_every=eval_every,
        save_all_steps=save_all_steps,
    )
    invalidate_backend_cache()
    return {"ckpt_dir": str(out_ckpt), "steps": steps}


def _render_cache(profile: ProfileConfig, workspace: Optional[Path]) -> Path:
    root = workspace or profile.paths.output_dir.parent.resolve()
    cache = root / ".hwlab" / "render_cache"
    if cache.resolve() != cache:
        raise PermissionError("渲染缓存目录不能重定向")
    return cache


def run_render_markdown(
    input_md: str,
    output_pdf: Optional[str] = None,
    profile_path: Optional[str] = None,
    paper: Optional[str] = None,
    images_dir: Optional[str] = None,
    no_images: bool = False,
    keep_draft_notes: bool = False,
    start_page: int = 1,
    header_overrides: Optional[Dict[str, str]] = None,
    stroke_weight: Optional[float] = None,
    hanzi_mode: Optional[str] = None,
    style_retrieval: Optional[str] = None,
    max_variants: Optional[int] = None,
    power_mode: Optional[str] = None,
    em_body: Optional[float] = None,
    line_step: Optional[float] = None,
    dpi: Optional[float] = None,
    jpeg_quality: Optional[int] = None,
    preview_dir: Optional[str] = None,
    no_preview: bool = False,
    seed: Optional[int] = None,
    no_gpu: bool = False,
    qa_enabled: Optional[bool] = None,
    qa_dir: Optional[str] = None,
    summary_path: Optional[str] = None,
    state_path: Optional[str] = None,
    enforce_validation: Optional[bool] = None,
    require_approval: Optional[bool] = None,
    attachments: Optional[Sequence[str]] = None,
    workspace_id: Optional[str] = None,
    max_pdf_mb: Optional[float] = None,
    append_files: Optional[Sequence[str]] = None,
    append_material_ids: Optional[Sequence[str]] = None,
    no_attachments: bool = False,
) -> Dict[str, Any]:
    t_total = time.perf_counter()
    profile = ProfileConfig.load(profile_path)
    requested = _attachment_selector(attachments, append_files, append_material_ids)
    explicit = requested is not None or append_material_ids is not None
    if not isinstance(no_attachments, bool):
        raise ValueError("no_attachments 必须为布尔值")
    merge_paths: List[str] = []
    appended_files: List[str] = []

    md_path = Path(input_md).resolve()
    if not md_path.exists():
        raise FileNotFoundError(f"未找到输入 Markdown 文件: {md_path}")

    paper_cfg = PaperConfig.load(paper or profile.render.paper, profile.project_root)
    paper_tpl_path: Optional[Path] = None
    for cand_tpl in (
        Path(paper or profile.render.paper),
        profile.project_root / (paper or profile.render.paper),
        profile.project_root / "configs" / "papers" / f"{paper_cfg.name}.yaml",
    ):
        if cand_tpl.exists() and cand_tpl.is_file():
            paper_tpl_path = cand_tpl.resolve()
            break

    img_dir = Path(images_dir).resolve() if images_dir else None
    if img_dir is None and not no_images:
        for cand_name in ("figures", "output"):
            cand = md_path.parent / cand_name
            if cand.exists() and cand.is_dir():
                img_dir = cand
                break

    # 渲染前硬闸门：若显式要求或工作区已启用 ExperimentWorkflow，未通过校验/审核或产物过期直接阻断渲染
    eff_state_p: Optional[Path] = Path(state_path).resolve() if state_path else None
    report_ws = _resolve_workspace_for_path(profile, md_path, workspace_id)
    ws_root = None
    if report_ws:
        _, ws = _resolve_active_workspace(profile, workspace_id=report_ws)
        ws_root = Path(ws["workspace_dir"]).resolve()
        canonical_state = ws_root / "experiment_state.json"
        if eff_state_p and eff_state_p != canonical_state:
            raise ValueError("工作区状态文件与报告不匹配")
        eff_state_p = canonical_state
        for path in (images_dir, summary_path, output_pdf, preview_dir, qa_dir):
            if path:
                _resolve_workspace_for_path(profile, path, report_ws)
    if eff_state_p and not eff_state_p.is_file():
        raise ValueError("正式渲染需要有效的实验状态文件，请先完成实验分析与审批")
    if eff_state_p is None:
        eff_state_p = _state_for_markdown(md_path)

    eff_sum_p: Optional[Path] = Path(summary_path).resolve() if summary_path else None
    if eff_sum_p is None and (enforce_validation is True or eff_state_p is not None):
        for cand in (
            md_path.parent / "analysis_summary.json",
            md_path.parent / "output" / "analysis_summary.json",
            md_path.parent.parent / "analysis_summary.json",
        ):
            if cand.exists():
                eff_sum_p = cand
                break

    should_gate = (
        (eff_state_p is not None and eff_state_p.exists())
        or (summary_path is not None)
        or bool(enforce_validation)
    )
    project_header = _project_header(profile, md_path)
    header_info = project_header.copy()
    if header_overrides:
        header_info.update({str(k): str(v) for k, v in header_overrides.items()})

    approved_snapshot_path: Optional[Path] = None
    snapshot_figures_dir: Optional[Path] = None
    if should_gate:
        from hwlab.experiment import ExperimentWorkflow, validate_report

        if eff_state_p is not None and eff_state_p.exists():
            wf = ExperimentWorkflow.load_or_create(eff_state_p)
            recorded_summary = (wf.artifacts.get("summary") or {}).get("path")
            if recorded_summary:
                if summary_path and Path(summary_path).resolve() != Path(recorded_summary).resolve():
                    raise ValueError("指定的分析摘要与审批记录不一致")
                eff_sum_p = Path(recorded_summary).resolve()
            if no_images:
                raise ValueError("正式实验报告须保留已审图表")
            # P0 铁律：只要启用了 ExperimentWorkflow 工作区，必须强制完整校验与正式批准，严禁任何外部参数绕过
            eff_ws_for_gate = _resolve_workspace_for_path(profile, md_path, explicit_workspace_id=workspace_id)
            ws_atts, ws_raw_mats = _collect_workspace_approval_paths(
                profile,
                workspace_id=eff_ws_for_gate,
                explicit_attachments=requested,
                material_ids=append_material_ids,
                fallback_to_active=False,
                md_path=md_path,
            )
            if not eff_ws_for_gate and not _has_binding(_load_studio_session(profile), md_path):
                context = (wf.approval or {}).get("context") or {}
                if explicit and ws_atts != context.get("attachments", []):
                    raise ValueError("渲染附件及顺序须与审批清单一致")
                ws_atts = context.get("attachments", ws_atts)
                ws_raw_mats = context.get("raw_material_paths", ws_raw_mats)
            approved_snapshot_path = wf.assert_ready_for_render(
                require_validation=True,
                require_approval=True,
                md_path=md_path,
                images_dir=img_dir,
                attachments=ws_atts,
                template_path=paper_tpl_path,
                raw_material_paths=ws_raw_mats,
                header=project_header if eff_ws_for_gate else header_info,
            )
            if eff_ws_for_gate and header_info != project_header:
                raise ValueError("渲染表头与已审核的项目表头不一致，请更新表头并重新定稿")
            if not no_attachments:
                merge_paths = wf.approval["snapshot_attachments"]
                appended_files = ws_atts
            snap_fig_str = (wf.approval or {}).get("snapshot_figures_dir")
            if snap_fig_str and Path(snap_fig_str).is_dir():
                snapshot_figures_dir = Path(snap_fig_str).resolve()
            frozen_summary = approved_snapshot_path.parent / "analysis_summary.json"
            if frozen_summary.is_file():
                eff_sum_p = frozen_summary
            frozen_template = wf.approval.get("snapshot_template_path")
            if frozen_template:
                paper_cfg = PaperConfig.load(frozen_template, profile.project_root)
                if wf.approval.get("snapshot_background"):
                    paper_cfg.background_image = Path(frozen_template).parent / wf.approval["snapshot_background"]
        eff_render_img_dir = snapshot_figures_dir if approved_snapshot_path else img_dir
        val = validate_report(
            md_path=approved_snapshot_path or md_path,
            summary_path=eff_sum_p,
            profile_path=profile_path,
            images_dir=eff_render_img_dir,
            state_path=eff_state_p,
        )
        if not val["passed"]:
            raise ValueError(
                "渲染前质量与一致性审计未通过，已阻断生成手写 PDF:\n- "
                + "\n- ".join(val["errors"][:5])
            )
    else:
        eff_render_img_dir = img_dir

    if not approved_snapshot_path and explicit and not no_attachments:
        merge_paths, _ = _collect_workspace_approval_paths(
            profile, md_path=md_path, explicit_attachments=requested, material_ids=append_material_ids,
        )
        appended_files = merge_paths
    render_src_md = approved_snapshot_path or md_path
    rendered_text = checked_source(render_src_md.read_text(encoding="utf-8-sig"))
    blocks = parse_markdown(
        rendered_text,
        md_dir=render_src_md.parent,
        frozen_images=bool(approved_snapshot_path),
        images_dir=eff_render_img_dir,
        embed_images=not no_images,
        skip_draft_notes=not keep_draft_notes,
    )

    if hanzi_mode:
        profile.model.hanzi_mode = hanzi_mode
    if style_retrieval:
        profile.model.style_retrieval = style_retrieval
    if max_variants is not None:
        profile.model.max_variants = max(1, int(max_variants))
    if power_mode:
        profile.model.power_mode = power_mode

    random.seed(seed if seed is not None else profile.render.seed)
    sw = float(stroke_weight if stroke_weight is not None else profile.render.stroke_weight)
    shared_be, is_shared = _BACKEND_POOL.acquire(profile) if not no_gpu else (None, False)
    pool = GlyphPool(profile.paths, profile.model, stroke_weight=sw, backend=shared_be)

    all_chars = collect_document_chars(blocks, header_info)
    gpu_stats: Dict[str, Any] = {"generated_chars": 0, "generated_images": 0, "gpu_seconds": 0.0}
    try:
        if not no_gpu:
            gpu_stats = pool.pregenerate_missing(all_chars)

        t_cpu0 = time.perf_counter()
        engine = HandwrittenReportEngine(
            pool=pool,
            paper_cfg=paper_cfg,
            header_info=header_info,
            start_page_num=start_page,
            em_body=em_body,
            line_step=line_step,
        )
        engine.render_blocks(blocks)
        cpu_layout_sec = round(time.perf_counter() - t_cpu0, 3)

        out_pdf_p = Path(output_pdf).resolve() if output_pdf else (_render_cache(profile, ws_root) / f"{md_path.stem}_手写版.pdf")
        eff_dpi = float(dpi if dpi is not None else profile.render.dpi)
        eff_q = int(jpeg_quality if jpeg_quality is not None else profile.render.jpeg_quality)

        with file_lock(out_pdf_p):
            if output_pdf and out_pdf_p.exists():
                raise FileExistsError("指定的渲染目标已存在，请使用新文件名以保留原件")
            out_pdf_p = _unused_output_path(out_pdf_p)
            prev_p = None
            if not no_preview:
                if preview_dir:
                    prev_p = Path(preview_dir).resolve()
                    if any(prev_p.glob("page_*.png")) or (prev_p / "layout_boxes.json").exists():
                        raise FileExistsError("指定预览目录已有页面，请使用新目录")
                else:
                    out_pdf_p.parent.mkdir(parents=True, exist_ok=True)
                    prev_p = Path(tempfile.mkdtemp(prefix=f"{out_pdf_p.stem}_", suffix="_pages", dir=out_pdf_p.parent))
            body_pdf = out_pdf_p
            if merge_paths:
                cache = _render_cache(profile, ws_root)
                body_pdf = _unused_output_path(cache / f"{out_pdf_p.stem}_body.pdf")
            limit = profile.render.max_pdf_mb if max_pdf_mb is None else max_pdf_mb
            save_info = engine.save(
                body_pdf, preview_dir=prev_p, dpi=eff_dpi, jpeg_quality=eff_q,
                max_pdf_mb=limit,
                overwrite_pdf=False,
            )
            body_hash = sha256_file(body_pdf)
            save_info.update(body_pages=save_info["pages"], total_pages=save_info["pages"],
                             appended_pages=0, attachment_pages=[])
            if merge_paths:
                merged = _append_attachments_to_pdf(
                    body_pdf, out_pdf_p, merge_paths, max_pdf_mb=limit, preserve_records=True,
                )
                for entry, source in zip(merged["attachment_pages"], appended_files, strict=True):
                    entry["name"] = Path(source).name
                save_info.update(merged, pdf_path=str(out_pdf_p), size_mb=round(out_pdf_p.stat().st_size / 2**20, 2))

        qa_on = profile.render.qa_enabled if qa_enabled is None else bool(qa_enabled)
        qa_info = None
        if qa_on:
            qa_out = Path(qa_dir).resolve() if qa_dir else (out_pdf_p.parent / f"{out_pdf_p.stem}_qa")
            if qa_out.resolve() != qa_out:
                raise PermissionError("质检目录不能重定向")
            qa_info = build_qa_sheets(pool, all_chars, out_dir=qa_out)
    finally:
        if is_shared:
            _BACKEND_POOL.touch()
        elif pool.backend is not None:
            pool.backend.close()

    res = {
        **save_info,
        "rendered_hash": sha256_text(rendered_text),
        "body_pdf_path": str(body_pdf),
        "appended_files": appended_files,
        "pdf_hash": sha256_file(out_pdf_p) if merge_paths else body_hash,
        "body_hash": body_hash,
        "approval_hash": wf.approval["approval_hash"] if approved_snapshot_path else None,
        "state_path": str(eff_state_p) if approved_snapshot_path else None,
        "input_md": str(md_path),
        "paper": paper_cfg.name,
        "stroke_weight": sw,
        "header": header_info,
        "blocks_count": len(blocks),
        "images_embedded": sum(1 for b in blocks if b.kind == "image"),
        "gpu_stats": gpu_stats,
        "cpu_layout_seconds": cpu_layout_sec,
        "total_seconds": round(time.perf_counter() - t_total, 3),
        "norm_cache_entries": len(pool._norm_cache),
        "qa_enabled": qa_on,
        "qa_info": qa_info,
    }
    _save_studio_session(profile, res, prev_p)
    return res


def run_preview_markdown(
    input_md: str,
    output_pdf: Optional[str] = None,
    profile_path: Optional[str] = None,
    paper: Optional[str] = None,
    images_dir: Optional[str] = None,
    no_images: bool = False,
    start_page: int = 1,
    header_overrides: Optional[Dict[str, str]] = None,
    stroke_weight: Optional[float] = None,
    hanzi_mode: Optional[str] = None,
    style_retrieval: Optional[str] = None,
    max_variants: Optional[int] = None,
    power_mode: Optional[str] = None,
    seed: Optional[int] = None,
    no_gpu: bool = True,
    max_pdf_mb: Optional[float] = None,
    workspace_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    未审批前的只读草稿预览渲染（强制生成 `<stem>_draft_preview.pdf`，绝不覆盖正式 PDF 也不污染工作区正式记录）。
    """
    profile = ProfileConfig.load(profile_path)
    md_path = Path(input_md).resolve()
    workspace_id = _resolve_workspace_for_path(profile, md_path, workspace_id)
    ws_root = None
    if workspace_id:
        _, ws = _resolve_active_workspace(profile, workspace_id)
        ws_root = Path(ws["workspace_dir"])
    draft_dir = _render_cache(profile, ws_root) / "drafts"
    if workspace_id:
        for path in (images_dir, output_pdf or draft_dir):
            if path:
                _resolve_workspace_for_path(profile, path, workspace_id)
    if not md_path.exists():
        raise FileNotFoundError(f"未找到待预览 Markdown 文件: {md_path}")
    paper_cfg = PaperConfig.load(paper or profile.render.paper, profile.project_root)
    img_dir = Path(images_dir).resolve() if images_dir else None
    if img_dir is None and not no_images:
        for cand_name in ("figures", "output"):
            cand = md_path.parent / cand_name
            if cand.exists() and cand.is_dir():
                img_dir = cand
                break

    header_info = _project_header(profile, md_path)
    if header_overrides:
        header_info.update({str(k): str(v) for k, v in header_overrides.items()})
    header_info["note"] = "[草稿预览·未经最终审核]"

    blocks = parse_markdown(
        checked_source(md_path.read_text(encoding="utf-8-sig")),
        md_dir=md_path.parent,
        images_dir=img_dir,
        embed_images=not no_images,
        skip_draft_notes=False,
    )
    if hanzi_mode:
        profile.model.hanzi_mode = hanzi_mode
    if style_retrieval:
        profile.model.style_retrieval = style_retrieval
    if max_variants is not None:
        profile.model.max_variants = max(1, int(max_variants))
    if power_mode:
        profile.model.power_mode = power_mode

    random.seed(seed if seed is not None else profile.render.seed)
    sw = float(stroke_weight if stroke_weight is not None else profile.render.stroke_weight)
    shared_be, is_shared = _BACKEND_POOL.acquire(profile) if not no_gpu else (None, False)
    pool = GlyphPool(profile.paths, profile.model, stroke_weight=sw, backend=shared_be)
    all_chars = collect_document_chars(blocks, header_info)
    try:
        if not no_gpu:
            pool.pregenerate_missing(all_chars)
        engine = HandwrittenReportEngine(pool=pool, paper_cfg=paper_cfg, header_info=header_info, start_page_num=start_page)
        engine.render_blocks(blocks)
        if output_pdf:
            raw_out = Path(output_pdf).resolve()
            out_pdf_p = raw_out if raw_out.stem.endswith("_draft_preview") else (raw_out.parent / f"{raw_out.stem}_draft_preview.pdf")
        else:
            out_pdf_p = draft_dir / f"{md_path.stem}_draft_preview.pdf"
        with file_lock(out_pdf_p):
            out_pdf_p = _unused_output_path(out_pdf_p, stem_suffix="_draft_preview")
            out_pdf_p.parent.mkdir(parents=True, exist_ok=True)
            prev_p = Path(tempfile.mkdtemp(prefix=f"{out_pdf_p.stem}_", suffix="_draft_preview_pages", dir=out_pdf_p.parent))
            save_info = engine.save(
                out_pdf_p, preview_dir=prev_p, dpi=profile.render.dpi, jpeg_quality=profile.render.jpeg_quality,
                max_pdf_mb=profile.render.max_pdf_mb if max_pdf_mb is None else max_pdf_mb,
                overwrite_pdf=False,
            )
    finally:
        if is_shared:
            _BACKEND_POOL.touch()
        elif pool.backend is not None:
            pool.backend.close()
    return {
        **save_info,
        "is_draft_preview": True,
        "input_md": str(md_path),
        "paper": paper_cfg.name,
        "header": header_info,
    }


def run_build_qa_sheet(
    from_md: Optional[str] = None,
    chars: Optional[str] = None,
    out_dir: Optional[str] = None,
    suspect_threshold: float = 0.42,
    profile_path: Optional[str] = None,
) -> Dict[str, Any]:
    profile = ProfileConfig.load(profile_path)
    pool = GlyphPool(profile.paths, profile.model, stroke_weight=profile.render.stroke_weight)
    target_chars: List[str] = []
    if from_md:
        md_p = Path(from_md).resolve()
        blocks = parse_markdown(md_p.read_text(encoding="utf-8-sig"), embed_images=False)
        target_chars.extend(collect_document_chars(blocks, {}))
    if chars:
        target_chars.extend(list(chars))
    dst = Path(out_dir).resolve() if out_dir else (profile.paths.output_dir / "qa_sheets")
    return build_qa_sheets(pool, target_chars, out_dir=dst, suspect_threshold=suspect_threshold)


def run_repair_glyphs(
    items: Sequence[str],
    cfg_boost: float = 8.0,
    num_candidates: int = 4,
    warp_strength: float = 0.20,
    compare_out: Optional[str] = None,
    profile_path: Optional[str] = None,
) -> Dict[str, Any]:
    profile = ProfileConfig.load(profile_path)
    shared_be, is_shared = _BACKEND_POOL.acquire(profile)
    pool = GlyphPool(profile.paths, profile.model, stroke_weight=profile.render.stroke_weight, backend=shared_be)
    targets = parse_repair_items(items)
    cmp_p = Path(compare_out).resolve() if compare_out else (profile.paths.output_dir / "qa_sheets" / "repair_before_after.png")
    try:
        res = repair_glyphs(
            pool,
            targets,
            cfg_boost=cfg_boost,
            num_candidates=num_candidates,
            warp_strength=warp_strength,
            out_compare_path=cmp_p,
        )
    finally:
        if is_shared:
            _BACKEND_POOL.touch()
        elif pool.backend is not None:
            pool.backend.close()
    return res


# ===================== 实验书库与 Studio / MCP App 画布统一服务 =====================

def _session_file(profile: ProfileConfig) -> Path:
    return profile.paths.output_dir.parent / "studio_session.json"


def _workspaces_file(profile: ProfileConfig) -> Path:
    return profile.paths.output_dir.parent / "workspaces_registry.json"


def _load_studio_session(profile: ProfileConfig) -> Dict[str, Any]:
    return read_json_safe(_session_file(profile), {})


def _document_material_key(md_path: Union[str, Path]) -> str:
    return os.path.normcase(str(Path(md_path).expanduser().resolve()))


def _has_binding(session, md_path):
    return bool(md_path and _document_material_key(md_path) in (session.get("materials_by_document") or {}))


def _document_materials(session: Dict[str, Any], md_path: Optional[Union[str, Path]]) -> List[Dict[str, Any]]:
    return (session.get("materials_by_document") or {}).get(_document_material_key(md_path), []) if md_path else []


_APPENDABLE_MATERIAL_EXTS = {".pdf", ".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def _infer_material_kind(path: Path) -> str:
    name, ext = path.stem.casefold(), path.suffix.lower()
    tokens = set(re.findall(r"[a-z]+", name))
    if ext in {".ppt", ".pptx", ".doc", ".docx", ".md"} or (
        tokens & {"handout", "lecture", "textbook", "instruction", "instructions", "worksheet", "ppt", "pptx", "slides"}
        or any(word in name for word in ("讲义", "教材", "实验指导", "课件"))
    ):
        return "handout"
    if ext == ".csv" or tokens & {"raw", "signed", "readings", "transcription"} or any(
        word in name for word in ("原始数据", "原始记录", "签字", "读数")
    ):
        return "raw_data"
    return "unclassified"


def _material_entry(path: Path, kind: str, source: str, append: bool) -> Dict[str, Any]:
    from uuid import uuid4

    return {
        "id": f"mat_{uuid4().hex}", "kind": kind, "classification_source": source,
        "name": path.name, "path": str(path), "ext": path.suffix.lower(),
        "size_kb": round(path.stat().st_size / 1024, 1), "append_to_pdf": append,
    }


def _register_ingested_material(project, src, item, append_to_pdf):
    """Keep one registry entry when archiving a source that is also discoverable."""
    root = Path(project["workspace_dir"])
    dest = Path(item["path"])
    items = project.setdefault("materials", [])
    excluded = set(project.get("excluded_records", []))
    if append_to_pdf is None and os.path.normcase(str(src)) in excluded:
        item["append_to_pdf"] = False
    if src != dest and src.parent in (root, root / "Data", root / "raw_photos"):
        excluded.add(os.path.normcase(str(src)))
        project["excluded_records"] = sorted(excluded)
    for index, existing in enumerate(items):
        if Path(existing["path"]) in (src, dest):
            item["id"] = existing["id"]
            if append_to_pdf is None and not _material_view(existing)["append_to_pdf"]:
                item["append_to_pdf"] = False
            items[index] = item
            return
    items.append(item)


def _excluded_record_name(path: Path) -> bool:
    return bool(re.search(
        r"讲稿|讲解|指导书|幻灯|教案|报告|手写版|预览|输出|拟合|图表|曲线|结果图|示意图|装置图|示例|模板|"
        r"ppt|(?<![a-z])(?:slides?|output|plots?|fig(?:ure)?s?|charts?|graphs?|fit|tables?|"
        r"preview|pages?|qa|draft|report|final|template|example)(?![a-z])", path.stem.casefold()
    ))


def _discover_raw_records(ws: Dict[str, Any]) -> bool:
    """Called with the registry locked. Never infer a record from its directory alone."""
    root = Path(ws["workspace_dir"])
    items = ws.setdefault("materials", [])
    seen = {os.path.normcase(m["path"]) for m in items}
    seen.update(ws.get("excluded_records", []))
    before = len(items)
    for folder in (root / "Data", root, root / "raw_photos"):
        if not folder.is_dir() or folder.resolve() != folder:
            continue
        for path in sorted(folder.iterdir(), key=lambda p: p.name.casefold()):
            key = os.path.normcase(str(path))
            if key in seen or path.suffix.lower() not in _APPENDABLE_MATERIAL_EXTS or path.name.startswith("."):
                continue
            name = path.stem.casefold()
            if not re.search(r"原始记录|原始数据|签字|(?<![a-z])raw[_ -](?:record|data)(?![a-z])", name):
                continue
            if _infer_material_kind(path) != "raw_data" or _excluded_record_name(path):
                continue
            if path.is_file() and path.resolve() == path:
                items.append(_material_entry(path, "raw_data", "auto", True))
                seen.add(key)
    return len(items) != before


def _material_view(item: Dict[str, Any]) -> Dict[str, Any]:
    view = dict(item)
    path = Path(str(item.get("path") or ""))
    if not item.get("classification_source") and item.get("kind") != "handout":
        view["kind"] = _infer_material_kind(path)
    view["append_to_pdf"] = bool(
        view.get("append_to_pdf") and view.get("kind") == "raw_data" and path.suffix.lower() in _APPENDABLE_MATERIAL_EXTS
    )
    return view


def _check_material_classification(items: Sequence[Dict[str, Any]]) -> None:
    pending = [item.get("name") or Path(item["path"]).name for item in items if item["kind"] == "unclassified"]
    if pending:
        raise ValueError("请先确认以下材料是讲义还是原始记录：" + "、".join(pending))


def _state_for_markdown(markdown: Path) -> Optional[Path]:
    candidates = [markdown.parent / "output" / "experiment_state.json"]
    candidates.extend(parent / "experiment_state.json" for parent in markdown.parents)
    return next((path for path in candidates if path.is_file()), None)


def _load_workspace_registry(profile: ProfileConfig) -> Dict[str, Any]:
    reg = read_json_safe(_workspaces_file(profile), {"active_workspace_id": None, "workspaces": {}})
    if not isinstance(reg.get("workspaces"), dict):
        reg["workspaces"] = {}
    return reg


def _save_workspace_registry(profile: ProfileConfig, reg: Dict[str, Any], materials_ws=None) -> None:
    rf = _workspaces_file(profile)
    save_json_with_revision(rf, reg, expected_revision=None)
    if materials_ws:
        # Mirror only the legacy workspace descriptor created by create_workspace.
        meta = Path(materials_ws["workspace_dir"]) / "workspace.json"
        if meta.is_file() and meta.resolve() == meta:
            doc = read_json_safe(meta, {})
            if isinstance(doc, dict) and doc.get("workspace_dir") == materials_ws["workspace_dir"] and "subdirs" in doc:
                doc.update(materials=materials_ws["materials"], excluded_records=materials_ws.get("excluded_records", []))
                atomic_write_json(meta, doc)


def _register_workspace(
    profile: ProfileConfig,
    name: str,
    workspace_dir: Path,
    activate: bool = True,
    project_id: Optional[str] = None,
) -> str:
    rf = _workspaces_file(profile)
    ws_dir_s = str(workspace_dir.resolve())
    with file_lock(rf):
        reg = _load_workspace_registry(profile)
        wss = reg.setdefault("workspaces", {})
        for other in wss.values():
            parent = Path(other["workspace_dir"]).resolve()
            if parent != workspace_dir and (parent in workspace_dir.parents or workspace_dir in parent.parents):
                raise ValueError("实验目录不能互相嵌套")
        # 若同路径已注册则复用其 workspace_id
        existing_id = next(
            (wid for wid, w in wss.items() if str(Path(w.get("workspace_dir", "")).resolve()).lower() == ws_dir_s.lower()),
            None,
        )
        now = int(time.time())
        if existing_id:
            if project_id and wss[existing_id].get("project_id") not in (None, project_id):
                raise ValueError("目录对应的项目标识已变化，请恢复原项目或使用独立路径")
            ws_id = existing_id
            wss[ws_id]["name"] = name
            wss[ws_id]["updated_at"] = now
        else:
            ws_id = f"ws_{project_id or workspace_dir.name}"
            base_id = ws_id
            idx = 2
            while ws_id in wss:
                ws_id = f"{base_id}_{idx}"
                idx += 1
            wss[ws_id] = {
                "id": ws_id,
                "name": name,
                "workspace_dir": ws_dir_s,
                "materials": [],
                "active_md": None,
                "last_pdf": None,
                "last_preview_dir": None,
                "last_layout_boxes": None,
                "last_pages": 0,
                "created_at": now,
                "updated_at": now,
            }
        if project_id:
            wss[ws_id]["project_id"] = project_id
            _discover_raw_records(wss[ws_id])
        if activate or not reg.get("active_workspace_id"):
            reg["active_workspace_id"] = ws_id
        _save_workspace_registry(profile, reg, wss[ws_id])
    return ws_id


def _checked_project(ws):
    if ws.get("project_id"):
        meta = Path(ws["workspace_dir"]) / ".hwlab" / "project.json"
        if meta.resolve() != meta or read_json_safe(meta, {}).get("project_id") != ws["project_id"]:
            raise ValueError("项目目录已变化，请恢复原目录或打开其他项目")
    return ws


def _resolve_active_workspace(
    profile: ProfileConfig,
    workspace_id: Optional[str] = None,
    strict_explicit: bool = True,
) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
    reg = _load_workspace_registry(profile)
    wss = reg.get("workspaces") or {}
    if workspace_id is not None and str(workspace_id).strip():
        req_id = str(workspace_id).strip()
        if req_id in wss:
            return req_id, dict(_checked_project(wss[req_id]))
        if strict_explicit:
            raise ValueError(f"指定实验工作区不存在或已失效: {req_id}")
        return None, None
    act_id = reg.get("active_workspace_id")
    if act_id and act_id in wss:
        return str(act_id), dict(_checked_project(wss[act_id]))
    if wss:
        latest_id, latest_ws = max(wss.items(), key=lambda kv: int((kv[1] or {}).get("updated_at") or 0))
        return str(latest_id), dict(_checked_project(latest_ws))
    return None, None


def _resolve_workspace_for_path(
    profile: ProfileConfig,
    target_path: Optional[Union[str, Path]],
    explicit_workspace_id: Optional[str] = None,
) -> Optional[str]:
    if explicit_workspace_id:
        wid, ws = _resolve_active_workspace(profile, workspace_id=explicit_workspace_id, strict_explicit=True)
        if target_path and not Path(target_path).resolve().is_relative_to(Path(ws["workspace_dir"]).resolve()):
            raise PermissionError("文件不属于指定工作区")
        return wid
    if not target_path:
        return None
    tp = Path(target_path).expanduser().resolve()
    reg = _load_workspace_registry(profile)
    for wid, ws in (reg.get("workspaces") or {}).items():
        wd = ws.get("workspace_dir")
        if not wd:
            continue
        if tp.is_relative_to(Path(wd).resolve()):
            _checked_project(ws)
            return str(wid)
    return None


def _attachment_selector(attachments, append_files, append_material_ids):
    selectors = [v for v in (attachments, append_files, append_material_ids) if v is not None]
    if len(selectors) > 1:
        raise ValueError("请仅使用一种附件选择方式")
    if selectors and (not isinstance(selectors[0], (list, tuple)) or
                      any(not isinstance(v, (str, Path)) or not str(v).strip() for v in selectors[0])):
        raise ValueError("附件路径或材料 ID 必须为非空字符串列表")
    return append_files if append_files is not None else attachments


def _collect_workspace_approval_paths(
    profile: ProfileConfig,
    workspace_id: Optional[str] = None,
    explicit_attachments: Optional[Sequence[str]] = None,
    fallback_to_active: bool = False,
    md_path: Optional[Path] = None,
    material_ids: Optional[Sequence[str]] = None,
    approval_items: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[List[str], List[str]]:
    ws: Optional[Dict[str, Any]] = None
    if workspace_id or fallback_to_active:
        _, ws = _resolve_active_workspace(profile, workspace_id=workspace_id, strict_explicit=bool(workspace_id))
    if approval_items is not None:
        stored = approval_items
    elif ws is not None:
        stored = ws.get("materials")
    else:
        stored = _document_materials(_load_studio_session(profile), md_path)
    mats = [_material_view(item) for item in stored or []]
    _check_material_classification(mats)
    raw_paths: List[str] = []
    att_paths: List[str] = []
    seen_raw: set[str] = set()
    seen_att: set[str] = set()
    allowed_att_keys: set[str] = set()
    for m in mats or []:
        mp = str(m.get("path") or "").strip()
        if not mp or not Path(mp).is_file():
            raise ValueError(f"登记材料已丢失：{m.get('name') or Path(mp).name}。请恢复文件或移除后重新定稿。")
        rp = str(Path(mp).resolve())
        if Path(mp) != Path(rp):
            raise PermissionError("已登记材料路径不能重定向")
        if rp not in seen_raw:
            seen_raw.add(rp)
            raw_paths.append(rp)
        if m.get("append_to_pdf"):
            allowed_att_keys.add(os.path.normcase(rp))
            if rp not in seen_att:
                seen_att.add(rp)
                att_paths.append(rp)
    if material_ids is not None:
        by_id = {m["id"]: m["path"] for m in mats if m.get("id") and m.get("append_to_pdf")}
        if any(mid not in by_id for mid in material_ids):
            raise PermissionError("附件材料不属于当前工作区或未勾选追加至 PDF")
        explicit_attachments = [by_id[mid] for mid in material_ids]
    if explicit_attachments is not None:
        checked_atts: List[str] = []
        seen_exp: set[str] = set()
        for ap in explicit_attachments:
            p = Path(ap).expanduser().resolve()
            if not (p.exists() and p.is_file()):
                raise FileNotFoundError(f"附件已丢失: {p.name}")
            sp = str(p)
            if p.suffix.lower() not in _APPENDABLE_MATERIAL_EXTS:
                raise ValueError(f"附件格式不受支持: {p.name}")
            if _resolve_workspace_for_path(profile, p) not in (None, workspace_id):
                raise PermissionError("附件属于其他实验工作区")
            if (ws is not None or mats or approval_items is not None) and os.path.normcase(sp) not in allowed_att_keys:
                raise PermissionError(f"拒绝未在当前工作区登记或未勾选追加的附件路径: {p.name}")
            if sp not in seen_exp:
                seen_exp.add(sp)
                checked_atts.append(sp)
        if (ws is not None or mats) and checked_atts != att_paths:
            if approval_items is None:
                raise ValueError("附件列表与工作区勾选顺序不一致")
            # Stage the approved selection for Studio. Publish only after approval succeeds.
            by_path = {str(Path(m["path"]).resolve()): m for m in approval_items}
            for path, item in by_path.items():
                item["append_to_pdf"] = path in checked_atts
            raw_paths = checked_atts + [path for path in raw_paths if path not in checked_atts]
            approval_items[:] = [by_path[path] for path in raw_paths]
        att_paths = checked_atts
    return att_paths, raw_paths


def _save_studio_session(profile: ProfileConfig, render_res: Dict[str, Any], preview_dir: Optional[Path]) -> None:
    sf = _session_file(profile)
    with file_lock(sf):
        cur = _load_studio_session(profile)
        recent = [x for x in cur.get("recent_mds", []) if x != render_res.get("input_md")]
        if render_res.get("input_md"):
            recent.insert(0, str(render_res["input_md"]))
        if cur.get("last_pdf") and cur.get("last_md"):
            key = os.path.normcase(str(Path(cur["last_pdf"]).resolve()))
            prior = {
                k: cur.get(k) for k in ("last_pdf", "last_md", "last_pdf_hash", "last_state_path", "last_approval_hash",
                                        "body_pdf_path", "body_hash", "appended_files")
            }
            receipts = cur.setdefault("pdf_receipts", {})
            receipts[key] = prior
            if prior["body_pdf_path"]:
                receipts[os.path.normcase(prior["body_pdf_path"])] = prior
        cur.update(
            {
                "rendered_hash": render_res["rendered_hash"],
                "render_seconds": render_res["total_seconds"],
                "last_md": render_res.get("input_md"),
                "last_pdf": render_res.get("pdf_path"),
                "last_pdf_hash": render_res["pdf_hash"],
                "body_pdf_path": render_res["body_pdf_path"],
                "body_hash": render_res["body_hash"],
                "appended_files": render_res["appended_files"],
                "last_approval_hash": render_res.get("approval_hash"),
                "last_state_path": render_res.get("state_path"),
                "last_preview_dir": str(preview_dir) if preview_dir else None,
                "last_layout_boxes": render_res.get("layout_boxes_path"),
                "last_pages": render_res.get("pages", 0),
                "last_paper": render_res.get("paper"),
                "last_stroke_weight": render_res.get("stroke_weight", profile.render.stroke_weight),
                "last_header": render_res.get("header", profile.default_header),
                "updated_at": int(time.time()),
                "recent_mds": recent[:12],
            }
        )
        atomic_write_json(sf, cur)

    # 若渲染产物属于某个已注册工作区，则隔离同步该工作区记录
    rf = _workspaces_file(profile)
    in_md_str = str(Path(render_res["input_md"]).resolve()) if render_res.get("input_md") else ""
    with file_lock(rf):
        reg = _load_workspace_registry(profile)
        wss = reg.get("workspaces") or {}
        target_id = None
        if in_md_str:
            for wid, w in wss.items():
                ws_dir = Path(w.get("workspace_dir", "")).resolve()
                try:
                    if Path(in_md_str).is_relative_to(ws_dir):
                        target_id = wid
                        break
                except ValueError:
                    continue
        if target_id and target_id in wss:
            w = wss[target_id]
            if in_md_str:
                w["active_md"] = in_md_str
            w.update(rendered_md=in_md_str, rendered_hash=render_res["rendered_hash"],
                     render_seconds=render_res["total_seconds"])
            w["last_pdf"] = render_res.get("pdf_path")
            w["last_preview_dir"] = str(preview_dir) if preview_dir else None
            w["last_approval_hash"] = render_res.get("approval_hash")
            w["last_pdf_hash"] = render_res["pdf_hash"]
            w["body_pdf_path"] = render_res["body_pdf_path"]
            w["body_hash"] = render_res["body_hash"]
            w["last_layout_boxes"] = render_res.get("layout_boxes_path")
            w["last_pages"] = render_res.get("pages", 0)
            w["last_header"] = render_res.get("header")
            w["last_paper"] = render_res.get("paper")
            w["updated_at"] = int(time.time())
            _save_workspace_registry(profile, reg)


def _list_available_papers(profile: ProfileConfig) -> List[Dict[str, str]]:
    pdir = profile.project_root / "configs" / "papers"
    items: List[Dict[str, str]] = []
    if pdir.exists():
        for yp in sorted(pdir.glob("*.yaml")):
            try:
                cfg = PaperConfig.load(yp, profile.project_root)
                items.append({"name": cfg.name, "description": cfg.description, "path": str(yp)})
            except Exception:
                continue
    return items


def _discover_recent_markdowns(
    profile: ProfileConfig,
    extra: Optional[Sequence[str]] = None,
    workspace_dir: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    seen = set()
    cands: List[Path] = []
    for raw in (extra or []):
        if not raw:
            continue
        p = Path(raw)
        if workspace_dir and not p.resolve().is_relative_to(workspace_dir):
            continue
        if p.exists() and p.is_file() and str(p.resolve()) not in seen:
            seen.add(str(p.resolve()))
            cands.append(p.resolve())
    # 当已激活某个实验工作区时，优先严格只在该工作区内部发现 Markdown，杜绝串入别的实验草稿！
    if workspace_dir is not None and workspace_dir.exists():
        scan_roots = [workspace_dir]
    else:
        scan_roots = [profile.paths.output_dir, personal_home(profile.project_root)]
    for root in scan_roots:
        if not root.exists():
            continue
        drafts = (p for p in root.rglob("*.md") if not any(part.startswith(".approved_snapshot") for part in p.parts))
        for p in sorted(drafts, key=lambda x: x.stat().st_mtime, reverse=True)[:16]:
            rp = p.resolve()
            if workspace_dir and not rp.is_relative_to(workspace_dir):
                continue
            if str(rp) not in seen and p.name.lower() not in ("readme.md",):
                seen.add(str(rp))
                cands.append(rp)
    return [
        {
            "path": str(p),
            "name": p.name,
            "parent": p.parent.name,
            "mtime": int(p.stat().st_mtime),
        }
        for p in cands[:16]
    ]


def run_import_textbook(
    pdf_path: str,
    title: Optional[str] = None,
    copy_file: bool = True,
    profile_path: Optional[str] = None,
) -> Dict[str, Any]:
    profile = ProfileConfig.load(profile_path)
    store = TextbookStore(profile.paths.textbooks_dir)
    return store.import_pdf(pdf_path, title=title, copy_file=copy_file)


def run_list_textbooks(include_chapters: bool = False, profile_path: Optional[str] = None) -> Dict[str, Any]:
    profile = ProfileConfig.load(profile_path)
    store = TextbookStore(profile.paths.textbooks_dir)
    return {"books": store.list_books(include_chapters=include_chapters)}


def run_search_textbook(
    query: str = "",
    book_id: Optional[str] = None,
    limit: int = 120,
    profile_path: Optional[str] = None,
) -> Dict[str, Any]:
    profile = ProfileConfig.load(profile_path)
    store = TextbookStore(profile.paths.textbooks_dir)
    books = store.list_books(include_chapters=False)
    hits = store.search_chapters(query=query, book_id=book_id, limit=limit) if books else []
    return {"query": query, "books": books, "hits": hits}


def run_extract_textbook_chapter(
    query: Optional[str] = None,
    book_id: Optional[str] = None,
    start_page: Optional[int] = None,
    end_page: Optional[int] = None,
    out_dir: Optional[str] = None,
    dpi: int = 160,
    profile_path: Optional[str] = None,
) -> Dict[str, Any]:
    profile = ProfileConfig.load(profile_path)
    store = TextbookStore(profile.paths.textbooks_dir)
    return store.extract_pages(
        book_id=book_id,
        start_page=start_page,
        end_page=end_page,
        query=query,
        out_dir=out_dir,
        dpi=dpi,
    )


def run_get_textbook_page_preview(
    page_num: int,
    book_id: Optional[str] = None,
    dpi: int = 100,
    profile_path: Optional[str] = None,
) -> Dict[str, Any]:
    profile = ProfileConfig.load(profile_path)
    store = TextbookStore(profile.paths.textbooks_dir)
    png_bytes = store.render_page_png(book_id=book_id, page_num=page_num, dpi=dpi)
    im = Image.open(io.BytesIO(png_bytes)).convert("RGB")
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=80, optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return {"page_num": int(page_num), "width": im.width, "height": im.height, "data_url": f"data:image/jpeg;base64,{b64}"}


def run_studio_state(
    md_path: Optional[str] = None,
    workspace_id: Optional[str] = None,
    profile_path: Optional[str] = None,
) -> Dict[str, Any]:
    """聚合前端 Studio / MCP App 初始化所需的完整状态（按当前活动实验工作区严格隔离）。"""
    profile = ProfileConfig.load(profile_path)
    doctor = run_doctor(profile_path)
    session = _load_studio_session(profile)
    store = TextbookStore(profile.paths.textbooks_dir)
    books = store.list_books(include_chapters=False)

    reg = _load_workspace_registry(profile)
    wss = reg.get("workspaces") or {}
    active_ws_id, active_ws = _resolve_active_workspace(profile, workspace_id=workspace_id)
    ws_dir: Optional[Path] = Path(active_ws["workspace_dir"]).resolve() if (active_ws and active_ws.get("workspace_dir")) else None

    if active_ws is not None:
        if md_path:
            _resolve_workspace_for_path(profile, md_path, active_ws_id)
        preview_dir = active_ws.get("last_preview_dir")
        if preview_dir and not Path(preview_dir).exists():
            preview_dir = None
        active_md = md_path or active_ws.get("active_md")
        if active_md and not Path(active_md).resolve().is_relative_to(ws_dir):
            active_md = None
        recent_mds = _discover_recent_markdowns(profile, extra=[active_md] if active_md else [], workspace_dir=ws_dir)
        if not active_md and recent_mds:
            active_md = recent_mds[0]["path"]
        raw_mats = run_manage_materials("list", workspace_id=active_ws_id, profile_path=profile_path)["materials"]
        active_ws["materials"] = raw_mats
        wss[active_ws_id] = active_ws
        eff_last_pdf = active_ws.get("last_pdf")
        eff_last_pages = active_ws.get("last_pages", 0)
    else:
        preview_dir = session.get("last_preview_dir")
        if not session.get("last_md") and (not preview_dir or not Path(preview_dir).exists()):
            cand_dirs = sorted(
                [d for d in profile.paths.output_dir.glob("*_pages")
                 if not d.name.endswith("_draft_preview_pages") and d.is_dir() and (d / "page_01.png").exists()],
                key=lambda x: x.stat().st_mtime,
                reverse=True,
            )
            if cand_dirs:
                preview_dir = str(cand_dirs[0])
                session["last_preview_dir"] = preview_dir
                session["last_pages"] = len(list(cand_dirs[0].glob("page_*.png")))
                pdf_guess = cand_dirs[0].parent / f"{cand_dirs[0].name[:-6]}.pdf"
                if pdf_guess.exists():
                    session["last_pdf"] = str(pdf_guess)
        active_md = md_path or session.get("last_md")
        if active_md and not Path(active_md).is_file():
            active_md = None
        recent_mds = _discover_recent_markdowns(profile, extra=[active_md] if active_md else session.get("recent_mds"))
        if not active_md and recent_mds:
            active_md = recent_mds[0]["path"]
        raw_mats = _document_materials(session, active_md) if active_md else session.get("materials") or []
        eff_last_pdf = session.get("last_pdf")
        if active_md and session.get("last_md") and _document_material_key(active_md) != _document_material_key(session["last_md"]):
            eff_last_pdf = None
            preview_dir = None
        if eff_last_pdf and not Path(eff_last_pdf).is_file():
            eff_last_pdf = None
        eff_last_pages = session.get("last_pages", 0) if eff_last_pdf else 0

    materials = [{**_material_view(m), "missing": not Path(m.get("path") or "").is_file()} for m in raw_mats]

    for item in materials:
        if item["missing"] or item.get("ext") not in _APPENDABLE_MATERIAL_EXTS:
            continue
        try:
            import pymupdf
            with pymupdf.open(item["path"]) as doc:
                item["page_count"] = len(doc)
                page = doc[0]
                scale = min(1, 120 / max(page.rect.width, page.rect.height))
                png = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale)).tobytes("png")
                item["thumbnail"] = "data:image/png;base64," + base64.b64encode(png).decode()
        except Exception:
            item["preview_error"] = True
            # WebP and BMP support differs between MuPDF builds. Export uses Pillow.
            if item["ext"] != ".pdf":
                try:
                    with Image.open(item["path"]) as image:
                        image.verify()
                    item["page_count"] = 1
                except (OSError, ValueError, SyntaxError):
                    pass

    project_header = _effective_header(profile, active_ws) if active_ws is not None else None
    workflow_status: Optional[Dict[str, Any]] = None
    state_path = ws_dir / "experiment_state.json" if ws_dir is not None else (
        _state_for_markdown(Path(active_md)) if active_md else None
    )
    if state_path is not None and state_path.is_file():
        try:
            from hwlab.experiment import ExperimentWorkflow

            workflow = ExperimentWorkflow.load_or_create(state_path)
            snap = workflow.snapshot()
            if snap["approval_valid"]:
                try:
                    selected, raw = _collect_workspace_approval_paths(
                        profile, active_ws_id, md_path=Path(active_md) if active_md else None,
                    )
                    if not active_ws_id and not _has_binding(session, active_md):
                        context = (workflow.approval or {}).get("context") or {}
                        selected = context.get("attachments", selected)
                        raw = context.get("raw_material_paths", raw)
                    workflow.assert_ready_for_render(
                        require_approval=True, md_path=active_md, attachments=selected, raw_material_paths=raw,
                        header=project_header, invalidate_stale=False,
                    )
                except (OSError, ValueError) as exc:
                    snap.update(approval_valid=False, ready_for_final_pdf=False, approval_stale_reason=str(exc))
            workflow_status = {
                "state": snap["state"],
                "revision": snap["revision"],
                "can_render": snap["can_render"],
                "approval_valid": snap["approval_valid"],
                "approval_stale_reason": snap.get("approval_stale_reason"),
                "approval_hash": (snap.get("approval") or {}).get("approval_hash"),
                "ready_for_final_pdf": snap["ready_for_final_pdf"],
                "issue_counts": snap["issue_counts"],
                "issues": snap["issues"],
                "concise_issues": snap["concise_issues"],
            }
        except Exception:
            workflow_status = None

    receipt = active_ws or session
    md_hash = sha256_text(Path(active_md).read_text("utf-8-sig")) if active_md and Path(active_md).is_file() else None
    rendered = receipt.get("rendered_md") or receipt.get("last_md")
    current = bool(md_hash and rendered and _document_material_key(active_md) == _document_material_key(rendered)
                   and receipt.get("rendered_hash") == md_hash)
    if workflow_status:
        current = current and workflow_status["approval_valid"] and (
            workflow_status["approval_hash"] == receipt.get("last_approval_hash"))
    if not current and (receipt.get("rendered_hash") or (active_ws and active_md)):
        preview_dir, eff_last_pdf, eff_last_pages = None, None, 0

    ws_list = sorted(
        [
            {
                "id": w["id"],
                "name": w.get("name", w["id"]),
                "workspace_dir": w.get("workspace_dir", ""),
                "active_md": w.get("active_md"),
                "materials_count": len(w.get("materials") or []),
                "updated_at": w.get("updated_at", 0),
            }
            for w in wss.values()
        ],
        key=lambda x: int(x.get("updated_at") or 0),
        reverse=True,
    )

    return {
        "doctor": doctor,
        "pending_materials_count": len(session.get("materials") or []) if active_ws is None and active_md else 0,
        "default_export_dir": str(Path(active_ws["workspace_dir"]) / "output" if active_ws else profile.paths.output_dir),
        "papers": _list_available_papers(profile),
        "default_header": profile.default_header,
        "render_defaults": {
            "paper": Path(profile.render.paper).stem,
            "stroke_weight": profile.render.stroke_weight,
            "hanzi_mode": profile.model.hanzi_mode,
            "style_retrieval": profile.model.style_retrieval,
            "max_variants": (
                profile.model.max_variants
                if profile.model.max_variants > 0
                else int(doctor.get("gpu", {}).get("recommended_max_variants", 3))
            ),
            "qa_enabled": profile.render.qa_enabled,
            "strict_ui_approval": profile.render.strict_ui_approval,
        },
        "textbooks": books,
        "active_workspace_id": active_ws_id,
        "active_workspace": active_ws,
        "workspaces": ws_list,
        "workflow_status": workflow_status,
        "materials": materials,
        "session": {
            **(session if active_ws is None else {}),
            "header_revision": (active_ws or {}).get("header_revision", 0),
            "last_header": project_header if project_header is not None else session.get("last_header", profile.default_header),
            "last_paper": (active_ws or session).get("last_paper", profile.render.paper),
            "active_md": active_md,
            "md_hash": md_hash,
            "render_seconds": receipt.get("render_seconds"),
            "cached_render": bool(current and preview_dir and eff_last_pdf and Path(eff_last_pdf).is_file()),
            "last_pdf": eff_last_pdf,
            "last_preview_dir": preview_dir,
            "last_pages": eff_last_pages,
            "materials": materials,
        },
        "recent_mds": recent_mds,
    }


def run_manage_materials(
    action: str = "list",
    kind: str = "auto",
    paths: Optional[Sequence[str]] = None,
    item_id: Optional[str] = None,
    append_to_pdf: Optional[bool] = None,
    workspace_id: Optional[str] = None,
    ordered_ids: Optional[Sequence[str]] = None,
    profile_path: Optional[str] = None,
    md_path: Optional[str] = None,
) -> Dict[str, Any]:
    """按当前实验工作区严格隔离管理实验材料与末尾 PDF 附件顺序。"""
    profile = ProfileConfig.load(profile_path)
    rf = _workspaces_file(profile)
    sf = _session_file(profile)

    def _apply_ops(items_in: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        items = list(items_in)
        if action == "add_paths":
            existing_paths = {str(Path(m["path"]).resolve()).lower() for m in items}
            for raw in (paths or []):
                s = str(raw).strip().strip('"').strip("'")
                if not s:
                    continue
                p = Path(s).expanduser().resolve()
                if not p.is_file():
                    raise FileNotFoundError(f"材料不存在: {p.name}")
                owner = _resolve_workspace_for_path(profile, p)
                if owner and owner != eff_ws_id:
                    raise PermissionError("材料属于其他实验工作区")
                upload_root = profile.paths.output_dir.parent / "studio_materials"
                if p.is_relative_to(upload_root) and p.parent != upload_root / (eff_ws_id or "inbox"):
                    raise PermissionError("上传材料属于其他实验工作区")
                sp = str(p)
                if sp.lower() in existing_paths:
                    continue
                ext = p.suffix.lower()
                explicit_kind = kind in ("handout", "raw_data")
                eff_kind = kind if explicit_kind else _infer_material_kind(p)
                can_append = eff_kind == "raw_data" and ext in _APPENDABLE_MATERIAL_EXTS
                if append_to_pdf and not can_append:
                    raise ValueError(f"仅已确认的原始记录图片或 PDF 可作为附件: {p.name}")
                default_append = can_append if append_to_pdf is None else bool(append_to_pdf)
                items.append(_material_entry(p, eff_kind, "explicit" if explicit_kind else "auto", default_append))
                existing_paths.add(sp.lower())
        elif action in ("toggle_append", "set_kind") and item_id:
            for m in items:
                if m.get("id") == item_id:
                    ext = Path(m["path"]).suffix.lower()
                    if action == "set_kind":
                        if kind not in ("handout", "raw_data"):
                            raise ValueError("请选择讲义或原始记录")
                        m.update(kind=kind, classification_source="explicit",
                                 append_to_pdf=kind == "raw_data" and ext in _APPENDABLE_MATERIAL_EXTS)
                    else:
                        effective = _material_view(m)
                        selected = not effective["append_to_pdf"] if append_to_pdf is None else append_to_pdf
                        if selected and (effective["kind"] != "raw_data" or ext not in _APPENDABLE_MATERIAL_EXTS):
                            raise ValueError("请先确认材料为可追加的原始记录图片或 PDF")
                        m["append_to_pdf"] = bool(selected)
                    break
            else:
                raise ValueError("指定材料已不存在，请刷新工作区")
        elif action == "remove" and item_id:
            items = [m for m in items if m.get("id") != item_id]
        elif action == "reorder" and ordered_ids:
            by_id = {m.get("id"): m for m in items}
            reordered = [by_id[i] for i in dict.fromkeys(ordered_ids) if i in by_id]
            rest = [m for m in items if m.get("id") not in set(ordered_ids)]
            items = reordered + rest
        elif action == "clear":
            if kind in ("handout", "raw_data"):
                items = [m for m in items if m.get("kind") != kind]
            else:
                items = []
        return items

    with file_lock(rf):
        reg = _load_workspace_registry(profile)
        wss = reg.get("workspaces") or {}
        if workspace_id is not None and str(workspace_id).strip():
            req_id = str(workspace_id).strip()
            if req_id not in wss:
                raise ValueError(f"指定实验工作区不存在或已失效: {req_id}")
            eff_ws_id: Optional[str] = req_id
        else:
            act_id = reg.get("active_workspace_id")
            if act_id and act_id in wss:
                eff_ws_id = str(act_id)
            elif wss:
                eff_ws_id = str(max(wss.items(), key=lambda kv: int((kv[1] or {}).get("updated_at") or 0))[0])
            else:
                eff_ws_id = None
        if eff_ws_id and eff_ws_id in wss:
            if action == "bind_pending":
                raise ValueError("请在注册工作区内重新选择要导入的材料")
            cur_ws = _checked_project(wss[eff_ws_id])
            discovered = action == "list" and _discover_raw_records(cur_ws)
            old_items = cur_ws.get("materials") or []
            new_items = _apply_ops(old_items)
            if action in ("remove", "clear"):
                excluded = set(cur_ws.get("excluded_records", []))
                excluded.update(os.path.normcase(m["path"]) for m in old_items if m not in new_items)
                cur_ws["excluded_records"] = sorted(excluded)
            if action != "list" or discovered:
                cur_ws["materials"] = new_items
                cur_ws["updated_at"] = int(time.time())
                _save_workspace_registry(profile, reg, cur_ws)
            return {"workspace_id": eff_ws_id, "materials": [_material_view(item) for item in new_items]}

    # 无注册工作区时的向后兼容回退
    with file_lock(sf):
        cur = _load_studio_session(profile)
        report = md_path if md_path is not None else cur.get("last_md")
        if report:
            p = Path(report).expanduser().resolve()
            if not p.is_file() or p.suffix.lower() != ".md":
                if md_path:
                    raise ValueError("请先选择一份有效的 Markdown 报告")
                report = None
        if action == "bind_pending":
            if not report:
                raise ValueError("请先选择要绑定材料的 Markdown 报告")
            new_items = list(_document_materials(cur, report))
            seen = {item["path"] for item in new_items}
            new_items.extend(item for item in cur.pop("materials", []) if item["path"] not in seen)
        else:
            current_items = _document_materials(cur, report) if report else cur.get("materials") or []
            new_items = _apply_ops(list(current_items))
        if action != "list":
            if report:
                cur.setdefault("materials_by_document", {})[_document_material_key(report)] = new_items
            else:
                cur["materials"] = new_items
            atomic_write_json(sf, cur)
        return {"workspace_id": None, "materials": [_material_view(item) for item in new_items]}


_BLOCKED_SENSITIVE_PARTS: Tuple[str, ...] = (
    "windows",
    "system32",
    "program files",
    ".ssh",
    ".aws",
    ".gnupg",
)


def _is_sensitive_system_dir(p: Path) -> bool:
    s = str(p).replace("\\", "/").lower().strip("/")
    if s in ("etc", "proc", "sys", "dev", "root", "boot"):
        return True
    if any(s.startswith(prefix) for prefix in ("etc/", "proc/", "sys/", "dev/")):
        return True
    parts = {part.lower() for part in p.parts}
    return any(b in parts for b in _BLOCKED_SENSITIVE_PARTS)


def _allowed_workspace_roots(profile: ProfileConfig) -> List[Path]:
    """收集安全允许访问的工作区根目录白名单（自动屏蔽系统敏感目录）。"""
    cands: List[Path] = [
        profile.project_root.resolve(),
        profile.paths.output_dir.parent.resolve(),
        Path.cwd().resolve(),
    ]
    env_roots = os.environ.get("HWLAB_ALLOWED_ROOTS", "")
    if env_roots:
        for seg in env_roots.split(os.pathsep):
            seg = seg.strip()
            if seg:
                cands.append(Path(seg).expanduser().resolve())
    try:
        sess = _load_studio_session(profile)
        for p_str in list(sess.get("recent_mds") or []) + [sess.get("last_md") or ""]:
            if p_str:
                cands.append(Path(p_str).expanduser().resolve().parent)
        for mat in sess.get("materials") or []:
            mp = mat.get("path")
            if mp:
                cands.append(Path(mp).expanduser().resolve().parent)
        reg = _load_workspace_registry(profile)
        for ws in (reg.get("workspaces") or {}).values():
            wd = ws.get("workspace_dir")
            if wd:
                cands.append(Path(wd).expanduser().resolve())
            for mat in ws.get("materials") or []:
                mp = mat.get("path")
                if mp:
                    cands.append(Path(mp).expanduser().resolve().parent)
    except Exception:
        pass

    roots: List[Path] = []
    seen: set[str] = set()
    for c in cands:
        key = str(c).lower()
        if key in seen or _is_sensitive_system_dir(c):
            continue
        seen.add(key)
        roots.append(c)
    return roots


def _assert_safe_path(
    raw_path: Union[str, Path],
    profile: ProfileConfig,
    allowed_exts: Optional[FrozenSet[str]] = None,
) -> Path:
    """强制校验读写路径位于授权工作区内且扩展名合法，防止任意磁盘路径越界与系统目录读取。"""
    if not str(raw_path or "").strip():
        raise ValueError("文件路径不能为空")
    target = Path(raw_path).expanduser().resolve()
    if _is_sensitive_system_dir(target):
        raise PermissionError(f"禁止访问系统敏感目录或受保护路径: {target}")
    if allowed_exts is not None and target.suffix.lower() not in allowed_exts:
        raise PermissionError(
            f"不允许的文件类型 ({target.suffix or '无后缀'})，仅允许: {', '.join(sorted(allowed_exts))}"
        )
    roots = _allowed_workspace_roots(profile)
    for r in roots:
        try:
            if target.is_relative_to(r):
                return target
        except ValueError:
            continue
    raise PermissionError(f"路径越界拒绝访问：{target} 不在当前项目或授权工作区根目录内")


_SAFE_MD_EXTS: FrozenSet[str] = frozenset({".md", ".markdown", ".txt"})
_SAFE_IMG_EXTS: FrozenSet[str] = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp"})


def run_preview_local_image(
    image_path: str,
    max_width: int = 960,
    profile_path: Optional[str] = None,
    workspace_id: Optional[str] = None,
) -> Dict[str, Any]:
    """将工作区中的任意 PNG/JPG 图表或原始记录照片编码为轻量化 JPEG data_url 供画布预览（带路径沙箱）。"""
    profile = ProfileConfig.load(profile_path)
    p = _assert_safe_path(image_path, profile, allowed_exts=_SAFE_IMG_EXTS)
    wid, ws = _resolve_active_workspace(profile, workspace_id)
    if ws and not any(Path(item["path"]).resolve() == p for item in ws.get("materials", []) if item.get("path")):
        _resolve_workspace_for_path(profile, p, wid)
    if not p.exists():
        raise FileNotFoundError(f"找不到图像文件: {p}")
    data = p.read_bytes()
    im = Image.open(io.BytesIO(data)).convert("RGB")
    if im.width > max_width:
        nh = int(round(im.height * (max_width / im.width)))
        im = im.resize((max_width, nh), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=84, optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return {"path": str(p), "name": p.name, "sha256": sha256_bytes(data), "width": im.width, "height": im.height, "data_url": f"data:image/jpeg;base64,{b64}"}


def run_sync_check(
    md_path: Optional[str] = None,
    workspace_id: Optional[str] = None,
    profile_path: Optional[str] = None,
) -> Dict[str, Any]:
    """超轻量左右同步心跳（< 0.5 ms）：使用 stat 签名即时感知同名图表原位覆盖与文件版本变更。"""
    profile = ProfileConfig.load(profile_path)
    sf = _session_file(profile)
    sess = _load_studio_session(profile)
    active_ws_id, active_ws = _resolve_active_workspace(profile, workspace_id=workspace_id)
    eff_md = md_path or (active_ws.get("active_md") if active_ws else sess.get("last_md"))
    if active_ws and eff_md:
        _resolve_workspace_for_path(profile, eff_md, active_ws_id)

    md_mtime = 0
    md_mtime_ns = 0
    md_hash = ""
    fig_count = 0
    fig_dirs: List[Path] = []
    if eff_md:
        mp = Path(eff_md)
        if mp.exists():
            st = mp.stat()
            md_mtime = int(st.st_mtime)
            md_mtime_ns = int(st.st_mtime_ns)
            md_hash = sha256_text(mp.read_text(encoding="utf-8-sig"))[:16]
            fig_dirs.extend([mp.parent / "figures", mp.parent / "output", mp.parent.parent / "figures"])
    if active_ws and active_ws.get("workspace_dir"):
        ws_d = Path(active_ws["workspace_dir"])
        fig_dirs.extend([ws_d / "figures", ws_d / "output"])

    for base in fig_dirs:
        if base.exists() and base.is_dir():
            fig_count += sum(1 for _ in base.glob("*.png"))
    figures_sig = compute_figures_stat_signature(fig_dirs)

    state_rev = 0
    if active_ws and active_ws.get("workspace_dir"):
        st_f = Path(active_ws["workspace_dir"]) / "experiment_state.json"
        if st_f.exists():
            state_rev = int(read_json_safe(st_f, {}).get("revision", 0))

    return {
        "active_workspace_id": active_ws_id,
        "session_mtime": max((p.stat().st_mtime_ns for p in (sf, _workspaces_file(profile)) if p.exists()), default=0),
        "md_mtime": md_mtime,
        "md_mtime_ns": md_mtime_ns,
        "md_hash": md_hash,
        "figures_count": fig_count,
        "figures_sig": figures_sig,
        "state_revision": state_rev,
        "last_md": active_ws.get("active_md") if active_ws else sess.get("last_md"),
        "last_preview_dir": active_ws.get("last_preview_dir") if active_ws else sess.get("last_preview_dir"),
        "last_pages": active_ws.get("last_pages") if active_ws else sess.get("last_pages"),
    }


def _resolve_rules_files(profile: ProfileConfig) -> Tuple[Path, Optional[Path]]:
    repo_rules = profile.project_root / "AGENTS.md"
    plugin_rules = Path.home() / ".gemini" / "config" / "plugins" / "handwriting-lab" / "rules" / "AGENTS.md"
    return (plugin_rules if plugin_rules.exists() else repo_rules), (repo_rules if plugin_rules.exists() else None)


def run_manage_rules(
    action: str = "read",
    content: Optional[str] = None,
    profile_path: Optional[str] = None,
) -> Dict[str, Any]:
    """读取或保存物理实验报告与运行环境规则（同步插件 rules/AGENTS.md 与仓库 AGENTS.md）。"""
    profile = ProfileConfig.load(profile_path)
    primary, mirror = _resolve_rules_files(profile)
    if action == "save" and content is not None:
        primary.parent.mkdir(parents=True, exist_ok=True)
        primary.write_text(content, encoding="utf-8")
        if mirror is not None and mirror.parent.exists():
            # 保留仓库一份自定义规则副本到 local/custom_rules.md，避免破坏仓库完整说明
            (profile.paths.output_dir.parent / "custom_rules.md").write_text(content, encoding="utf-8")
        return {"path": str(primary), "saved": True, "bytes": primary.stat().st_size}
    text = primary.read_text(encoding="utf-8-sig") if primary.exists() else ""
    return {"path": str(primary), "content": text}


def run_manage_papers(
    action: str = "list",
    paper_name: Optional[str] = None,
    set_default: bool = False,
    bg_image_path: Optional[str] = None,
    description: Optional[str] = None,
    layout_overrides: Optional[Dict[str, Any]] = None,
    profile_path: Optional[str] = None,
) -> Dict[str, Any]:
    """查看纸张模板详情/预览图、切换默认纸张、微调版心或导入空白报告纸生成新模板。"""
    import yaml

    profile = ProfileConfig.load(profile_path)
    pdir = profile.project_root / "configs" / "papers"
    pdir.mkdir(parents=True, exist_ok=True)

    if action == "preview" and paper_name:
        cfg = PaperConfig.load(paper_name, profile.project_root)
        from hwlab.render.paper import PaperCanvas

        canvas = PaperCanvas(cfg).new_page_rgb()
        im = Image.fromarray(canvas)
        im.thumbnail((540, 800), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=80, optimize=True)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return {
            "name": cfg.name,
            "description": cfg.description,
            "page_size": list(cfg.page_size),
            "background_exists": True if cfg.background_image is None else cfg.background_image.exists(),
            "layout": {
                "margin_left": cfg.layout.margin_left,
                "margin_right": cfg.layout.margin_right,
                "content_top": cfg.layout.content_top,
                "content_bottom": cfg.layout.content_bottom,
                "em_body": cfg.layout.em_body,
                "line_step": cfg.layout.line_step,
            },
            "data_url": f"data:image/jpeg;base64,{b64}",
        }

    if action == "set_default" and paper_name:
        cfg = PaperConfig.load(paper_name, profile.project_root)
        if profile.profile_path.exists():
            raw = yaml.safe_load(profile.profile_path.read_text(encoding="utf-8")) or {}
            raw.setdefault("render", {})["paper"] = f"configs/papers/{cfg.name}.yaml"
            profile.profile_path.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")
        return {"default_paper": cfg.name}

    if action == "create" and paper_name:
        safe_name = "".join(c for c in paper_name.strip() if c.isalnum() or c in ("_", "-")) or "custom_paper"
        bg_rel: Optional[str] = None
        pw, ph = 2052, 2902
        if bg_image_path:
            src_bg = Path(bg_image_path).expanduser().resolve()
            if not src_bg.exists():
                raise FileNotFoundError(f"未找到纸张底图: {src_bg}")
            papers_local = personal_home(profile.project_root) / "papers"
            papers_local.mkdir(parents=True, exist_ok=True)
            dst_bg = papers_local / f"{safe_name}{src_bg.suffix.lower()}"
            if dst_bg.resolve() != src_bg:
                shutil.copy2(src_bg, dst_bg)
            im_bg = Image.open(dst_bg)
            pw, ph = im_bg.size
            bg_rel = f"local/papers/{dst_bg.name}"

        lay = {
            "margin_left": int(pw * 0.08),
            "margin_right": int(pw * 0.92),
            "content_top": int(ph * (0.20 if bg_rel else 0.09)),
            "content_bottom": int(ph * 0.94),
            "em_body": 68.0,
            "line_step": 110.0,
            "greedy_over_px": 58.0,
        }
        if layout_overrides:
            lay.update(layout_overrides)
        yml_obj: Dict[str, Any] = {
            "name": safe_name,
            "description": description or f"自定义纸张模板 ({pw}x{ph})",
            "background_image": bg_rel,
            "page_size": [pw, ph],
            "dpi": 245.0,
            "ruled_lines": bg_rel is None,
            "layout": lay,
            "header_slots": [],
        }
        out_y = pdir / f"{safe_name}.yaml"
        out_y.write_text(yaml.safe_dump(yml_obj, allow_unicode=True, sort_keys=False), encoding="utf-8")
        if set_default:
            run_manage_papers(action="set_default", paper_name=safe_name, profile_path=profile_path)
        return {"created": safe_name, "path": str(out_y), "papers": _list_available_papers(profile)}

    return {
        "default_paper": Path(profile.render.paper).stem,
        "papers": _list_available_papers(profile),
    }


def _patch_characters(chars: Sequence[str]) -> List[str]:
    return list(dict.fromkeys(c for c in chars
                              if isinstance(c, str) and len(c) == 1 and c.isprintable() and not c.isspace()))


def run_library(action="list", text="", sample_id=None, labels=None, profile_path=None):
    """Studio-local operations. No import, deletion or replacement of image data."""
    from hwlab.glyph_library import Library, PERSONAL
    from hwlab.render.math_ast import LATEX_MACROS, OPERATORS

    paths = ProfileConfig.load(profile_path).paths
    preferences = paths.dataset_dir / "patch_chars.json"
    with file_lock(preferences):
        lib = Library(paths.dataset_dir, paths.glyph_cache_dir)
        prefs = lib.prefs
        locks = prefs.setdefault("locks", {})
        queue = _patch_characters(prefs.get("chars", []))
        if action == "export":
            if not isinstance(labels, list) or not labels or not all(isinstance(label, str) for label in labels):
                raise ValueError("请先选择需要导出的字符")
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "FreeHand-Glyphs.zip"
                commands = {**LATEX_MACROS, **{chr(92)+k: v for k, v in OPERATORS.items()}}
                manifest = lib.export(path, labels, commands=commands)
                if path.stat().st_size > 24_000_000:
                    raise ValueError("文件较大，请分批选择或使用 hwlab glyph-export")
                return {"archive": base64.b64encode(path.read_bytes()).decode(), "count": len(manifest["samples"])}
        if action == "list":
            return {"labels": list(lib.chars), "locked": list(dict.fromkeys(queue + list(locks))),
                    "generated": list(lib.ai), "packs": {
                        "微积分": "∑∏∫∮∬∂∇∞±≈≠≤≥",
                        "物理": "ℏΔθλμΩωπσρτϕφ°×·",
                        "希腊字母": "αβγδεζηθικλμνξοπρςστυφχψωϵϑϖϱ",
                        "化学与单位": "→⇌+-=()[]·molKPaJVA°C",
                    }}
        if _patch_characters(text) != [text]:
            raise ValueError("请选择单个可打印字符")
        if action in ("lock", "unlock", "undo"):
            history = prefs.setdefault("history", {}).setdefault(text, [])
            if action == "undo":
                if not history:
                    raise ValueError("没有可撤回的偏好")
                previous = history.pop()
                sample_id = previous["id"]
                queued = previous["queued"]
            else:
                if action == "lock" and not any(
                    row["id"] == sample_id and row["source"] in PERSONAL
                    for row, _, _ in lib.records(text, include_unknown=True)
                ):
                    raise ValueError("请选择有来源依据的亲笔字形")
                history.append({"id": locks.get(text), "queued": text in queue})
                del history[:-20]
                queued = action == "lock"
                if not queued:
                    sample_id = None
            if sample_id:
                locks[text] = sample_id
            else:
                locks.pop(text, None)
            prefs["chars"] = _patch_characters(queue+[text]) if queued else [c for c in queue if c != text]
            atomic_write_json(preferences, prefs)
            return {"text": text, "id": sample_id}
        if action != "candidates":
            raise ValueError("未知字库操作")
        rows = []
        for row, data, pinned in lib.records(text, include_ai=True, include_unknown=True):
            with Image.open(io.BytesIO(data)) as im:
                im.thumbnail((144, 144))
                buf = io.BytesIO()
                im.save(buf, "PNG")
            rows.append({**row, "locked": pinned,
                         "image": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()})
        return {"items": rows, "undo": bool(prefs.get("history", {}).get(text))}


def run_patch_chars(chars: str, locked: bool = True, profile_path=None):
    path = ProfileConfig.load(profile_path).paths.dataset_dir / "patch_chars.json"
    selected = _patch_characters(chars)
    if not selected:
        raise ValueError("请先选择要补写的可打印字符")
    path.parent.mkdir(parents=True, exist_ok=True)
    with file_lock(path):
        prefs = read_json_safe(path, {})
        current = _patch_characters(prefs.get("chars") or [])
        result = list(dict.fromkeys(current + selected)) if locked else [c for c in current if c not in selected]
        prefs["chars"] = result
        if not locked:
            for label in selected:
                prefs.get("locks", {}).pop(label, None)
        atomic_write_json(path, prefs)
    return {"chars": result}


def run_get_capture_queue(
    preset: str = "150",
    custom_chars: Optional[str] = None,
    skip_existing: bool = True,
    profile_path: Optional[str] = None,
) -> Dict[str, Any]:
    """为内置「在线压感手写采字板」生成待写字队列（自动标出已写进度）。"""
    from hwlab.data.charsets import PRESET_150_SHEETS

    profile = ProfileConfig.load(profile_path)
    existing: set[str] = set()
    if profile.paths.natural_index_path.exists():
        try:
            nat = json.loads(profile.paths.natural_index_path.read_text(encoding="utf-8"))
            existing = set(nat.get("chars", {}).keys())
        except Exception:
            existing = set()

    if preset == "patch":
        raw_list = _patch_characters(read_json_safe(profile.paths.dataset_dir / "patch_chars.json", {}).get("chars") or [])
        skip_existing = False
    elif custom_chars:
        raw_list = _patch_characters(custom_chars)
    elif preset == "300":
        eng = get_default_ids_engine()
        hanzi = eng.select_optimal_charset(target_size=300)
        syms = [c for s in PRESET_150_SHEETS[3:] for c in s["chars"]]
        raw_list = list(dict.fromkeys(hanzi + syms))
    elif preset == "300-delta":
        eng = get_default_ids_engine()
        raw_list = eng.select_incremental_delta(list(existing), add_count=150)
    else:
        raw_list = list(dict.fromkeys(c for s in PRESET_150_SHEETS for c in s["chars"]))

    done_count = sum(1 for c in raw_list if c in existing)
    queue = [c for c in raw_list if (not skip_existing or c not in existing)]
    return {
        "preset": preset,
        "total": len(raw_list),
        "done_count": done_count,
        "remaining": len(queue),
        "chars": queue,
    }


def run_save_handwriting_char(
    char: str,
    image_data_url: str,
    profile_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    接收在线压感画布传回的单字 PNG base64，自动去白边居中规范化，
    同步写入 chars_96 / chars_128 / chars_natural 并实时更新 natural_index.json！
    彻底省去 OneNote 中转与扫描透视切图！
    """
    import numpy as np

    profile = ProfileConfig.load(profile_path)
    ch = str(char).strip()
    if not ch or not ch.isprintable():
        raise ValueError("请输入可打印字符")
    raw_b64 = image_data_url.split(",", 1)[1] if "," in image_data_url else image_data_url
    img_bytes = base64.b64decode(raw_b64)
    im_rgba = Image.open(io.BytesIO(img_bytes)).convert("RGBA")
    bg = Image.new("RGBA", im_rgba.size, (255, 255, 255, 255))
    im_gray = Image.alpha_composite(bg, im_rgba).convert("L")
    arr = np.array(im_gray, dtype=np.uint8)

    ys, xs = np.where(arr < 225)
    if len(xs) < 12:
        raise ValueError("画布中几乎没有墨迹，请书写后再保存")
    pad = 4
    y0, y1 = max(0, int(ys.min()) - pad), min(arr.shape[0], int(ys.max()) + pad + 1)
    x0, x1 = max(0, int(xs.min()) - pad), min(arr.shape[1], int(xs.max()) + pad + 1)
    crop = arr[y0:y1, x0:x1]
    gh, gw = crop.shape

    profile.paths.chars_96_dir.mkdir(parents=True, exist_ok=True)
    profile.paths.chars_128_dir.mkdir(parents=True, exist_ok=True)
    profile.paths.chars_natural_dir.mkdir(parents=True, exist_ok=True)

    with file_lock(profile.paths.natural_index_path):
        return _append_sample(profile, ch, crop, gw, gh)


def _append_sample(profile, ch, crop, gw, gh):
    from uuid import uuid4

    identity = str(uuid4())
    def save_new(image, dst):
        with dst.open("xb") as stream:
            image.save(stream, "PNG")

    # 读/初始化 natural_index.json
    nat_p = profile.paths.natural_index_path
    if nat_p.exists():
        nat = json.loads(nat_p.read_text(encoding="utf-8"))
    else:
        nat = {"median_hanzi_h": 110.0, "box_h": 204, "chars": {}, "compounds": {}}

    is_compound = len(ch) > 1
    if is_compound:
        comp_dir = profile.paths.chars_natural_dir / "compounds"
        comp_dir.mkdir(parents=True, exist_ok=True)
        existing_list = nat.setdefault("compounds", {}).setdefault(ch, [])
        v_num = len(existing_list) + 1
        safe = "".join(c if c.isalnum() else f"_{ord(c):X}_" for c in ch)[:32]
        fname = f"CMP_{safe}_v{v_num}.png"
        if (comp_dir / fname).exists():
            fname = f"CMP_{identity}.png"
        save_new(Image.fromarray(crop), comp_dir / fname)
        existing_list.append({"file": f"compounds/{fname}", "w": int(gw), "h": int(gh)})
    else:
        code_hex = f"U{ord(ch):04X}"
        existing_list = nat.setdefault("chars", {}).setdefault(ch, [])
        v_num = len(existing_list) + 1
        fname = f"{code_hex}_v{v_num}.png"
        if any((d / fname).exists() for d in (profile.paths.chars_natural_dir, profile.paths.chars_96_dir, profile.paths.chars_128_dir)):
            fname = f"{code_hex}_{identity}.png"
        save_new(Image.fromarray(crop), profile.paths.chars_natural_dir / fname)
        existing_list.append({"file": fname, "w": int(gw), "h": int(gh)})

        # 同步生成居中留白的 96x96 与 128x128 供 FontDiffuser 微调与风格参考直接使用
        for sz, dst_dir in ((96, profile.paths.chars_96_dir), (128, profile.paths.chars_128_dir)):
            canvas = Image.new("L", (sz, sz), 255)
            max_side = int(sz * 0.78)
            scale = min(max_side / max(gw, 1), max_side / max(gh, 1))
            nw, nh = max(1, int(round(gw * scale))), max(1, int(round(gh * scale)))
            rs = Image.fromarray(crop).resize((nw, nh), Image.Resampling.LANCZOS)
            canvas.paste(rs, ((sz - nw) // 2, (sz - nh) // 2))
            save_new(canvas, dst_dir / fname)

    existing_list[-1].update(id=identity, source="pen")
    atomic_write_json(nat_p, nat)
    return {
        "char": ch,
        "variant": v_num, "id": identity,
        "total_natural_chars": len(nat.get("chars", {})),
        "total_compounds": len(nat.get("compounds", {})),
    }


def _compute_page_fidelity_map(
    profile: ProfileConfig,
    boxes: Sequence[Dict[str, Any]],
    suspect_threshold: float = 0.42,
) -> Dict[str, Dict[str, Any]]:
    """计算本页出现过的唯一 AI 汉字骨架保真分（命中持久化缓存后翻页 < 2 ms）。"""
    uniq_keys = list(dict.fromkeys((b["ch"], int(b.get("v", 1))) for b in boxes if b.get("src") == "ai" and int(b.get("v", 0)) >= 1))
    if not uniq_keys:
        return {}
    try:
        pool = GlyphPool(profile.paths, profile.model, stroke_weight=profile.render.stroke_weight)
    except Exception:
        return {}

    fid_cache = FidelityScoreCache(profile.paths.glyph_cache_dir)
    fmap: Dict[str, Dict[str, Any]] = {}
    for ch, v_idx in uniq_keys:
        ai_list = pool.ai_cache.get(ch, [])
        if not ai_list:
            continue
        it = ai_list[min(v_idx - 1, len(ai_list) - 1)]
        try:
            p = pool._resolve_asset(it["file"], pool.paths.glyph_cache_dir)
            fid = fid_cache.get_or_compute(p, ch, pool._load_gray)
            fmap[f"{ch}:{v_idx}"] = {
                "score": fid["score"],
                "recall": fid["recall"],
                "flagged": bool(fid["score"] < suspect_threshold),
            }
        except Exception:
            continue
    fid_cache.save_if_dirty()
    return fmap


def _preview_page_files(directory: Path) -> List[Path]:
    manifest = directory / "layout_boxes.json"
    if not manifest.is_file():
        return sorted(directory.glob("page_*.png"))
    count = json.loads(manifest.read_text(encoding="utf-8"))["pages_count"]
    pages = [directory / f"page_{number:02d}.png" for number in range(1, count + 1)]
    if any(not page.is_file() for page in pages):
        raise FileNotFoundError("预览页不完整，请重新渲染")
    return pages


def _require_current_report(receipt):
    rendered = receipt.get("rendered_md") or receipt.get("last_md")
    active = receipt.get("active_md") or rendered
    if rendered and active and _document_material_key(rendered) != _document_material_key(active):
        raise ValueError("当前报告与渲染记录不一致，请重新渲染")
    if active and receipt.get("rendered_hash") and (
        not Path(active).is_file() or sha256_text(Path(active).read_text("utf-8-sig")) != receipt["rendered_hash"]
    ):
        raise ValueError("当前报告已更改，请重新渲染")


def run_get_render_page(
    preview_dir: Optional[str] = None,
    page_num: int = 1,
    max_width: int = 1120,
    suspect_threshold: float = 0.42,
    profile_path: Optional[str] = None,
    workspace_id: Optional[str] = None,
) -> Dict[str, Any]:
    """返回指定渲染页的高清压缩 JPEG data_url + 单字精确坐标 + 骨架保真映射。"""
    profile = ProfileConfig.load(profile_path)
    pdir = Path(preview_dir).resolve() if preview_dir else None
    wid, ws = _resolve_active_workspace(profile, workspace_id)
    if pdir is None:
        last_dir = (ws if ws is not None else _load_studio_session(profile)).get("last_preview_dir")
        pdir = Path(last_dir).resolve() if last_dir else None
    if pdir:
        _resolve_workspace_for_path(profile, pdir, wid)
    if pdir is None or not pdir.exists():
        raise FileNotFoundError("尚无已渲染的手写预览页，请先执行一次渲染。")

    receipt = ws if ws is not None else _load_studio_session(profile)
    # For a formal render, show the delivered bytes (including appended scans).
    # Retain original canvas coordinates for hit testing on the body.
    delivered = receipt.get("last_pdf")
    if delivered and receipt.get("last_preview_dir") == str(pdir) and receipt.get("last_pdf_hash"):
        import pymupdf
        _require_current_report(receipt)
        body_pages = receipt.get("last_pages", 0)
        pdf = Path(delivered).resolve()
        _resolve_workspace_for_path(profile, pdf, wid)
        payload = pdf.read_bytes()
        if sha256_bytes(payload) != receipt["last_pdf_hash"]:
            raise ValueError("成品已改变，请重新生成预览")
        with pymupdf.open(stream=payload, filetype="pdf") as document:
            total_pages = len(document)
            pno = max(1, min(total_pages, int(page_num)))
            page = document[pno - 1]
            scale = max(128, min(2048, max_width)) / max(page.rect)
            pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), colorspace=pymupdf.csRGB)
            im = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            img_path = pdf
    else:
        page_files = _preview_page_files(pdir)
        if not page_files:
            raise FileNotFoundError(f"预览目录中未找到 page_*.png: {pdir}")
        body_pages = total_pages = len(page_files)
        pno = max(1, min(total_pages, int(page_num)))
        img_path = page_files[pno - 1]
        im = Image.open(img_path).convert("RGB")
    orig_w, orig_h = im.size
    if orig_w > max_width:
        nh = int(round(orig_h * (max_width / orig_w)))
        im_scaled = im.resize((max_width, nh), Image.Resampling.LANCZOS)
    else:
        im_scaled = im
    buf = io.BytesIO()
    im_scaled.save(buf, format="JPEG", quality=82, optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    boxes: List[Dict[str, Any]] = []
    fallback_count = None
    lb_path = pdir / "layout_boxes.json"
    if lb_path.exists():
        try:
            lb = json.loads(lb_path.read_text(encoding="utf-8"))
            pages_list = lb.get("pages", [])
            if pno <= body_pages and lb.get("page_size"):
                orig_w, orig_h = lb["page_size"]
            fallback_count = sum(box.get("src") == "fallback" for page in pages_list for box in page)
            if 0 <= pno - 1 < len(pages_list):
                boxes = pages_list[pno - 1]
        except Exception:
            boxes = []

    fidelity_map = _compute_page_fidelity_map(profile, boxes, suspect_threshold=suspect_threshold)
    flagged_count = sum(1 for v in fidelity_map.values() if v.get("flagged"))

    return {
        "preview_dir": str(pdir),
        "page_num": pno,
        "body_pages": body_pages,
        "is_attachment": pno > body_pages,
        "total_pages": total_pages,
        "orig_size": [orig_w, orig_h],
        "scaled_size": [im_scaled.width, im_scaled.height],
        "image_path": str(img_path),
        "data_url": f"data:image/jpeg;base64,{b64}",
        "boxes": boxes,
        "fidelity_map": fidelity_map,
        "flagged_count": flagged_count,
        "fallback_count": fallback_count,
        "fallback_hanzi": sum(b.get("src") == "fallback" and is_cjk(b.get("ch") or " ") for b in boxes),
        "fallback_symbols": sum(b.get("src") == "fallback" and not is_cjk(b.get("ch") or " ") for b in boxes),
    }


def run_get_glyph_compare(
    items: Sequence[str],
    profile_path: Optional[str] = None,
    samples=None,
) -> Dict[str, Any]:
    """为框选批注气泡生成多个字的「标准宋体 vs 当前 AI 手写」轻量 PNG base64 对比。"""
    profile = ProfileConfig.load(profile_path)
    pool = GlyphPool(profile.paths, profile.model, stroke_weight=profile.render.stroke_weight)
    targets = parse_repair_items(items)
    results: List[Dict[str, Any]] = []

    def _to_b64_png(im: Image.Image) -> str:
        buf = io.BytesIO()
        im.save(buf, format="PNG", optimize=True)
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    for pos, (ch, v_req) in enumerate(targets[:24]):
        ref_im = render_content_char(ch, size=96, variant_seed=None).convert("RGB")
        ai_list = pool.ai_cache.get(ch, [])
        v_eff = v_req if v_req >= 1 else 1
        gen_b64 = None
        fid = None
        choices = pool._build_candidates(ch)
        identity = digest = None
        is_ai = False
        expected = samples[pos] if samples and pos < len(samples) else {}
        if expected.get("id"):
            from hwlab.glyph_library import Library
            lib = Library(profile.paths.dataset_dir, profile.paths.glyph_cache_dir)
            label = ch if ch in lib.chars else pool.CHAR_ALIAS.get(ch, ch)
            found = next(((row, data) for row, data, _ in lib.records(label, include_ai=True, include_unknown=True)
                          if row["id"] == expected["id"] and row["sha256"] == expected.get("sha256")), None)
            if not found:
                raise ValueError(f"{ch} 的旧样本已变化，请重新预览后再修字")
            row, data = found
            identity, digest, is_ai = row["id"], row["sha256"], row["source"] == "ai"
            import numpy as np
            gray = np.asarray(Image.open(io.BytesIO(data)).convert("L"))
        elif choices:
            generated = [pair for pair in choices if pair[1]]
            p, is_ai = generated[min(v_req, len(generated))-1] if v_req and generated else choices[0]
            identity, digest = pool.glyph_key(ch, p, is_ai)
            gray = pool._load_gray(p)
        if identity:
            if is_ai:
                fid = compute_skeleton_fidelity(gray, ch)
            gen_im = Image.fromarray(gray).convert("RGB")
            gen_im.thumbnail((84, 84), Image.Resampling.LANCZOS)
            tile = Image.new("RGB", (96, 96), (255, 255, 255))
            tile.paste(gen_im, ((96 - gen_im.width) // 2, (96 - gen_im.height) // 2))
            gen_b64 = _to_b64_png(tile)
        results.append(
            {
                "char": ch,
                "variant": v_eff if is_ai else 0,
                "sample_id": identity, "sha256": digest,
                "source": "ai" if is_ai else "natural" if identity else "fallback",
                "total_variants": len(ai_list),
                "ref_data_url": _to_b64_png(ref_im),
                "gen_data_url": gen_b64,
                "fidelity": fid,
            }
        )
    return {"items": results}


def run_read_markdown(md_path: str, profile_path: Optional[str] = None, workspace_id: Optional[str] = None) -> Dict[str, Any]:
    """读取 Markdown 原文（带 content_hash 版本锚点）并列出同工作区带版本号的图表文件。"""
    profile = ProfileConfig.load(profile_path)
    p = _assert_safe_path(md_path, profile, allowed_exts=_SAFE_MD_EXTS)
    wid, workspace = _resolve_active_workspace(profile, workspace_id)
    _resolve_workspace_for_path(profile, p, wid)
    if not p.exists():
        raise FileNotFoundError(f"未找到 Markdown 文件: {p}")
    text = p.read_text(encoding="utf-8-sig")
    st_md = p.stat()
    state = Path(workspace["workspace_dir"]) / "experiment_state.json" if workspace else _state_for_markdown(p)
    frozen = bool(state and state.is_file())
    candidates = [p.parent / "figures", p.parent / "output"]
    if frozen:
        recorded = read_json_safe(state, {}).get("artifacts", {}).get("figures", {}).get("dir")
        candidates.insert(1, state.parent / "figures")
        if recorded:
            candidates.insert(0, Path(recorded))
    image_dir = next((d.resolve() for d in candidates if d.is_dir()), None)
    hashes = {}
    if image_dir and frozen:
        _resolve_workspace_for_path(profile, image_dir, wid)
        from hwlab.experiment.workflow import review_figures
        for item in review_figures(image_dir):
            if item.resolve().parent != image_dir:
                raise ValueError("图表路径指向目录外")
            hashes[item.name] = sha256_file(item)
    review_blocks = []
    for block in parse_markdown(text, md_dir=p.parent, images_dir=image_dir, frozen_images=frozen):
        row = {"line": block.line, "kind": block.kind, "text": block.text,
               "prefix": block.prefix, "level": block.level}
        if block.image_path:
            try:
                image = _assert_safe_path(block.image_path, profile, allowed_exts=_SAFE_IMG_EXTS)
                _resolve_workspace_for_path(profile, image, wid)
                row.update(path=str(image), version=hashes.get(image.name) or sha256_file(image))
            except (ValueError, OSError):
                row["warning"] = "图表不可用或不属于当前项目"
        review_blocks.append(row)
    figs: List[Dict[str, Any]] = []
    seen_fig: set[str] = set()
    for base in (p.parent / "figures", p.parent / "output", p.parent.parent / "figures"):
        if base.exists() and base.is_dir():
            for fp in sorted(base.glob("*.png"))[:30]:
                rp = str(fp.resolve())
                if rp.lower() in seen_fig:
                    continue
                seen_fig.add(rp.lower())
                fst = fp.stat()
                figs.append(
                    {
                        "name": fp.name,
                        "path": rp,
                        "folder": base.name,
                        "mtime_ns": int(fst.st_mtime_ns),
                        "size": int(fst.st_size),
                        "version": f"{fst.st_mtime_ns}_{fst.st_size}",
                    }
                )
    return {
        "path": str(p),
        "name": p.name,
        "content": text,
        "math_warnings": math_diagnostics(text),
        "blocks": review_blocks,
        "figures_hash": sha256_text(json.dumps(list(hashes.items()), ensure_ascii=False)),
        "content_hash": sha256_text(text),
        "mtime": int(st_md.st_mtime),
        "mtime_ns": int(st_md.st_mtime_ns),
        "figures": figs,
    }


def run_save_markdown(
    md_path: str,
    content: str,
    expected_hash: Optional[str] = None,
    force: bool = False,
    profile_path: Optional[str] = None,
    workspace_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    原子保存画布中的 Markdown 文本（带路径沙箱 + 外部修改版本冲突检测）：
    - 若传入 expected_hash 且磁盘已被其他客户端/Agent 修改（unless force=True），抛 FILE_CONFLICT 阻断盲覆盖。
    """
    profile = ProfileConfig.load(profile_path)
    p = _assert_safe_path(md_path, profile, allowed_exts=_SAFE_MD_EXTS)
    wid, _ = _resolve_active_workspace(profile, workspace_id)
    _resolve_workspace_for_path(profile, p, wid)
    if any(parent.name in {".approved_snapshot", ".approved_snapshots"} for parent in p.parents):
        raise ValueError("审批快照只读")
    with file_lock(p):
        if expected_hash and not force and not p.is_file():
            raise ValueError("FILE_CONFLICT: 文件已移除，请重新载入")
        if p.exists() and expected_hash and not force:
            disk_text = p.read_text(encoding="utf-8-sig")
            disk_hash = sha256_text(disk_text)
            if disk_hash != expected_hash:
                raise ValueError(
                    f"FILE_CONFLICT: 磁盘文件已被外部更新 (expected={expected_hash[:12]}, disk={disk_hash[:12]})，已拒绝静默覆盖。"
                )
        atomic_write_text(p, content, encoding="utf-8")
        st = p.stat()
        return {
            "path": str(p),
            "content_hash": sha256_text(content),
            "bytes": int(st.st_size),
            "mtime": int(st.st_mtime),
            "mtime_ns": int(st.st_mtime_ns),
        }


def _append_attachments_to_pdf(
    src_pdf: Path, dst_pdf: Path, append_files: Sequence[str], body: Optional[bytes] = None,
    max_pdf_mb: float = 20.0, *, preserve_records: bool = False,
) -> Dict[str, Any]:
    """Write a standard A4 export, appending the selected attachments in order."""
    from hwlab.render.pdf_export import export_pdf

    return export_pdf(src_pdf, dst_pdf, append_files, body, max_pdf_mb, preserve_records=preserve_records)


def _unused_output_path(path: Path, stem_suffix: str = "") -> Path:
    candidate = path
    index = 2
    while candidate.exists() or candidate.is_symlink():
        stem = path.stem.removesuffix(stem_suffix) if stem_suffix else path.stem
        candidate = path.with_name(f"{stem}_{index}{stem_suffix}{path.suffix}")
        index += 1
    return candidate


def run_export_output(
    src_pdf: Optional[str] = None,
    preview_dir: Optional[str] = None,
    export_format: str = "pdf",
    filename: Optional[str] = None,
    target_dir: Optional[str] = None,
    append_files: Optional[Sequence[str]] = None,
    append_material_ids: Optional[Sequence[str]] = None,
    workspace_id: Optional[str] = None,
    profile_path: Optional[str] = None,
    expected_preview_dir: Optional[str] = None,
    max_pdf_mb: Optional[float] = None,
) -> Dict[str, Any]:
    """导出渲染产物；后端强校验所有追加附件必须归属当前活动工作区且勾选 `append_to_pdf=True`，并按序自动去重。"""
    profile = ProfileConfig.load(profile_path)
    sess = _load_studio_session(profile)
    _, active_ws = _resolve_active_workspace(profile, workspace_id=workspace_id, strict_explicit=bool(workspace_id))
    if active_ws and active_ws.get("rendered_md"):
        _require_current_report(active_ws)
    eff_pdf_src = src_pdf or (active_ws.get("last_pdf") if active_ws else sess.get("last_pdf"))
    eff_prev_src = preview_dir or (active_ws.get("last_preview_dir") if active_ws else sess.get("last_preview_dir"))
    if expected_preview_dir is not None and (
        not eff_prev_src or Path(expected_preview_dir).resolve() != Path(eff_prev_src).resolve()
    ):
        raise ValueError("预览已更新，请重新查看后再导出 PDF。")

    pdf_p = Path(eff_pdf_src).resolve() if eff_pdf_src else None
    prev_p = Path(eff_prev_src).resolve() if eff_prev_src else None
    dst_dir = Path(target_dir).resolve() if target_dir else (Path(active_ws["workspace_dir"]) / "output" if active_ws else profile.paths.output_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    fmt = export_format.lower().strip()
    if filename and (Path(filename).name != filename or filename.strip() in ("", ".", "..")):
        raise ValueError("导出名称必须为单个文件名")
    if active_ws:
        source = pdf_p if fmt == "pdf" else prev_p
        if source:
            _resolve_workspace_for_path(profile, source, active_ws["id"])
    if fmt == "pdf":
        if pdf_p is None or not pdf_p.exists():
            raise FileNotFoundError("未找到可导出的 PDF 文件，请先渲染。")
        if pdf_p.stem.endswith("_draft_preview"):
            raise ValueError("草稿预览不能导出为正式报告，请先审核并渲染正文")
        stem = (filename or pdf_p.stem).strip()
        if not stem.lower().endswith(".pdf"):
            stem += ".pdf"
        dst = dst_dir / stem
        if not filename:
            dst = dst_dir / (pdf_p.stem + "_final.pdf")

        if append_material_ids is not None and not isinstance(append_material_ids, (list, tuple)):
            raise ValueError("附件材料 ID 必须为列表")
        raw_candidates: List[str] = []
        if not active_ws and str(pdf_p) not in (sess.get("last_pdf"), sess.get("body_pdf_path")):
            prior = sess.get("pdf_receipts", {}).get(os.path.normcase(str(pdf_p)))
            if prior:
                sess = {"materials_by_document": sess.get("materials_by_document"), **prior}
        receipt = active_ws if active_ws is not None else sess
        # Studio can submit the delivered PDF or the body. Never use a merged file as input.
        matches = str(pdf_p) in (receipt.get("last_pdf"), receipt.get("body_pdf_path"))
        body = None
        if matches and receipt.get("body_pdf_path"):
            body_path = Path(receipt["body_pdf_path"]).resolve()
            if pdf_p != body_path and sha256_file(pdf_p) != receipt["last_pdf_hash"]:
                raise ValueError("导出正文与审批记录或渲染回执不一致，请重新渲染")
            pdf_p = body_path
            if active_ws:
                _resolve_workspace_for_path(profile, pdf_p, active_ws["id"])
            body = pdf_p.read_bytes()
            if sha256_bytes(body) != receipt["body_hash"]:
                raise ValueError("导出正文与审批记录或渲染回执不一致，请重新渲染")
        matched_document = (
            active_ws is None and sess.get("last_pdf") and sess.get("last_md")
            and matches
        )
        bound_materials = _document_materials(sess, sess["last_md"]) if matched_document else []
        materials = active_ws.get("materials") if active_ws is not None else bound_materials
        ws_mats = [_material_view(item) for item in materials or []]
        _check_material_classification(ws_mats)
        registered = matched_document and _has_binding(sess, sess["last_md"])
        if registered and body is None and sess.get("last_pdf_hash") != sha256_file(pdf_p):
            raise ValueError("正文已变更，请重新渲染后导出对应报告的附件。")
        if active_ws is not None or append_material_ids is not None or registered:
            ws_mats = [m for m in ws_mats if m.get("path")]
            allowed_by_id = {
                str(m.get("id")): str(Path(str(m["path"])).resolve())
                for m in ws_mats
                if m.get("id") and m.get("append_to_pdf")
            }
            allowed_by_path = {p.lower(): p for p in allowed_by_id.values()}
            if not allowed_by_path:
                allowed_by_path = {
                    str(Path(str(m["path"])).resolve()).lower(): str(Path(str(m["path"])).resolve())
                    for m in ws_mats
                    if m.get("append_to_pdf")
                }

            if append_material_ids is not None:
                for mid in append_material_ids:
                    if str(mid) not in allowed_by_id:
                        raise PermissionError(f"附件材料不属于当前工作区或未勾选追加至 PDF: {mid}")
                    raw_candidates.append(allowed_by_id[str(mid)])
            elif append_files:
                for f in append_files:
                    if not f:
                        continue
                    fp = Path(f).expanduser().resolve()
                    if str(fp).lower() not in allowed_by_path:
                        raise PermissionError(f"拒绝导出跨工作区或未在当前工作区勾选附加的附件: {fp.name}")
                    raw_candidates.append(allowed_by_path[str(fp).lower()])
            else:
                raw_candidates = [
                    str(Path(str(m["path"])).resolve())
                    for m in ws_mats
                    if m.get("append_to_pdf")
                ]
        elif append_files is not None:
            raw_candidates = list(append_files)
        elif matched_document:
            raw_candidates = sess.get("appended_files") or []

        valid_appends: List[str] = []
        seen_app: set[str] = set()
        for f in raw_candidates:
            if not f:
                continue
            fp = Path(f).expanduser().resolve()
            key = os.path.normcase(str(fp))
            if not fp.is_file():
                raise FileNotFoundError(f"附件已丢失: {fp.name}。请恢复文件或移除后重新导出。")
            if key not in seen_app:
                seen_app.add(key)
                valid_appends.append(str(fp))

        merge_paths = valid_appends
        state = None
        if active_ws is not None:
            state = Path(active_ws["workspace_dir"]) / "experiment_state.json"
        elif matched_document:
            state = Path(sess["last_state_path"]) if sess.get("last_state_path") else _state_for_markdown(Path(sess["last_md"]))
        if state is not None and (state.exists() or receipt.get("last_approval_hash")):
            from hwlab.experiment import ExperimentWorkflow

            wf = ExperimentWorkflow.load_or_create(state)
            if body is None:
                body = pdf_p.read_bytes()
                if sha256_bytes(body) != receipt.get("last_pdf_hash"):
                    raise ValueError("导出正文与工作区审批记录不一致，请重新渲染")
            if (not matches or not wf.approval
                    or wf.approval.get("approval_hash") != receipt.get("last_approval_hash")):
                raise ValueError("导出正文与工作区审批记录不一致，请重新渲染")
            selected, raw = _collect_workspace_approval_paths(
                profile, active_ws["id"] if active_ws is not None else None,
                md_path=Path(sess["last_md"]) if matched_document else None,
            )
            if matched_document and not registered:
                context = wf.approval.get("context") or {}
                selected, raw = context.get("attachments", []), context.get("raw_material_paths", [])
                if not append_files and append_material_ids is None:
                    valid_appends = selected
            wf.assert_ready_for_render(
                require_approval=True, md_path=active_ws.get("active_md") if active_ws else None,
                attachments=selected, raw_material_paths=raw,
                header=_project_header(profile, state) if active_ws is not None else None,
            )
            # Even a body-only export must pass the full approval and snapshot checks above.
            omit_records = append_material_ids == []
            if not omit_records and valid_appends != selected:
                raise ValueError("导出附件及顺序须与审批清单一致")
            merge_paths = [] if omit_records else wf.approval["snapshot_attachments"]
        with file_lock(dst):
            if filename and dst.exists() and dst.samefile(pdf_p):
                raise ValueError("导出文件不能覆盖已审正文，请指定其他文件名")
            if filename and (dst.exists() or dst.is_symlink()):
                raise FileExistsError("导出目标已存在，请选择其他文件名")
            dst = _unused_output_path(dst)
            merge_info = _append_attachments_to_pdf(
                pdf_p, dst, merge_paths, body,
                preserve_records=bool(merge_paths and (active_ws or registered or body is not None)),
                max_pdf_mb=profile.render.max_pdf_mb if max_pdf_mb is None else max_pdf_mb,
            )
        for entry, source in zip(merge_info["attachment_pages"], valid_appends, strict=True):
            entry["name"] = Path(source).name
        return {
            "format": "pdf",
            "exported_path": str(dst),
            "size_mb": round(dst.stat().st_size / (1024 * 1024), 2),
            "appended_files": valid_appends,
            **merge_info,
        }
    if fmt in ("png", "png_dir"):
        if prev_p is None or not prev_p.exists():
            raise FileNotFoundError("未找到逐页 PNG 预览目录，请先渲染。")
        folder_name = (filename or prev_p.name).strip()
        dst_folder = dst_dir / folder_name
        page_files = _preview_page_files(prev_p)
        page_names = {page.name for page in page_files}
        if any(page.name not in page_names for page in dst_folder.glob("page_*.png")):
            raise ValueError("目标目录包含旧的预览页，请指定新的导出目录")
        if dst_folder.resolve() != prev_p and any(
            (dst_folder / page.name).exists() or (dst_folder / page.name).is_symlink() for page in page_files
        ):
            raise FileExistsError("导出目标已包含同名图片，请选择新目录")
        dst_folder.mkdir(parents=True, exist_ok=True)
        copied = []
        for fp in page_files:
            target_fp = dst_folder / fp.name
            if target_fp.resolve() != fp.resolve():
                with fp.open("rb") as source, target_fp.open("xb") as target:
                    shutil.copyfileobj(source, target)
            copied.append(str(target_fp))
        return {"format": "png_dir", "exported_path": str(dst_folder), "pages": len(copied)}
    raise ValueError(f"不支持的导出格式: {export_format}")


# ===================== 确定性物理实验引擎 (Experiment Engine) 统一服务入口 =====================

def _experiment_root(
    profile: ProfileConfig,
    workspace_dir: Optional[str],
    anchor: Optional[str],
    *paths: Optional[str],
) -> Path:
    resolved = [Path(path).expanduser().resolve() for path in (anchor, *paths) if path]
    explicit = Path(workspace_dir).expanduser().resolve() if workspace_dir else None
    candidates = ([explicit] if explicit else []) + resolved
    claimed = {wid for path in candidates if (wid := _resolve_workspace_for_path(profile, path))}
    if len(claimed) > 1:
        raise ValueError("实验参数指向不同工作区")
    root = explicit
    if claimed:
        _, workspace = _resolve_active_workspace(profile, workspace_id=claimed.pop())
        registered = Path(workspace["workspace_dir"]).resolve()
        if explicit and explicit != registered:
            raise ValueError("指定实验目录与已注册工作区不一致")
        root = registered
    if root is None and anchor:
        root = Path(anchor).expanduser().resolve().parent
    if root is not None and any(not path.is_relative_to(root) for path in resolved):
        raise ValueError("实验输入或输出路径不属于同一工作区")
    return root if root is not None else profile.paths.output_dir


def _workflow_for_summary(state: Path, summary_path: str):
    from hwlab.experiment import ExperimentWorkflow

    if not state.is_file():
        return None
    workflow = ExperimentWorkflow.load_or_create(state)
    current = (workflow.artifacts.get("summary") or {}).get("path")
    if not current or Path(current).resolve() != Path(summary_path).resolve():
        raise ValueError("分析摘要与该实验的状态记录不一致，请先重新分析")
    return workflow


def _inline_summary_root(profile: ProfileConfig, summary: Dict[str, Any]) -> Path:
    from hwlab.experiment import compute_spec_hash

    spec_hash = summary.get("spec_hash")
    key = spec_hash if isinstance(spec_hash, str) and re.fullmatch(r"[a-f0-9]{64}", spec_hash) else compute_spec_hash(summary)
    return profile.paths.output_dir / "experiments" / key


def run_analyze_experiment(
    spec: Optional[Dict[str, Any]] = None,
    spec_path: Optional[str] = None,
    out_json: Optional[str] = None,
    workspace_dir: Optional[str] = None,
    state_path: Optional[str] = None,
    profile_path: Optional[str] = None,
) -> Dict[str, Any]:
    """运行确定性物理实验数据处理，记录不确定度依据、异常值比较、量纲和 OCR 溯源。"""
    from hwlab.experiment import ExperimentWorkflow, analyze_experiment, compute_spec_hash, load_experiment_spec

    profile = ProfileConfig.load(profile_path)
    src = spec if spec is not None else spec_path
    if src is None:
        raise ValueError("必须提供结构化 spec 字典或 spec_path 文件路径")
    root = _experiment_root(profile, workspace_dir, state_path or (spec_path if spec is None else None),
                            spec_path if spec is None else None, out_json)
    if isinstance(src, dict) and not (workspace_dir or state_path or out_json):
        root = root / "experiments" / compute_spec_hash(src)
    dst = Path(out_json).resolve() if out_json else root / "analysis_summary.json"
    eff_state: Optional[Path] = Path(state_path).resolve() if state_path else None
    if eff_state is None and (workspace_dir or _resolve_workspace_for_path(profile, root)
                              or (root / "experiment_state.json").is_file()):
        eff_state = root / "experiment_state.json"

    if eff_state is not None:
        loaded = load_experiment_spec(src)
        wf = ExperimentWorkflow.load_or_create(eff_state)
        return wf.run_analysis(loaded, out_json=dst)
    return analyze_experiment(src, out_json=dst)


def run_plot_experiment(
    summary: Optional[Dict[str, Any]] = None,
    summary_path: Optional[str] = None,
    out_dir: Optional[str] = None,
    profile_path: Optional[str] = None,
    workspace_dir: Optional[str] = None,
    state_path: Optional[str] = None,
) -> Dict[str, Any]:
    """根据 analysis_summary.json 绘制 300 DPI 中文曲线图与标准学术三线表 PNG。"""
    from hwlab.experiment import plot_experiment_assets

    profile = ProfileConfig.load(profile_path)
    hinted_path = summary.get("summary_path") if summary is not None else None
    source_path = summary_path or hinted_path
    root = _experiment_root(profile, workspace_dir, state_path or source_path, source_path, out_dir)
    if summary is not None and not (workspace_dir or source_path or state_path or out_dir):
        root = _inline_summary_root(profile, summary)
    src = summary if summary is not None else summary_path
    if src is None:
        default_sum = root / "analysis_summary.json"
        if default_sum.exists():
            src = str(default_sum)
        else:
            raise ValueError("必须提供 summary 或 summary_path（未找到默认 analysis_summary.json）")
    dst = Path(out_dir).resolve() if out_dir else root / "figures"
    if isinstance(src, str):
        state = Path(state_path).resolve() if state_path else root / "experiment_state.json"
        workflow = _workflow_for_summary(state, src)
        if workflow is not None:
            return workflow.run_plots(out_dir=dst)
    return plot_experiment_assets(src, out_dir=dst)


def run_generate_report_draft(
    summary: Optional[Dict[str, Any]] = None,
    summary_path: Optional[str] = None,
    out_md: Optional[str] = None,
    figures_dir: Optional[str] = None,
    experiment_meta: Optional[Dict[str, Any]] = None,
    include_sections_1_to_3: bool = True,
    state_path: Optional[str] = None,
    profile_path: Optional[str] = None,
    workspace_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """基于唯一数值真理源生成结构化、数值可追溯的 Markdown 报告草稿（缺测项标记待补充）。"""
    from hwlab.experiment import generate_report_draft

    profile = ProfileConfig.load(profile_path)
    hinted_path = summary.get("summary_path") if summary is not None else None
    source_path = summary_path or hinted_path
    root = _experiment_root(profile, workspace_dir, state_path or source_path, source_path, out_md, figures_dir)
    if summary is not None and not (workspace_dir or source_path or state_path or out_md or figures_dir):
        root = _inline_summary_root(profile, summary)
    src = summary if summary is not None else summary_path
    if src is None:
        default_sum = root / "analysis_summary.json"
        if not default_sum.exists():
            raise ValueError("必须提供 summary 或 summary_path")
        src = str(default_sum)

    figs: List[Dict[str, str]] = []
    if figures_dir:
        fd = Path(figures_dir).resolve()
        if fd.exists():
            for p in sorted(fd.glob("*.png")):
                figs.append({"name": p.name, "path": str(p), "caption": p.stem})

    dst_md = Path(out_md).resolve() if out_md else root / "experiment_report_draft.md"
    eff_state = Path(state_path).resolve() if state_path else root / "experiment_state.json"
    wf = _workflow_for_summary(eff_state, src) if isinstance(src, str) else None
    if wf is not None:
        return wf.build_draft(
            out_md=dst_md,
            figures=figs if figures_dir else None,
            experiment_meta=experiment_meta,
            include_sections_1_to_3=include_sections_1_to_3,
        )

    return generate_report_draft(
        src,
        out_md=dst_md,
        figures=figs,
        experiment_meta=experiment_meta,
        include_sections_1_to_3=include_sections_1_to_3,
    )


def run_validate_report(
    md_path: str,
    summary_path: Optional[str] = None,
    images_dir: Optional[str] = None,
    state_path: Optional[str] = None,
    profile_path: Optional[str] = None,
) -> Dict[str, Any]:
    """渲染前结构化审计闸门：占位符 + 数值单位一致性 + 过期产物检查 + 图表 + LaTeX + 字库覆盖预检。"""
    from hwlab.experiment import validate_report

    return validate_report(
        md_path=md_path,
        summary_path=summary_path,
        profile_path=profile_path,
        images_dir=images_dir,
        state_path=state_path,
    )


def _resolve_exp_state_path(
    state_path: Optional[str] = None,
    workspace_dir: Optional[str] = None,
    profile_path: Optional[str] = None,
) -> Path:
    if state_path:
        return Path(state_path).resolve()
    if workspace_dir:
        return Path(workspace_dir).resolve() / "experiment_state.json"
    profile = ProfileConfig.load(profile_path)
    _, active_ws = _resolve_active_workspace(profile)
    if active_ws and active_ws.get("workspace_dir"):
        return Path(active_ws["workspace_dir"]).resolve() / "experiment_state.json"
    return profile.paths.output_dir / "experiment_state.json"


def run_exp_status(
    state_path: Optional[str] = None,
    workspace_dir: Optional[str] = None,
    profile_path: Optional[str] = None,
) -> Dict[str, Any]:
    """查询当前实验工作流状态、产物新鲜度与集中排序后的未决问题清单。"""
    from hwlab.experiment import ExperimentWorkflow

    p = _resolve_exp_state_path(state_path=state_path, workspace_dir=workspace_dir, profile_path=profile_path)
    if not p.exists():
        raise FileNotFoundError(f"未找到实验工作流状态文件: {p}")
    return ExperimentWorkflow.load_or_create(p).snapshot()


def run_exp_resolve_issue(
    issue_id: str,
    decision: str,
    rationale: str = "",
    operation_source: str = "cli",
    decision_basis: Optional[str] = None,
    user_instruction: str = "",
    auto_reanalyze: bool = True,
    state_path: Optional[str] = None,
    workspace_dir: Optional[str] = None,
    profile_path: Optional[str] = None,
) -> Dict[str, Any]:
    """记录对 Confirmation / Suggestion 的处理决定（通道来源由系统自动盖章，严禁强关 Blocker）。"""
    from hwlab.experiment import ExperimentWorkflow

    p = _resolve_exp_state_path(state_path=state_path, workspace_dir=workspace_dir, profile_path=profile_path)
    if not p.exists():
        raise FileNotFoundError(f"未找到实验工作流状态文件: {p}")
    return ExperimentWorkflow.load_or_create(p).resolve_issue(
        issue_id=issue_id,
        decision=decision,
        rationale=rationale,
        operation_source=operation_source,
        decision_basis=decision_basis,
        user_instruction=user_instruction,
        auto_reanalyze=auto_reanalyze,
    )


def run_exp_update_data(
    patch: Dict[str, Any],
    auto_reanalyze: bool = True,
    operation_source: str = "cli",
    decision_basis: Optional[str] = None,
    reason: str = "",
    state_path: Optional[str] = None,
    workspace_dir: Optional[str] = None,
    profile_path: Optional[str] = None,
) -> Dict[str, Any]:
    """增量更新原始测量读数或实验参数（保留不可变原值+可撤回记录，并自动失效重算）。"""
    from hwlab.experiment import ExperimentWorkflow

    p = _resolve_exp_state_path(state_path=state_path, workspace_dir=workspace_dir, profile_path=profile_path)
    if not p.exists():
        raise FileNotFoundError(f"未找到实验工作流状态文件: {p}")
    return ExperimentWorkflow.load_or_create(p).update_data(
        patch=patch,
        auto_reanalyze=auto_reanalyze,
        operation_source=operation_source,
        decision_basis=decision_basis,
        reason=reason,
    )


def run_exp_revert_modification(
    mod_id: str,
    auto_reanalyze: bool = True,
    operation_source: str = "studio_ui",
    decision_basis: Optional[str] = None,
    state_path: Optional[str] = None,
    workspace_dir: Optional[str] = None,
    profile_path: Optional[str] = None,
) -> Dict[str, Any]:
    """撤回历史上的一次可逆数据修改并自动失效重算。"""
    from hwlab.experiment import ExperimentWorkflow

    p = _resolve_exp_state_path(state_path=state_path, workspace_dir=workspace_dir, profile_path=profile_path)
    if not p.exists():
        raise FileNotFoundError(f"未找到实验工作流状态文件: {p}")
    return ExperimentWorkflow.load_or_create(p).revert_modification(
        mod_id=mod_id,
        operation_source=operation_source,
        decision_basis=decision_basis,
        auto_reanalyze=auto_reanalyze,
    )


def run_exp_approve_report(
    operation_source: str = "studio_ui",
    decision_basis: Optional[str] = None,
    user_quote: str = "",
    md_path: Optional[str] = None,
    images_dir: Optional[str] = None,
    attachments: Optional[Sequence[str]] = None,
    paper: Optional[str] = None,
    header: Optional[Dict[str, str]] = None,
    state_path: Optional[str] = None,
    workspace_dir: Optional[str] = None,
    workspace_id: Optional[str] = None,
    profile_path: Optional[str] = None,
    expected_hash: Optional[str] = None,
    expected_header_revision: Optional[int] = None,
    expected_figures_hash: Optional[str] = None,
    append_files: Optional[Sequence[str]] = None,
    append_material_ids: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """最终手写渲染前的正式审核批准（生成完整 approval_manifest 与单锁防 TOCTOU 不可变快照）。"""
    from hwlab.experiment import ExperimentWorkflow

    profile = ProfileConfig.load(profile_path)
    target_ws = workspace_id or _resolve_workspace_for_path(profile, md_path)
    if target_ws:
        _, ws = _resolve_active_workspace(profile, workspace_id=target_ws)
        canonical = Path(ws["workspace_dir"]).resolve() / "experiment_state.json"
        if (state_path and Path(state_path).resolve() != canonical) or (workspace_dir and Path(workspace_dir).resolve() != canonical.parent):
            raise ValueError("工作区与审批状态不匹配")
        p = canonical
    else:
        p = _state_for_markdown(Path(md_path).resolve()) if md_path and not (state_path or workspace_dir) else None
        if p is None:
            p = _resolve_exp_state_path(state_path=state_path, workspace_dir=workspace_dir, profile_path=profile_path)
    if not p.is_file():
        raise FileNotFoundError(f"未找到实验工作流状态文件: {p}")
    wf = ExperimentWorkflow.load_or_create(p)

    eff_ws_id = _resolve_workspace_for_path(profile, p, explicit_workspace_id=workspace_id)
    if eff_ws_id:
        for path in (md_path or wf.artifacts.get("report", {}).get("md_path"), images_dir):
            if path:
                _resolve_workspace_for_path(profile, path, eff_ws_id)
    # 先若无最新校验且提供 md_path，执行一次真实校验确保不带旧错放行
    eff_md = Path(md_path).resolve() if md_path else Path(wf.artifacts.get("report", {}).get("md_path") or "")
    eff_img = Path(images_dir).resolve() if images_dir else None
    if eff_img is None and eff_md and eff_md.exists():
        recorded_dir = (wf.artifacts.get("figures") or {}).get("dir")
        candidates = [Path(recorded_dir)] if recorded_dir else []
        candidates.extend([eff_md.parent / "figures", p.parent / "figures", eff_md.parent / "output"])
        eff_img = next((candidate for candidate in candidates if candidate.is_dir()), None)
        if eff_ws_id and eff_img:
            _resolve_workspace_for_path(profile, eff_img, eff_ws_id)
    if eff_md and eff_md.exists():
        wf.run_validate(md_path=eff_md, images_dir=eff_img, profile_path=profile_path)

    paper_cfg = PaperConfig.load(paper or profile.render.paper, profile.project_root)
    paper_tpl: Optional[Path] = None
    for cand_tpl in (
        Path(paper or profile.render.paper),
        profile.project_root / (paper or profile.render.paper),
        profile.project_root / "configs" / "papers" / f"{paper_cfg.name}.yaml",
    ):
        if cand_tpl.exists() and cand_tpl.is_file():
            paper_tpl = cand_tpl.resolve()
            break

    requested = _attachment_selector(attachments, append_files, append_material_ids)
    explicit = append_files is not None or append_material_ids is not None
    # Serialize selection and header changes with approval and publication.
    with file_lock(_workspaces_file(profile) if eff_ws_id else _session_file(profile)):
        ws = {}
        items = None
        if eff_ws_id:
            reg = _load_workspace_registry(profile)
            ws = _checked_project(reg["workspaces"][eff_ws_id])
            revision = ws.get("header_revision", 0)
            if expected_header_revision is not None and expected_header_revision != revision:
                raise ValueError("表头已更新，请重新加载后再定稿")
            if _discover_raw_records(ws):
                _save_workspace_registry(profile, reg, ws)
            items = ws["materials"]
        elif explicit:
            session = _load_studio_session(profile)
            if _has_binding(session, eff_md):
                items = _document_materials(session, eff_md)
        eff_header = _effective_header(profile, ws)
        if header:
            eff_header.update({str(k): str(v) for k, v in header.items()})

        ws_atts, ws_raw_mats = _collect_workspace_approval_paths(
            profile, workspace_id=eff_ws_id, explicit_attachments=requested,
            material_ids=append_material_ids, approval_items=items if explicit else None,
            fallback_to_active=False, md_path=eff_md,
        )
        result = wf.approve_report(
            operation_source=operation_source,
            decision_basis=decision_basis,
            user_quote=user_quote,
            md_path=eff_md if (eff_md and eff_md.exists()) else None,
            images_dir=eff_img,
            attachments=ws_atts,
            template_path=paper_tpl,
            raw_material_paths=ws_raw_mats if ws_raw_mats else None,
            header=eff_header,
            strict_ui_approval=bool(profile.render.strict_ui_approval),
            expected_hash=expected_hash,
            expected_figures_hash=expected_figures_hash,
        )
        if eff_ws_id and (header is not None or "draft_header" in ws):
            ws.update(draft_header=eff_header, header_revision=revision + 1)
        if eff_ws_id and (explicit or header is not None or "draft_header" in ws):
            _save_workspace_registry(profile, reg, ws if explicit else None)
        elif not eff_ws_id and explicit and items is not None:
            atomic_write_json(_session_file(profile), session)
        return result
