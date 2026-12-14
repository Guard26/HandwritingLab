"""
HandwritingLab 跨平台独立浏览器工作台服务 (`hwlab studio`)

安全架构（v0.5.0 双令牌与零盲信加固）：
1. 默认仅绑定本机回环 `127.0.0.1`，不向局域网暴露；平板跨设备采字需显式传入 `--lan`；
2. 双独立高熵会话 Token（`local_token` 与 `lan_token`），不单靠客户端 IP 授全权；
3. 取消本机 `/` 无条件注入 Token，仅凭启动一次性 `?token=` 链接注入对应作用域 Token 并由前端从地址栏擦除；
4. 严禁宽泛 `localhost:*` 或 `CORS *`，仅精确放行当前同端口源（或显式传入来源）；
5. 工具调用与上传按「只读 / 采字写入 / 全功能写入」分级隔离，文件读写严格受路径白名单沙箱约束。
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import secrets
import socket
import tempfile
import threading
import time
import webbrowser
from pathlib import Path
from typing import Any, Dict, FrozenSet, Optional, Sequence, Set

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from starlette.background import BackgroundTask

from hwlab import __version__
from hwlab.api.mcp_server import dispatch_tool, load_studio_html
from hwlab.config import ProfileConfig
from hwlab.service import enable_persistent_backend_cache, run_manage_materials

# ===================== 工具权限分级白名单 =====================

READ_ONLY_TOOLS: FrozenSet[str] = frozenset(
    {
        "hwlab_doctor",
        "hwlab_status",
        "hwlab_textbook_search",
        "hwlab_sheet_coverage",
        "hwlab_app_state",
        "hwlab_app_sync_check",
        "hwlab_app_page",
        "hwlab_app_glyph_compare",
        "hwlab_app_read_md",
        "hwlab_app_image_preview",
        "hwlab_app_textbook_page",
        "hwlab_app_capture_queue",
        "hwlab_validate_report",
        "hwlab_exp_status",
    }
)

CAPTURE_WRITE_TOOLS: FrozenSet[str] = frozenset(
    {
        "hwlab_app_save_char",
    }
)

FULL_WRITE_TOOLS: FrozenSet[str] = frozenset(
    {
        "hwlab_open_studio",
        "hwlab_textbook_extract",
        "hwlab_textbook_import",
        "hwlab_create_workspace",
        "hwlab_ingest_image",
        "hwlab_generate_sheet",
        "hwlab_extract_sheets",
        "hwlab_render_markdown",
        "hwlab_preview_markdown",
        "hwlab_build_qa_sheet",
        "hwlab_repair_glyphs",
        "hwlab_analyze_experiment",
        "hwlab_plot_experiment",
        "hwlab_generate_report",
        "hwlab_exp_resolve_issue",
        "hwlab_exp_update_data",
        "hwlab_exp_revert_modification",
        "hwlab_exp_approve_report",
        "hwlab_app_save_md",
        "hwlab_app_workspaces",
        "hwlab_app_approve_report",
        "hwlab_app_export",
        "hwlab_app_materials",
        "hwlab_app_library",
        "hwlab_app_patch_chars",
        "hwlab_app_rules",
        "hwlab_app_papers",
        "hwlab_app_train",
        "hwlab_app_diagnostics",
    }
)

ALL_ALLOWED_TOOLS: FrozenSet[str] = READ_ONLY_TOOLS | CAPTURE_WRITE_TOOLS | FULL_WRITE_TOOLS

# ===================== 上传体积上限与白名单 =====================

MAX_TEXTBOOK_BYTES = 200 * 1024 * 1024   # 200 MB
MAX_MATERIAL_BYTES = 50 * 1024 * 1024    # 50 MB
STREAM_CHUNK_BYTES = 256 * 1024          # 256 KB

ALLOWED_TEXTBOOK_EXTS: FrozenSet[str] = frozenset({".pdf"})
ALLOWED_MATERIAL_EXTS: FrozenSet[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".pdf", ".ppt", ".pptx", ".docx", ".md", ".txt", ".csv", ".xlsx"}
)


def _is_loopback_host(host: Optional[str]) -> bool:
    if not host:
        return False
    h = host.strip().lower()
    return h in ("127.0.0.1", "::1", "localhost", "testclient") or h.startswith("::ffff:127.")


def _sanitize_stem(raw_name: str, fallback: str = "upload") -> str:
    stem = Path(raw_name or fallback).stem
    cleaned = re.sub(r"[^\w\u4e00-\u9fff-]+", "_", stem).strip("._-")
    return (cleaned[:48] or fallback)


def validate_file_magic(ext: str, head: bytes) -> bool:
    """结合扩展名与文件头魔数做双重校验，拦截伪造扩展名或二进制恶意文件。"""
    e = ext.lower()
    if not head:
        return False
    if e == ".pdf":
        return head.startswith(b"%PDF-")
    if e == ".png":
        return head.startswith(b"\x89PNG\r\n\x1a\n")
    if e in (".jpg", ".jpeg"):
        return head.startswith(b"\xff\xd8\xff")
    if e == ".webp":
        return len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WEBP"
    if e == ".bmp":
        return head.startswith(b"BM")
    if e in (".pptx", ".docx", ".xlsx"):
        return head.startswith((b"PK\x03\x04", b"PK\x05\x06"))
    if e == ".ppt":
        return head.startswith(b"\xd0\xcf\x11\xe0")
    if e in (".md", ".txt", ".csv"):
        return b"\x00" not in head[:4096]
    return False


async def _stream_save_upload(
    file: UploadFile,
    dst_dir: Path,
    allowed_exts: FrozenSet[str],
    max_bytes: int,
    fallback_stem: str = "file",
) -> Path:
    """分块流式写盘 + 大小上限 + 文件头魔数校验 + 唯一安全文件名 + 异常自动清理。"""
    orig_name = Path(file.filename or f"{fallback_stem}.bin").name
    ext = Path(orig_name).suffix.lower()
    if ext not in allowed_exts:
        raise HTTPException(
            status_code=400,
            detail=f"不支持的文件类型 ({ext or '无后缀'})，仅允许: {', '.join(sorted(allowed_exts))}",
        )

    dst_dir.mkdir(parents=True, exist_ok=True)
    safe_stem = _sanitize_stem(orig_name, fallback=fallback_stem)
    unique_name = f"{safe_stem}_{secrets.token_hex(4)}{ext}"
    dst_path = (dst_dir / unique_name).resolve()
    if dst_path.parent != dst_dir.resolve():
        raise HTTPException(status_code=400, detail="非法文件路径")

    tmp_path = dst_path.with_suffix(ext + ".part")
    total_written = 0
    first_chunk_checked = False
    try:
        with open(tmp_path, "wb") as out_f:
            while True:
                chunk = await file.read(STREAM_CHUNK_BYTES)
                if not chunk:
                    break
                if not first_chunk_checked:
                    first_chunk_checked = True
                    if not validate_file_magic(ext, chunk[:4096]):
                        raise HTTPException(
                            status_code=400,
                            detail=f"文件内容校验失败：文件头与 {ext} 格式不匹配",
                        )
                total_written += len(chunk)
                if total_written > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"文件体积超过上限 ({max_bytes // (1024 * 1024)} MB)",
                    )
                out_f.write(chunk)
        if total_written == 0:
            raise HTTPException(status_code=400, detail="不允许上传空文件")
        os.replace(str(tmp_path), str(dst_path))
        return dst_path
    except Exception:
        for p in (tmp_path, dst_path):
            try:
                if p.exists():
                    p.unlink()
            except OSError:
                pass
        raise


def _inject_token_into_html(html: str, token: Optional[str]) -> str:
    if not token:
        return html
    meta = f'<meta name="hwlab-token" content="{token}">'
    if "<head>" in html:
        return html.replace("<head>", f"<head>\n  {meta}", 1)
    return meta + html


def create_studio_app(
    profile_path: Optional[str] = None,
    session_token: Optional[str] = None,
    lan_token: Optional[str] = None,
    lan_scope: str = "capture",
    port: Optional[int] = None,
    allowed_origins: Optional[Sequence[str]] = None,
) -> FastAPI:
    """
    构建安全加固的 Studio FastAPI 实例：
    - session_token (local_token): 本机全权会话令牌；
    - lan_token: 局域网跨设备专用令牌（与本机令牌严格分离，受 lan_scope 约束）；
    - lan_scope: 持有 lan_token 客户端的权限范围："capture"（默认：仅只读 + 压感采字）| "full"（完整读写）；
    - port / allowed_origins: 仅放行精确同端口起源，彻底封堵本机其他端口恶意跨域访问。
    """
    enable_persistent_backend_cache(True, idle_ttl_seconds=180.0)
    local_tok = (session_token or os.environ.get("HWLAB_STUDIO_TOKEN") or secrets.token_urlsafe(24)).strip()
    eff_lan_tok = (lan_token or os.environ.get("HWLAB_STUDIO_LAN_TOKEN") or secrets.token_urlsafe(24)).strip()
    if eff_lan_tok == local_tok:
        eff_lan_tok = secrets.token_urlsafe(24)
    eff_lan_scope = "full" if str(lan_scope).strip().lower() == "full" else "capture"

    app = FastAPI(title="HandwritingLab Studio", version=__version__)
    app.state.session_token = local_tok
    app.state.local_token = local_tok
    app.state.lan_token = eff_lan_tok
    app.state.lan_scope = eff_lan_scope

    # 精确同端口 CORS：仅放行显式端口对应的本机起源，绝不对任意 localhost:* 敞开大门
    cors_origins: list[str] = []
    if port is not None:
        cors_origins.extend([f"http://127.0.0.1:{int(port)}", f"http://localhost:{int(port)}"])
    if allowed_origins:
        for orig in allowed_origins:
            s = str(orig).strip().rstrip("/")
            if s and s != "*" and s not in cors_origins:
                cors_origins.append(s)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "X-HWLAB-Token"],
    )
    gpu_lock = threading.Lock()

    def _verify_auth(request: Request) -> str:
        """
        双令牌恒定时间校验，不单靠源 IP 授全权：
        - 匹配 local_token -> 返回 "local"（若请求来自非回环地址则直接拒绝，防止本机令牌跨网滥用）；
        - 匹配 lan_token -> 返回 "lan"（权限严格受 eff_lan_scope 约束）。
        """
        provided = (
            request.headers.get("X-HWLAB-Token")
            or request.query_params.get("token")
            or ""
        ).strip()
        if provided and secrets.compare_digest(provided, local_tok):
            client_host = request.client.host if request.client else None
            if not _is_loopback_host(client_host):
                raise HTTPException(status_code=403, detail="禁止从非回环地址使用本机主会话令牌")
            return "local"
        if provided and secrets.compare_digest(provided, eff_lan_tok):
            return "lan"
        raise HTTPException(
            status_code=401,
            detail="未授权访问：缺少或无效的会话令牌（请使用启动时打印的带 ?token= 安全链接打开页面）",
        )

    @app.get("/", response_class=HTMLResponse)
    def index(request: Request) -> HTMLResponse:
        # 取消回环无条件注入 Token！仅当 ?token= 匹配其中之一时才将对应的单域 Token 注入页面
        q_tok = (request.query_params.get("token") or "").strip()
        injected: Optional[str] = None
        if q_tok and secrets.compare_digest(q_tok, local_tok):
            client_host = request.client.host if request.client else None
            if _is_loopback_host(client_host):
                injected = local_tok
        elif q_tok and secrets.compare_digest(q_tok, eff_lan_tok):
            injected = eff_lan_tok
        html = load_studio_html()
        return HTMLResponse(
            content=_inject_token_into_html(html, injected),
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/health")
    def health() -> Dict[str, Any]:
        return {"ok": True, "version": __version__, "mode": "local_http", "auth_required": True, "dual_token": True}

    @app.post("/api/tool/{tool_name}")
    async def call_tool(tool_name: str, request: Request) -> JSONResponse:
        role = _verify_auth(request)
        if tool_name == "hwlab_app_diagnostics" and role != "local":
            raise HTTPException(status_code=403, detail="请在本机 Studio 导出诊断日志")
        if tool_name not in ALL_ALLOWED_TOOLS:
            raise HTTPException(status_code=403, detail=f"禁止调用未授权工具: {tool_name}")

        if role == "lan" and eff_lan_scope != "full":
            allowed_lan: Set[str] = set(READ_ONLY_TOOLS | CAPTURE_WRITE_TOOLS)
            if tool_name not in allowed_lan:
                raise HTTPException(
                    status_code=403,
                    detail=f"当前局域网令牌为安全采字作用域 (lan_scope=capture)，禁止执行高权限写操作: {tool_name}",
                )

        try:
            body = await request.json()
            if not isinstance(body, dict):
                body = {}
        except Exception:
            body = {}
        # The Studio instance owns its profile and workspace registry.
        body["profile"] = profile_path
        if (role == "lan" and tool_name == "hwlab_app_workspaces"
                and str(body.get("action") or "list").strip().lower() == "choose_dir"):
            raise HTTPException(status_code=403, detail="仅限本机 Studio 打开系统目录选择器")

        heavy = tool_name in (
            "hwlab_render_markdown",
            "hwlab_preview_markdown",
            "hwlab_repair_glyphs",
            "hwlab_extract_sheets",
            "hwlab_build_qa_sheet",
            "hwlab_app_train",
        )

        def _run() -> Dict[str, Any]:
            c_source = "studio_ui" if role == "local" else "lan_capture"
            if heavy:
                with gpu_lock:
                    return dispatch_tool(tool_name, body, caller_source=c_source)
            return dispatch_tool(tool_name, body, caller_source=c_source)

        try:
            data = await asyncio.to_thread(_run)
            return JSONResponse(content={"ok": True, "result": data})
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/export/pdf")
    async def download_pdf(request: Request) -> FileResponse:
        if _verify_auth(request) != "local":
            raise HTTPException(status_code=403, detail="请在本机 Studio 导出 PDF")
        try:
            body = await request.json()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="无法读取导出请求") from exc
        if not isinstance(body, dict) or not isinstance(body.get("expected_preview_dir"), str) or not body["expected_preview_dir"]:
            raise HTTPException(status_code=400, detail="无法读取导出请求")

        def _prepare() -> FileResponse:
            staging = tempfile.TemporaryDirectory(prefix="hwlab_pdf_")
            try:
                result = dispatch_tool("hwlab_app_export", {
                    "profile": profile_path,
                    "workspace_id": body.get("workspace_id"),
                    "expected_preview_dir": body.get("expected_preview_dir"),
                    "append_material_ids": body.get("append_material_ids"),
                    "export_format": "pdf",
                    "target_dir": staging.name,
                    "filename": "report.pdf",
                }, caller_source="studio_ui")
                return FileResponse(
                    result["exported_path"], media_type="application/pdf", filename="report.pdf",
                    headers={
                        "Cache-Control": "no-store",
                        "X-HWLAB-Body-Pages": str(result["body_pages"]),
                        "X-HWLAB-Attachment-Pages": str(result["appended_pages"]),
                        "X-HWLAB-Total-Pages": str(result["total_pages"]),
                        "X-HWLAB-PDF-Over-Limit": "1" if result.get("compression_warning") else "0",
                    },
                    background=BackgroundTask(staging.cleanup),
                )
            except Exception:
                staging.cleanup()
                raise

        try:
            return await asyncio.to_thread(_prepare)
        except PermissionError as exc:
            detail = "无法写入系统临时目录，请检查系统目录权限后重试。" if exc.errno else str(exc)
            raise HTTPException(status_code=400, detail=detail) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/upload/textbook")
    async def upload_textbook(
        request: Request,
        file: UploadFile = File(...),
        title: Optional[str] = None,
    ) -> JSONResponse:
        role = _verify_auth(request)
        if role == "lan" and eff_lan_scope != "full":
            raise HTTPException(status_code=403, detail="当前局域网采字模式禁止上传教材 PDF")

        profile = ProfileConfig.load(profile_path)
        tmp_dir = profile.paths.textbooks_dir / "_uploads"
        dst = await _stream_save_upload(
            file=file,
            dst_dir=tmp_dir,
            allowed_exts=ALLOWED_TEXTBOOK_EXTS,
            max_bytes=MAX_TEXTBOOK_BYTES,
            fallback_stem="textbook",
        )
        try:
            res = await asyncio.to_thread(
                dispatch_tool,
                "hwlab_textbook_import",
                {"pdf_path": str(dst), "title": title, "copy_file": True, "profile": profile_path},
            )
            return JSONResponse(content={"ok": True, "result": res})
        except Exception as exc:
            try:
                dst.unlink(missing_ok=True)
            except OSError:
                pass
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/upload/material")
    async def upload_material(
        request: Request,
        file: UploadFile = File(...),
        kind: str = Form("auto"),
        workspace_id: Optional[str] = Form(None),
        md_path: Optional[str] = Form(None),
    ) -> JSONResponse:
        role = _verify_auth(request)
        if role == "lan" and eff_lan_scope != "full":
            raise HTTPException(status_code=403, detail="当前局域网采字模式禁止上传实验材料")

        profile = ProfileConfig.load(profile_path)
        try:
            materials = run_manage_materials(action="list", workspace_id=workspace_id, profile_path=profile_path,
                                             md_path=md_path or "")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        workspace_id = materials["workspace_id"]
        dst_dir = profile.paths.output_dir.parent / "studio_materials" / (workspace_id or "inbox")
        dst = await _stream_save_upload(
            file=file,
            dst_dir=dst_dir,
            allowed_exts=ALLOWED_MATERIAL_EXTS,
            max_bytes=MAX_MATERIAL_BYTES,
            fallback_stem="material",
        )
        try:
            res = await asyncio.to_thread(
                dispatch_tool,
                "hwlab_app_materials",
                {
                    "action": "add_paths",
                    "kind": kind,
                    "paths": [str(dst)],
                    "workspace_id": workspace_id,
                    "md_path": md_path or "",
                    "profile": profile_path,
                },
                "studio_ui",
            )
            return JSONResponse(content={"ok": True, "result": res})
        except Exception as exc:
            try:
                dst.unlink(missing_ok=True)
            except OSError:
                pass
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/events")
    async def watch_events(request: Request) -> StreamingResponse:
        """轻量 SSE 文件热同步流（强制校验会话 Token）。"""
        _verify_auth(request)
        profile = ProfileConfig.load(profile_path)
        sf = profile.paths.output_dir.parent / "studio_session.json"

        async def _gen():
            last_mtime = sf.stat().st_mtime if sf.exists() else 0.0
            yield f"data: {json.dumps({'type': 'connected', 'ts': int(time.time())})}\n\n"
            while True:
                await asyncio.sleep(1.5)
                cur_mtime = sf.stat().st_mtime if sf.exists() else 0.0
                if cur_mtime > last_mtime:
                    last_mtime = cur_mtime
                    yield f"data: {json.dumps({'type': 'session_updated', 'mtime': cur_mtime})}\n\n"

        return StreamingResponse(_gen(), media_type="text/event-stream")

    return app


def _guess_lan_ip() -> Optional[str]:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
        finally:
            s.close()
    except Exception:
        return None


def run_studio_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    profile_path: Optional[str] = None,
    open_browser: bool = True,
    lan: bool = False,
    lan_scope: str = "capture",
) -> int:
    import uvicorn

    eff_host = "0.0.0.0" if lan else host
    app = create_studio_app(profile_path=profile_path, lan_scope=lan_scope, port=int(port))
    local_tok = app.state.local_token
    lan_tok = app.state.lan_token
    local_url = f"http://127.0.0.1:{port}/?token={local_tok}"
    print(f"FreeHand Studio (hwlab) 安全画布已启动 (v{__version__})", flush=True)
    print(f"[Studio] 本机安全链接 (请勿分享给他人) : {local_url}", flush=True)

    if eff_host == "0.0.0.0" or not _is_loopback_host(eff_host):
        lan_ip = _guess_lan_ip() or "<你的电脑局域网IP>"
        print(
            f"[Studio] 局域网平板采字专用链接 (lan_scope={app.state.lan_scope}，权限独立隔离):\n"
            f"         http://{lan_ip}:{port}/?token={lan_tok}",
            flush=True,
        )

    if open_browser:
        threading.Timer(0.8, lambda: webbrowser.open(local_url)).start()
    uvicorn.run(app, host=eff_host, port=int(port), log_level="warning")
    return 0
