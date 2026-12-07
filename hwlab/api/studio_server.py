"""
HandwritingLab 跨平台独立浏览器工作台服务 (`hwlab studio`)

安全架构（v0.3.2 加固）：
1. 默认仅绑定本机回环 `127.0.0.1`，不向局域网暴露；平板跨设备采字需显式传入 `--lan`；
2. 全接口强制随机会话 Token 认证（`X-HWLAB-Token` / SSE `?token=`，常量时间比对），
   本机回环访问 `/` 自动注入 `<meta name="hwlab-token">`，局域网非回环访问须凭带 `?token=` 的链接鉴权；
3. 严禁 `CORS *`，仅放行本机 `127.0.0.1` / `localhost` 来源；
4. 工具调用权限白名单分级：只读 / 采字写入 / 全功能写入；局域网默认 `lan_scope="capture"` 仅开放只读与在线采字；
5. 文件上传全流式分块落盘、强制单文件体积上限、扩展名 + 文件头魔数（Magic Bytes）双重校验、
   唯一安全文件名防覆盖/路径穿越，且异常时自动清理临时文件。
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import secrets
import socket
import threading
import time
import webbrowser
from pathlib import Path
from typing import Any, Dict, FrozenSet, Optional, Set

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

from hwlab import __version__
from hwlab.api.mcp_server import dispatch_tool, load_studio_html
from hwlab.config import ProfileConfig
from hwlab.service import enable_persistent_backend_cache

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
        "hwlab_build_qa_sheet",
        "hwlab_repair_glyphs",
        "hwlab_analyze_experiment",
        "hwlab_plot_experiment",
        "hwlab_generate_report",
        "hwlab_app_save_md",
        "hwlab_app_export",
        "hwlab_app_materials",
        "hwlab_app_rules",
        "hwlab_app_papers",
        "hwlab_app_train",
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
    lan_scope: str = "capture",
) -> FastAPI:
    """
    构建安全加固的 Studio FastAPI 实例：
    - session_token: 留空则自动生成高熵随机会话 Token，挂载于 app.state.session_token；
    - lan_scope: 非回环局域网客户端权限范围："capture"（默认：仅只读 + 压感采字）| "full"（完整读写）。
    """
    enable_persistent_backend_cache(True, idle_ttl_seconds=180.0)
    eff_token = (session_token or os.environ.get("HWLAB_STUDIO_TOKEN") or secrets.token_urlsafe(24)).strip()
    eff_lan_scope = "full" if str(lan_scope).strip().lower() == "full" else "capture"

    app = FastAPI(title="HandwritingLab Studio", version=__version__)
    app.state.session_token = eff_token
    app.state.lan_scope = eff_lan_scope

    # 严格本机回环 CORS，彻底杜绝任意外部网页跨域调用本地工具
    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=r"^https?://(127\.0\.0\.1|localhost)(:\d+)?$",
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "X-HWLAB-Token"],
    )
    gpu_lock = threading.Lock()

    def _verify_auth(request: Request) -> bool:
        """校验会话 Token，返回客户端是否为本机回环连接。"""
        provided = (
            request.headers.get("X-HWLAB-Token")
            or request.query_params.get("token")
            or ""
        ).strip()
        if not provided or not secrets.compare_digest(provided, eff_token):
            raise HTTPException(
                status_code=401,
                detail="未授权访问：缺少或无效的 X-HWLAB-Token（局域网访问请使用终端打印的带 ?token= 链接）",
            )
        client_host = request.client.host if request.client else None
        return _is_loopback_host(client_host)

    @app.get("/", response_class=HTMLResponse)
    def index(request: Request) -> HTMLResponse:
        client_host = request.client.host if request.client else None
        is_local = _is_loopback_host(client_host)
        q_tok = (request.query_params.get("token") or "").strip()
        allow_inject = is_local or (bool(q_tok) and secrets.compare_digest(q_tok, eff_token))
        html = load_studio_html()
        return HTMLResponse(
            content=_inject_token_into_html(html, eff_token if allow_inject else None),
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/health")
    def health() -> Dict[str, Any]:
        return {"ok": True, "version": __version__, "mode": "local_http", "auth_required": True}

    @app.post("/api/tool/{tool_name}")
    async def call_tool(tool_name: str, request: Request) -> JSONResponse:
        is_local = _verify_auth(request)
        if tool_name not in ALL_ALLOWED_TOOLS:
            raise HTTPException(status_code=403, detail=f"禁止调用未授权工具: {tool_name}")

        if not is_local and eff_lan_scope != "full":
            allowed_lan: Set[str] = set(READ_ONLY_TOOLS | CAPTURE_WRITE_TOOLS)
            if tool_name not in allowed_lan:
                raise HTTPException(
                    status_code=403,
                    detail=f"当前局域网为安全采字模式 (lan_scope=capture)，禁止跨网执行高权限写操作: {tool_name}",
                )

        try:
            body = await request.json()
            if not isinstance(body, dict):
                body = {}
        except Exception:
            body = {}
        if profile_path and "profile" not in body:
            body["profile"] = profile_path

        heavy = tool_name in (
            "hwlab_render_markdown",
            "hwlab_repair_glyphs",
            "hwlab_extract_sheets",
            "hwlab_build_qa_sheet",
            "hwlab_app_train",
        )

        def _run() -> Dict[str, Any]:
            if heavy:
                with gpu_lock:
                    return dispatch_tool(tool_name, body)
            return dispatch_tool(tool_name, body)

        try:
            data = await asyncio.to_thread(_run)
            return JSONResponse(content={"ok": True, "result": data})
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/upload/textbook")
    async def upload_textbook(
        request: Request,
        file: UploadFile = File(...),
        title: Optional[str] = None,
    ) -> JSONResponse:
        is_local = _verify_auth(request)
        if not is_local and eff_lan_scope != "full":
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
    ) -> JSONResponse:
        is_local = _verify_auth(request)
        if not is_local and eff_lan_scope != "full":
            raise HTTPException(status_code=403, detail="当前局域网采字模式禁止上传实验材料")

        profile = ProfileConfig.load(profile_path)
        dst_dir = profile.paths.output_dir.parent / "studio_materials" / "inbox"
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
                {"action": "add_paths", "kind": kind, "paths": [str(dst)], "profile": profile_path},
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
    app = create_studio_app(profile_path=profile_path, lan_scope=lan_scope)
    tok = app.state.session_token
    local_url = f"http://127.0.0.1:{port}"
    print(f"[Studio] HandwritingLab 安全画布已启动 (v{__version__})", flush=True)
    print(f"[Studio] 本机访问 : {local_url}", flush=True)

    if eff_host == "0.0.0.0" or not _is_loopback_host(eff_host):
        lan_ip = _guess_lan_ip() or "<你的电脑局域网IP>"
        print(
            f"[Studio] 局域网平板采字链接 (lan_scope={app.state.lan_scope}, 含一次性会话 Token，请勿泄露给他人):\n"
            f"         http://{lan_ip}:{port}/?token={tok}",
            flush=True,
        )

    if open_browser:
        threading.Timer(0.8, lambda: webbrowser.open(local_url)).start()
    uvicorn.run(app, host=eff_host, port=int(port), log_level="warning")
    return 0
