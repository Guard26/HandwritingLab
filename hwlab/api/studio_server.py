"""
HandwritingLab 跨平台独立浏览器工作台服务 (`hwlab studio`)

用途：
- 为 Codex CLI / DeepSeek Harness / Claude Code / 网页 AI 等暂未内置 SEP-1865 侧栏画布的平台，
  在本地浏览器中以 100% 相同的单文件 UI (`hwlab/ui/studio.html`) 提供：
  配置状态、图片版实验书检索切图、仿真手写纸实时预览、鼠标框选修字、集成导出与工作区热同步！
- 全部工具调用直接复用 `hwlab.api.mcp_server.dispatch_tool`，零重复业务逻辑。
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
import webbrowser
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

from hwlab import __version__
from hwlab.api.mcp_server import dispatch_tool, load_studio_html
from hwlab.config import ProfileConfig
from hwlab.service import enable_persistent_backend_cache


def create_studio_app(profile_path: Optional[str] = None) -> FastAPI:
    enable_persistent_backend_cache(True, idle_ttl_seconds=180.0)
    app = FastAPI(title="HandwritingLab Studio", version=__version__)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    gpu_lock = threading.Lock()

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse(content=load_studio_html())

    @app.get("/api/health")
    def health() -> Dict[str, Any]:
        return {"ok": True, "version": __version__, "mode": "local_http"}

    @app.post("/api/tool/{tool_name}")
    async def call_tool(tool_name: str, request: Request) -> JSONResponse:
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
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/upload/textbook")
    async def upload_textbook(file: UploadFile = File(...), title: Optional[str] = None) -> JSONResponse:
        profile = ProfileConfig.load(profile_path)
        tmp_dir = profile.paths.textbooks_dir / "_uploads"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        fname = Path(file.filename or "textbook.pdf").name
        dst = tmp_dir / fname
        content = await file.read()
        dst.write_bytes(content)
        try:
            res = await asyncio.to_thread(
                dispatch_tool,
                "hwlab_textbook_import",
                {"pdf_path": str(dst), "title": title, "copy_file": True, "profile": profile_path},
            )
            return JSONResponse(content={"ok": True, "result": res})
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/upload/material")
    async def upload_material(
        file: UploadFile = File(...),
        kind: str = Form("auto"),
    ) -> JSONResponse:
        profile = ProfileConfig.load(profile_path)
        dst_dir = profile.paths.output_dir.parent / "studio_materials" / "inbox"
        dst_dir.mkdir(parents=True, exist_ok=True)
        fname = Path(file.filename or "upload.bin").name
        dst = dst_dir / fname
        if dst.exists():
            dst = dst_dir / f"{dst.stem}_{int(time.time())}{dst.suffix}"
        dst.write_bytes(await file.read())
        try:
            res = await asyncio.to_thread(
                dispatch_tool,
                "hwlab_app_materials",
                {"action": "add_paths", "kind": kind, "paths": [str(dst)], "profile": profile_path},
            )
            return JSONResponse(content={"ok": True, "result": res})
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/events")
    async def watch_events() -> StreamingResponse:
        """轻量 SSE 文件热同步流：监测 studio_session.json 更新，外部 Agent 渲染或改稿时通知浏览器秒刷新。"""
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


def run_studio_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    profile_path: Optional[str] = None,
    open_browser: bool = True,
) -> int:
    import uvicorn

    url = f"http://{host}:{port}"
    print(f"[Studio] HandwritingLab 跨平台画布已启动: {url}")
    if open_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    app = create_studio_app(profile_path=profile_path)
    uvicorn.run(app, host=host, port=int(port), log_level="warning")
    return 0
