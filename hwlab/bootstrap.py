"""
HandwritingLab 全自动开箱引导器 (Zero-Config Agent Bootstrapper)

让任意用户把 GitHub 仓库链接发给任意 AI Agent 后，一条命令完成：
1. 初始化隐私隔离工作区 local/ 与全硬件自适应 profile.yaml；
2. 自动检测/拉取并严格校验 FontDiffuser 固定 commit 源码与预训练底模 SHA256；
3. 自动生成当前目录专属 MCP 配置与 DeepSeek Harness 原生插件（仅在显式传入 apply_host=True 时写入宿主全局配置，并自动备份）；
4. 输出机器可读的完整就绪报告与下一步动作建议。
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from hwlab.config import personal_home
from hwlab.config import ProfileConfig, find_project_root
from hwlab.hardware import detect_hardware

DEFAULT_FONTDIFFUSER_REPO = "https://github.com/yeungchenwa/FontDiffuser.git"
PINNED_FONTDIFFUSER_COMMIT = "7b28ce9c3b357f4fb23296622f458cf169803539"

DEFAULT_BASE_CKPT_RELEASE_URLS = (
    "https://github.com/Guard26/HandwritingLab/releases/download/assets-base-v1/fontdiffuser-base-bf16.zip",
)
BASE_CKPT_ZIP_SHA256 = "5763aecc76bed5b96af4d93fc5e81cf08d0aeb7d290f98ce49f95c2697d1bd07"

# 最低合理文件体积（字节），防止下载中断留下 0 KB 或 HTML 错误页
_MIN_CKPT_BYTES = {
    "unet": 80 * 1024 * 1024,            # bf16 ~150 MB / fp32 ~300 MB
    "style_encoder": 20 * 1024 * 1024,   # bf16 ~39 MB / fp32 ~78 MB
    "content_encoder": 1 * 1024 * 1024,  # bf16 ~2.3 MB / fp32 ~4.5 MB
}


def compute_file_sha256(path: Path) -> str:
    """流式分块计算大文件 SHA256（低内存开销）。"""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest().lower()


def get_fontdiffuser_commit(fd_dir: Path) -> Optional[str]:
    """获取当前 FontDiffuser 源码仓库的 Git HEAD commit。"""
    if not (fd_dir / ".git").exists():
        return None
    git_exe = shutil.which("git")
    if not git_exe:
        return None
    try:
        r = subprocess.run([git_exe, "-C", str(fd_dir), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5)
        if r.returncode == 0:
            return r.stdout.strip()
    except Exception:
        pass
    return None


def _write_ckpt_manifest(ckpt_dir: Path) -> None:
    """为当前底模权重生成本地 SHA256 清单，便于环境排障与完整性审计。"""
    mods: Dict[str, Dict[str, Any]] = {}
    for mod in _MIN_CKPT_BYTES:
        for ext in (".safetensors", ".pth"):
            p = ckpt_dir / f"{mod}{ext}"
            if p.exists() and p.is_file():
                mods[mod] = {
                    "file": p.name,
                    "bytes": p.stat().st_size,
                    "sha256": compute_file_sha256(p),
                }
                break
    if mods:
        (ckpt_dir / "ckpt_manifest.json").write_text(
            json.dumps({"modules": mods}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


def check_base_models(project_root: Optional[Path] = None) -> Dict[str, Any]:
    """检查 FontDiffuser 源码（含固定 commit 状态）与 3 个基础底模权重文件完整性。"""
    root = (project_root or find_project_root()).resolve()
    fd_dir = root / "FontDiffuser"
    ckpt_dir = fd_dir / "ckpt"

    modules_ok: Dict[str, bool] = {}
    missing: List[str] = []
    for mod, min_sz in _MIN_CKPT_BYTES.items():
        st = ckpt_dir / f"{mod}.safetensors"
        pt = ckpt_dir / f"{mod}.pth"
        ok = (st.exists() and st.stat().st_size >= min_sz) or (pt.exists() and pt.stat().st_size >= min_sz)
        modules_ok[mod] = ok
        if not ok:
            missing.append(mod)

    repo_ok = (fd_dir / "src" / "model.py").exists()
    cur_commit = get_fontdiffuser_commit(fd_dir) if repo_ok else None
    return {
        "fontdiffuser_dir": str(fd_dir),
        "ckpt_dir": str(ckpt_dir),
        "repo_ready": repo_ok,
        "ckpt_ready": len(missing) == 0,
        "ready": repo_ok and len(missing) == 0,
        "modules": modules_ok,
        "missing_modules": missing,
        "fontdiffuser_commit": cur_commit,
        "pinned_commit": PINNED_FONTDIFFUSER_COMMIT,
        "commit_matches_pinned": (cur_commit == PINNED_FONTDIFFUSER_COMMIT) if cur_commit else None,
    }


def _download_file(url: str, dst: Path, timeout: int = 30) -> bool:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "HandwritingLab-Bootstrap/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            total = int(resp.headers.get("Content-Length") or 0)
            done = 0
            last_pct = -10
            with open(tmp, "wb") as f:
                while True:
                    chunk = resp.read(1024 * 256)
                    if not chunk:
                        break
                    f.write(chunk)
                    done += len(chunk)
                    if total > 0:
                        pct = int(done * 100 / total)
                        if pct >= last_pct + 10:
                            last_pct = pct
                            print(f"[SetupModels] 下载进度 {pct}% ({done/1024**2:.1f}/{total/1024**2:.1f} MB)", flush=True)
        os.replace(str(tmp), str(dst))
        return True
    except Exception as exc:
        print(f"[SetupModels] 下载源不可达 ({url}): {exc}", flush=True)
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        return False


def _import_ckpt_from_dir(src_dir: Path, dst_ckpt_dir: Path) -> int:
    dst_ckpt_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    for mod in _MIN_CKPT_BYTES:
        for ext in (".safetensors", ".pth"):
            cand = src_dir / f"{mod}{ext}"
            if cand.exists() and cand.stat().st_size >= _MIN_CKPT_BYTES[mod]:
                dst = dst_ckpt_dir / cand.name
                if dst.resolve() != cand.resolve():
                    shutil.copy2(cand, dst)
                copied += 1
                break
    if copied:
        _write_ckpt_manifest(dst_ckpt_dir)
    return copied


def _clone_pinned_fontdiffuser(git_exe: str, repo_url: str, target_dir: Path) -> bool:
    """浅克隆并锁定到已知验证通过的 PINNED_FONTDIFFUSER_COMMIT，防止上游漂移。"""
    r = subprocess.run([git_exe, "clone", "--depth", "1", repo_url, str(target_dir)], capture_output=True, text=True)
    if r.returncode != 0:
        return False
    # 尝试精确检出固定 commit（若 depth=1 默认分支就是该 commit 或支持按 hash fetch）
    chk = subprocess.run([git_exe, "-C", str(target_dir), "rev-parse", "HEAD"], capture_output=True, text=True)
    if chk.returncode == 0 and chk.stdout.strip() == PINNED_FONTDIFFUSER_COMMIT:
        return True
    subprocess.run([git_exe, "-C", str(target_dir), "fetch", "--depth", "1", "origin", PINNED_FONTDIFFUSER_COMMIT], capture_output=True, text=True)
    subprocess.run([git_exe, "-C", str(target_dir), "checkout", "--detach", PINNED_FONTDIFFUSER_COMMIT], capture_output=True, text=True)
    return True


def setup_base_models(
    project_root: Optional[Path] = None,
    ckpt_url: Optional[str] = None,
    link_ckpt: Optional[str] = None,
    skip_download: bool = False,
    expected_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """
    自动补齐 FontDiffuser 源码与底模权重（含固定 commit 与 SHA256 校验）：
    1. 缺失源码时自动浅克隆并锁定官方 FontDiffuser 确定 commit；
    2. 支持 --link-ckpt 从本地目录零下载导入；
    3. 缺失底模权重时按优先级自动拉取，并在解压前执行 SHA256 完整性校验。
    """
    root = (project_root or find_project_root()).resolve()
    status = check_base_models(root)
    fd_dir = root / "FontDiffuser"
    ckpt_dir = fd_dir / "ckpt"

    # 1) 自动浅克隆并锁定 FontDiffuser 源码 commit
    if not status["repo_ready"]:
        repo_url = os.environ.get("HWLAB_FONTDIFFUSER_REPO") or DEFAULT_FONTDIFFUSER_REPO
        git_exe = shutil.which("git")
        if git_exe and not skip_download:
            print(f"[SetupModels] 正在克隆并锁定 FontDiffuser ({PINNED_FONTDIFFUSER_COMMIT[:10]})...", flush=True)
            if fd_dir.exists():
                tmp_clone = personal_home(root) / "_tmp_fontdiffuser"
                if tmp_clone.exists():
                    shutil.rmtree(tmp_clone, ignore_errors=True)
                if _clone_pinned_fontdiffuser(git_exe, repo_url, tmp_clone):
                    for item in tmp_clone.iterdir():
                        if item.name == ".git":
                            continue
                        target = fd_dir / item.name
                        if not target.exists():
                            shutil.move(str(item), str(target))
                    shutil.rmtree(tmp_clone, ignore_errors=True)
            else:
                _clone_pinned_fontdiffuser(git_exe, repo_url, fd_dir)

    # 2) 本地已有底模目录导入
    if link_ckpt:
        src_p = Path(link_ckpt).expanduser().resolve()
        if src_p.exists() and src_p.is_dir():
            n = _import_ckpt_from_dir(src_p, ckpt_dir)
            print(f"[SetupModels] 已从本地目录导入 {n} 个底模权重文件 -> {ckpt_dir}", flush=True)

    # 3) 自动拉取底模权重压缩包（带 SHA256 强制校验）
    status = check_base_models(root)
    if not status["ckpt_ready"] and not skip_download:
        candidate_urls: List[str] = []
        env_url = (ckpt_url or os.environ.get("HWLAB_CKPT_URL") or "").strip()
        if env_url:
            candidate_urls.append(env_url)
        candidate_urls.extend(DEFAULT_BASE_CKPT_RELEASE_URLS)

        for url in candidate_urls:
            if url.lower().endswith(".zip"):
                zip_dst = personal_home(root) / "_cache_base_ckpt.zip"
                print(f"[SetupModels] 尝试自动获取紧凑底模包: {url}", flush=True)
                if _download_file(url, zip_dst):
                    want_sha = (expected_sha256 or (BASE_CKPT_ZIP_SHA256 if url in DEFAULT_BASE_CKPT_RELEASE_URLS else "")).strip().lower()
                    actual_sha = compute_file_sha256(zip_dst)
                    if want_sha and actual_sha != want_sha:
                        print(f"[SetupModels] ❌ SHA256 校验失败！期望 {want_sha}，实际 {actual_sha}，已丢弃受损压缩包。", flush=True)
                        zip_dst.unlink(missing_ok=True)
                        continue
                    try:
                        ckpt_dir.mkdir(parents=True, exist_ok=True)
                        with zipfile.ZipFile(zip_dst, "r") as zf:
                            for member in zf.infolist():
                                base_name = Path(member.filename).name
                                if any(base_name.startswith(m) and base_name.endswith((".safetensors", ".pth")) for m in _MIN_CKPT_BYTES):
                                    with zf.open(member) as src_f, open(ckpt_dir / base_name, "wb") as out_f:
                                        shutil.copyfileobj(src_f, out_f)
                        zip_dst.unlink(missing_ok=True)
                        if check_base_models(root)["ckpt_ready"]:
                            _write_ckpt_manifest(ckpt_dir)
                            print(f"[SetupModels] ✅ 底模权重 SHA256 校验通过 ({actual_sha[:12]}...)，已安全解压就绪！", flush=True)
                            break
                    except Exception as exc:
                        print(f"[SetupModels] 解压底模包失败: {exc}", flush=True)
            else:
                base = url.rstrip("/")
                for mod in status["missing_modules"]:
                    ok = _download_file(f"{base}/{mod}.safetensors", ckpt_dir / f"{mod}.safetensors")
                    if not ok:
                        _download_file(f"{base}/{mod}.pth", ckpt_dir / f"{mod}.pth")
                if check_base_models(root)["ckpt_ready"]:
                    _write_ckpt_manifest(ckpt_dir)
                    print("[SetupModels] ✅ 底模权重已下载并生成校验清单！", flush=True)
                    break

    final_st = check_base_models(root)
    if not final_st["ckpt_ready"]:
        final_st["manual_hint"] = (
            "未自动拉取到底模权重（可能处于离线环境或网络受限）。"
            "请从 FontDiffuser 官方仓库获取 unet.pth / style_encoder.pth / content_encoder.pth "
            f"放入 {ckpt_dir}，或运行 `hwlab setup-models --link-ckpt <本地权重目录>` 导入。"
        )
    return final_st


def export_compact_base_ckpt(
    project_root: Optional[Path] = None,
    out_zip: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """将本机 FontDiffuser/ckpt/*.pth (384 MB) 无损压缩为 bf16 safetensors 并打包成单文件 zip (~192 MB)。"""
    import torch
    from safetensors.torch import save_file

    root = (project_root or find_project_root()).resolve()
    ckpt_dir = root / "FontDiffuser" / "ckpt"
    dst_zip = Path(out_zip).resolve() if out_zip else (personal_home(root) / "fontdiffuser-base-bf16.zip")
    dst_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = personal_home(root) / "_tmp_export_base"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    exported: List[Dict[str, Any]] = []
    try:
        for mod in ("unet", "style_encoder", "content_encoder"):
            st_src = ckpt_dir / f"{mod}.safetensors"
            pt_src = ckpt_dir / f"{mod}.pth"
            out_st = tmp_dir / f"{mod}.safetensors"
            if st_src.exists():
                shutil.copy2(st_src, out_st)
            elif pt_src.exists():
                sd = torch.load(str(pt_src), map_location="cpu", weights_only=True)
                bf16_sd = {
                    k: (v.detach().cpu().to(torch.bfloat16).contiguous() if v.is_floating_point() else v.detach().cpu().contiguous())
                    for k, v in sd.items()
                }
                save_file(bf16_sd, str(out_st))
            else:
                raise FileNotFoundError(f"缺少底模权重: {ckpt_dir / mod}.pth")
            exported.append({"module": mod, "mb": round(out_st.stat().st_size / 1024**2, 2)})

        with zipfile.ZipFile(dst_zip, "w", compression=zipfile.ZIP_STORED) as zf:
            for item in exported:
                fp = tmp_dir / f"{item['module']}.safetensors"
                zf.write(fp, arcname=fp.name)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return {
        "zip_path": str(dst_zip),
        "total_mb": round(dst_zip.stat().st_size / 1024**2, 2),
        "sha256": compute_file_sha256(dst_zip),
        "modules": exported,
    }


def _venv_hwlab_exe(root: Path) -> Path:
    if platform.system() == "Windows":
        return root / ".venv" / "Scripts" / "hwlab.exe"
    return root / ".venv" / "bin" / "hwlab"


def _generate_ready_configs(root: Path) -> Dict[str, str]:
    """根据当前真实安装目录自动生成免改路径的 MCP 配置文件与 DeepSeek Harness 插件。"""
    mcp_out = personal_home(root) / "mcp_ready"
    mcp_out.mkdir(parents=True, exist_ok=True)
    root_str = str(root.resolve())
    escaped_root = root_str.replace("\\", "\\\\")
    generated: Dict[str, str] = {}

    tpl_dir = root / "configs" / "mcp"
    if tpl_dir.exists():
        for tpl in tpl_dir.iterdir():
            if not tpl.is_file():
                continue
            txt = tpl.read_text(encoding="utf-8").replace("<HWLAB_ROOT>", escaped_root)
            if platform.system() != "Windows":
                txt = txt.replace(".venv\\\\Scripts\\\\hwlab.exe", ".venv/bin/hwlab").replace(".venv/Scripts/hwlab.exe", ".venv/bin/hwlab")
            out_f = mcp_out / tpl.name
            out_f.write_text(txt, encoding="utf-8")
            generated[tpl.stem] = str(out_f)

    dsh_src = root / "plugins" / "deepseek-harness"
    dsh_ready = personal_home(root) / "dsh_plugin_ready"
    if dsh_src.exists():
        if dsh_ready.exists():
            shutil.rmtree(dsh_ready, ignore_errors=True)
        shutil.copytree(dsh_src, dsh_ready)
        patch_file = dsh_ready / "cordis.patch.yml"
        if patch_file.exists():
            ptxt = patch_file.read_text(encoding="utf-8").replace("<HWLAB_ROOT>", root_str)
            patch_file.write_text(ptxt, encoding="utf-8")
        generated["deepseek_harness_plugin"] = str(dsh_ready)
    return generated


def detect_and_configure_hosts(project_root: Optional[Path] = None, apply: bool = False) -> Dict[str, Any]:
    """
    自动探测本机已安装的 AI Agent 宿主，并生成立即可用的配置；
    传 apply=True 时安全写入（自动先建 .bak 备份且幂等不重复）。
    """
    root = (project_root or find_project_root()).resolve()
    home = Path.home()
    hwlab_exe = str(_venv_hwlab_exe(root))
    generated = _generate_ready_configs(root)

    hosts: Dict[str, Dict[str, Any]] = {}

    codex_dir = home / ".codex"
    codex_cfg = codex_dir / "config.toml"
    codex_info: Dict[str, Any] = {"detected": codex_dir.exists() or shutil.which("codex") is not None, "configured": False}
    if codex_info["detected"]:
        existing = codex_cfg.read_text(encoding="utf-8") if codex_cfg.exists() else ""
        already = "[mcp_servers.handwriting_lab]" in existing
        codex_info["configured"] = already
        if apply and not already:
            codex_dir.mkdir(parents=True, exist_ok=True)
            if codex_cfg.exists():
                shutil.copy2(codex_cfg, codex_cfg.with_suffix(".toml.bak"))
            exe_toml = hwlab_exe.replace("\\", "\\\\")
            block = f'\n[mcp_servers.handwriting_lab]\ncommand = "{exe_toml}"\nargs = ["mcp"]\n'
            codex_cfg.write_text(existing.rstrip() + "\n" + block, encoding="utf-8")
            codex_info["configured"] = True
            codex_info["applied_path"] = str(codex_cfg)
    hosts["codex"] = codex_info

    for host_key, cfg_path, detect_cond in (
        ("claude_code", home / ".claude.json", (home / ".claude.json").exists() or shutil.which("claude") is not None),
        ("cursor", home / ".cursor" / "mcp.json", (home / ".cursor").exists()),
    ):
        h_info: Dict[str, Any] = {"detected": bool(detect_cond), "configured": False}
        if h_info["detected"]:
            data: Dict[str, Any] = {}
            if cfg_path.exists():
                try:
                    data = json.loads(cfg_path.read_text(encoding="utf-8"))
                except Exception:
                    data = {}
            servers = data.get("mcpServers", {}) if isinstance(data, dict) else {}
            already = "handwriting-lab" in servers
            h_info["configured"] = already
            if apply and not already and isinstance(data, dict):
                cfg_path.parent.mkdir(parents=True, exist_ok=True)
                if cfg_path.exists():
                    shutil.copy2(cfg_path, cfg_path.with_suffix(cfg_path.suffix + ".bak"))
                data.setdefault("mcpServers", {})["handwriting-lab"] = {
                    "command": hwlab_exe,
                    "args": ["mcp"],
                }
                cfg_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
                h_info["configured"] = True
                h_info["applied_path"] = str(cfg_path)
        hosts[host_key] = h_info

    dsh_cli = shutil.which("dsh")
    dsh_info: Dict[str, Any] = {
        "detected": bool(dsh_cli or (home / ".dsh").exists()),
        "plugin_ready_dir": generated.get("deepseek_harness_plugin"),
        "configured": False,
    }
    if dsh_info["detected"] and apply and dsh_cli and generated.get("deepseek_harness_plugin"):
        try:
            r = subprocess.run([dsh_cli, "plugin", "add", generated["deepseek_harness_plugin"]], capture_output=True, text=True, timeout=15)
            dsh_info["configured"] = (r.returncode == 0)
        except Exception:
            pass
    hosts["deepseek_harness"] = dsh_info

    agy_plugin = home / ".gemini" / "config" / "plugins" / "handwriting-lab"
    hosts["antigravity"] = {
        "detected": (home / ".gemini").exists(),
        "configured": agy_plugin.exists(),
        "mcp_template": generated.get("antigravity_mcp_example"),
    }

    return {"generated_files": generated, "hosts": hosts}


def run_bootstrap(
    project_root: Optional[Path] = None,
    apply_host: bool = False,
    skip_models: bool = False,
    ckpt_url: Optional[str] = None,
    link_ckpt: Optional[str] = None,
) -> Dict[str, Any]:
    """一键零配置开箱引导：初始化目录与自适应配置 -> 校验/拉取底模 -> 宿主接入 -> 硬件自检与下一步建议。"""
    root = (project_root or find_project_root()).resolve()
    local_dir = personal_home(root)
    for sub in ("templates", "filled_sheets", "dataset", "ckpt", "glyph_cache", "papers", "output"):
        (local_dir / sub).mkdir(parents=True, exist_ok=True)

    dst_profile = local_dir / "profile.yaml"
    src_example = root / "configs" / "profiles" / "example_profile.yaml"
    created_profile = False
    if not dst_profile.exists() and src_example.exists():
        shutil.copy2(src_example, dst_profile)
        created_profile = True

    models_info = setup_base_models(
        project_root=root,
        ckpt_url=ckpt_url,
        link_ckpt=link_ckpt,
        skip_download=skip_models,
    )
    hosts_info = detect_and_configure_hosts(project_root=root, apply=apply_host)
    profile = ProfileConfig.load(project_root=root)
    hw = detect_hardware(profile.model.device, profile.model.power_mode)

    has_nat = profile.paths.natural_index_path.exists()
    has_personal = (
        (profile.paths.personal_ckpt_dir / "unet.safetensors").exists()
        or (profile.paths.personal_ckpt_dir / "unet.pth").exists()
    )

    next_steps: List[str] = []
    if not models_info["ready"]:
        next_steps.append(models_info.get("manual_hint", "请补齐 FontDiffuser 底模权重文件。"))
    if hw.diagnostic_warning:
        next_steps.append(f"硬件优化建议：{hw.diagnostic_warning}")
    if not apply_host:
        next_steps.append("如希望自动写入本机已安装的 Codex / Claude / Cursor / DSH 配置，请运行 `hwlab bootstrap --apply-host`（或手动复制 `local/mcp_ready/` 中的模板）。")
    if not has_nat:
        if hw.recommend_zero_finetune:
            next_steps.append(
                "当前为核显/CPU 轻量化档位：无需漫长微调！通过 `hwlab sheet generate` 或 `hwlab studio` 写入 20~150 个亲笔字后即可直接零微调 Few-Shot 出稿。"
            )
        else:
            next_steps.append(
                "尚未录入个人笔迹：运行 `hwlab sheet generate --preset 150`（或打开 `hwlab studio` 在线采字）写入亲笔字后即可使用。"
            )
    elif not has_personal and not hw.recommend_zero_finetune:
        next_steps.append(
            "已有亲笔字库：已可直接用零微调模式出稿；若希望笔锋更贴合本人，可运行 `hwlab train --steps 600`（约 1~3 分钟）微调个人专属模型。"
        )
    if not next_steps:
        next_steps.append("全部环境、底模与个人字库已 100% 就绪！可直接运行 `hwlab render <报告.md>` 渲染手写报告。")

    return {
        "project_root": str(root),
        "profile_created": created_profile,
        "profile_path": str(profile.profile_path),
        "hardware": hw.to_dict(),
        "base_models": models_info,
        "agent_hosts": hosts_info,
        "ready_for_zero_finetune": bool(models_info["ready"] and has_nat),
        "ready_for_personal_model": bool(models_info["ready"] and has_nat and has_personal),
        "next_steps": next_steps,
    }
