"""
HandwritingLab 轻量原子存储、跨平台文件锁、乐观并发控制与快速文件签名工具

设计原则（零第三方依赖、微秒级开销）：
1. 原子写盘 (`atomic_write_text` / `atomic_write_json`)：临时文件写入 -> flush + fsync -> os.replace 原子替换，崩溃或并发断电不损坏已有文件；
2. 跨平台文件锁 (`file_lock`)：进程内按路径加 threading.RLock + 跨进程旁路 .lock 文件锁 (Windows msvcrt / POSIX flock)；
3. 乐观锁 (`save_json_with_revision`)：通过递增整数 revision 拦截并防止多端并发盲覆盖；
4. 轻量统计签名 (`compute_figures_stat_signature`)：仅 stat 文件的 name|mtime_ns|size，耗时 < 0.5 ms 即可 100% 感知图表同名原位覆盖。
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Sequence, Union

_LOCAL_LOCKS_GUARD = threading.Lock()
_LOCAL_LOCKS: Dict[str, threading.RLock] = {}
_LOCK_DEPTH: Dict[str, int] = {}


class RevisionConflictError(ValueError):
    """并发写入 JSON 状态文件时检测到版本号 (revision) 冲突。"""


def _get_thread_lock(path: Path) -> threading.RLock:
    key = str(path.resolve()).lower()
    with _LOCAL_LOCKS_GUARD:
        lk = _LOCAL_LOCKS.get(key)
        if lk is None:
            lk = threading.RLock()
            _LOCAL_LOCKS[key] = lk
        return lk


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Union[str, Path]) -> str:
    p = Path(path).resolve()
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def compute_figures_stat_signature(dirs: Sequence[Path]) -> str:
    """
    超轻量图表目录签名（仅调用 stat，不读取图片字节，耗时 < 0.5 ms）：
    可即时捕获新增、删除以及「同名 PNG 原位覆盖」。
    """
    entries: list[str] = []
    seen_paths: set[str] = set()
    for d in dirs:
        if not d.exists() or not d.is_dir():
            continue
        for ext in ("*.png", "*.jpg", "*.jpeg", "*.webp"):
            for fp in sorted(d.glob(ext)):
                key = str(fp.resolve()).lower()
                if key in seen_paths:
                    continue
                seen_paths.add(key)
                try:
                    st = fp.stat()
                    entries.append(f"{fp.name}|{st.st_mtime_ns}|{st.st_size}")
                except OSError:
                    continue
    entries.sort()
    return sha256_text("\n".join(entries))[:16]


@contextmanager
def file_lock(target_path: Union[str, Path], timeout: float = 5.0) -> Iterator[None]:
    """跨线程 + 跨进程独占文件锁（支持同线程安全重入），保证状态与配置文件安全读写。"""
    p = Path(target_path).resolve()
    p.parent.mkdir(parents=True, exist_ok=True)
    key = str(p).lower()
    tlock = _get_thread_lock(p)
    lock_dir = Path(tempfile.gettempdir()) / "hwlab_locks"
    lock_dir.mkdir(mode=0o777 if os.name == "nt" else 0o700, exist_ok=True)
    lock_file = lock_dir / f"{sha256_text(key)}.lock"
    deadline = time.monotonic() + max(0.2, float(timeout))

    with tlock:
        cur_depth = _LOCK_DEPTH.get(key, 0)
        if cur_depth > 0:
            _LOCK_DEPTH[key] = cur_depth + 1
            try:
                yield
            finally:
                _LOCK_DEPTH[key] = cur_depth
            return

        fh = open(lock_file, "a+b")
        locked = False
        try:
            while True:
                try:
                    if os.name == "nt":
                        import msvcrt

                        fh.seek(0, os.SEEK_END)
                        if fh.tell() == 0:
                            fh.write(b"\x00")
                            fh.flush()
                        fh.seek(0)
                        msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                    else:
                        import fcntl

                        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    locked = True
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"等待文件锁超时: {p}")
                    time.sleep(0.015)
            _LOCK_DEPTH[key] = 1
            yield
        finally:
            _LOCK_DEPTH.pop(key, None)
            if locked:
                try:
                    if os.name == "nt":
                        import msvcrt

                        fh.seek(0)
                        msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                    else:
                        import fcntl

                        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass
            fh.close()


def atomic_write_text(path: Union[str, Path], content: str, encoding: str = "utf-8") -> Path:
    """使用同目录临时文件 + fsync + os.replace 原子写入文本。"""
    p = Path(path).resolve()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = p.with_name(f".{p.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    try:
        with open(tmp_p, "w", encoding=encoding, newline="\n") as f:
            f.write(content)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
        os.replace(str(tmp_p), str(p))
        return p
    finally:
        if tmp_p.exists():
            try:
                tmp_p.unlink()
            except OSError:
                pass


def atomic_write_json(path: Union[str, Path], data: Any) -> Path:
    """原子写出格式化 UTF-8 JSON。"""
    text = json.dumps(data, ensure_ascii=False, indent=2)
    return atomic_write_text(path, text, encoding="utf-8")


def read_json_safe(path: Union[str, Path], default: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    p = Path(path).resolve()
    if not p.exists():
        return dict(default or {})
    try:
        data = json.loads(p.read_text(encoding="utf-8-sig"))
        return data if isinstance(data, dict) else dict(default or {})
    except Exception:
        return dict(default or {})


def save_json_with_revision(
    path: Union[str, Path],
    payload: Dict[str, Any],
    expected_revision: Optional[int] = None,
) -> int:
    """
    带文件锁 + 乐观版本号 (revision) 检查的原子 JSON 写入：
    - 若磁盘文件已存在且 expected_revision 不匹配当前磁盘 revision，立即抛 RevisionConflictError；
    - 否则自动将 revision 加 1 并原子落盘，返回新 revision。
    """
    p = Path(path).resolve()
    with file_lock(p):
        cur = read_json_safe(p, {})
        disk_rev = int(cur.get("revision", 0)) if cur else 0
        if expected_revision is not None and disk_rev != int(expected_revision):
            raise RevisionConflictError(
                f"状态文件并发写入冲突 ({p.name}): 期望 revision={expected_revision}，但磁盘已是 revision={disk_rev}"
            )
        new_rev = disk_rev + 1
        out_obj = dict(payload)
        out_obj["revision"] = new_rev
        atomic_write_json(p, out_obj)
        return new_rev
