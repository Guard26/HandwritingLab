"""Bounded local diagnostics containing only application-defined metadata."""
from __future__ import annotations

import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

from hwlab import __version__
from hwlab.config import ProfileConfig
from hwlab.storage import atomic_write_json, file_lock

MAX_EVENTS = 300

TOOL_OPERATIONS = {
    "hwlab_doctor", "hwlab_create_workspace", "hwlab_app_workspaces",
    "hwlab_app_materials", "hwlab_textbook_import", "hwlab_app_save_char",
    "hwlab_generate_sheet", "hwlab_extract_sheets", "hwlab_app_train",
    "hwlab_analyze_experiment", "hwlab_plot_experiment", "hwlab_generate_report",
    "hwlab_validate_report", "hwlab_app_save_md", "hwlab_app_approve_report",
    "hwlab_exp_approve_report", "hwlab_preview_markdown", "hwlab_render_markdown",
    "hwlab_app_export",
}


def _journal(profile_path: str | None) -> Path:
    return ProfileConfig.load(profile_path).paths.output_dir.parent / "diagnostics.json"


def _read(path: Path) -> list:
    if not path.is_file():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def diagnostics_report(profile_path: str | None = None) -> dict:
    path = _journal(profile_path)
    return {
        "schema_version": 1,
        "version": __version__,
        "system": platform.system(),
        "architecture": platform.machine(),
        "python": platform.python_version(),
        "events": _read(path),
    }


def run_recorded(operation, channel, profile_path, run, *, mode=None):
    started = time.monotonic()
    event = {
        "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "version": __version__,
        "operation": operation,
        "channel": channel,
    }
    if mode:
        event["mode"] = mode
    try:
        result = run()
        event["outcome"] = "failed" if isinstance(result, int) and result else "ok"
        if event["outcome"] == "failed":
            event["exit_code"] = result
        return result
    except Exception as error:
        event["outcome"] = "failed"
        if isinstance(error, FileNotFoundError):
            event["error_code"] = "missing_file"
        elif isinstance(error, PermissionError):
            event["error_code"] = "permission"
        elif isinstance(error, ImportError):
            event["error_code"] = "dependency"
        elif "FILE_CONFLICT" in str(error):
            event["error_code"] = "file_conflict"
        elif isinstance(error, ValueError):
            event["error_code"] = "validation"
        else:
            event["error_code"] = "operation_error"
        raise
    finally:
        if "outcome" in event:
            event["duration_ms"] = round((time.monotonic() - started) * 1000)
            try:
                path = _journal(profile_path)
                with file_lock(path, timeout=0.2):
                    atomic_write_json(path, [*_read(path)[-(MAX_EVENTS - 1):], event])
            except Exception:
                # Local diagnostics must never change the outcome of the operation.
                pass
