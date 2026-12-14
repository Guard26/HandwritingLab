"""
HandwritingLab 多轮交互实验助教工作流状态机 (Workflow State Machine v0.6.0)

核心设计哲学：
1. Blocker 禁止手动强关，只能靠修复根因并重新检查通过由引擎自动转为 `auto_resolved`（保留完整历史，复发自动重开）；
2. 真通道身份盖章与原始数据不可变：`original_spec` 永久冻结；每次人工/Agent 修改记录带 `operation_source` / `decision_basis` 的可撤回变更链 (`modifications`)；
3. 原子写盘 + 跨进程文件锁 + `revision` 乐观并发锁：防止多线程/多客户端写花或互相盲覆盖 `experiment_state.json`；
4. 完整 `approval_manifest` + `.approved_snapshots/` 不可变渲染快照：审核通过后任意关联文件/数据/图表/附件/模板变化均使批准失效，且渲染直读已审快照杜绝 TOCTOU 竞态。
"""

from __future__ import annotations

import copy
import json
import math
import secrets
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from hwlab.experiment.analyzer import analyze_experiment, compute_spec_hash, load_experiment_spec
from hwlab.experiment.uncertainty import UNCERTAINTY_MODEL_VERSION
from hwlab.experiment.issues import (
    SEVERITY_BLOCKER,
    SEVERITY_CONFIRMATION,
    IssueManager,
)
from hwlab.experiment.plotter import plot_experiment_assets
from hwlab.experiment.report_builder import generate_report_draft, validate_report
from hwlab.storage import (
    RevisionConflictError,
    atomic_write_text,
    file_lock,
    read_json_safe,
    save_json_with_revision,
    sha256_file,
    sha256_text,
)

WORKFLOW_STATES = (
    "INGEST",
    "EXTRACT",
    "ANALYZE",
    "COLLECT_ISSUES",
    "DISCUSS",
    "RESOLVE",
    "REANALYZE",
    "VALIDATE",
    "REPORT_REVIEW",
    "RENDER_PREFLIGHT",
    "USER_APPROVAL",
    "RENDER",
    "DONE",
    "NEEDS_INPUT",
    "NEEDS_CONFIRMATION",
    "BLOCKED",
)


def review_figures(directory: Path):
    return sorted((p for p in directory.iterdir()
                   if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")),
                  key=lambda p: p.name)


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _try_parse_float(raw: str) -> Optional[float]:
    try:
        return float(str(raw).strip())
    except ValueError:
        return None


def _default_basis(operation_source: str) -> str:
    s = str(operation_source or "cli").strip().lower()
    if s == "studio_ui":
        return "direct_user_ui"
    if s == "lan_capture":
        return "direct_user_lan"
    if s == "mcp_agent":
        return "agent_relayed_chat"
    return "direct_user_cli"


class ExperimentWorkflow:
    """持久化物理实验工作流状态机（绑定工作区 `experiment_state.json`，原子读写+乐观锁）。"""

    def __init__(self, state_path: Union[str, Path], data: Optional[Dict[str, Any]] = None) -> None:
        self.state_path = Path(state_path).resolve()
        self.workspace_dir = self.state_path.parent
        d = copy.deepcopy(data or {})
        self.revision: int = int(d.get("revision") or 0)
        self.state: str = str(d.get("state") or "INGEST")
        self.original_spec: Dict[str, Any] = dict(d.get("original_spec") or d.get("spec") or {})
        self.spec: Dict[str, Any] = dict(d.get("spec") or {})
        self.spec_hash: str = str(d.get("spec_hash") or (compute_spec_hash(self.spec) if self.spec else ""))
        self.artifacts: Dict[str, Any] = dict(
            d.get("artifacts")
            or {
                "summary": {"path": None, "spec_hash": None, "stale": False},
                "figures": {"dir": None, "paths": [], "spec_hash": None, "stale": False},
                "report": {"md_path": None, "spec_hash": None, "stale": False},
                "validation": {"passed": False, "spec_hash": None, "stale": True, "result": None},
            }
        )
        self.issue_manager = IssueManager(d.get("issues") or [])
        self.modifications: List[Dict[str, Any]] = list(d.get("modifications") or [])
        self.approval: Optional[Dict[str, Any]] = dict(d["approval"]) if isinstance(d.get("approval"), dict) else None
        self.user_approved: bool = bool(d.get("user_approved", False))
        self.approved_spec_hash: Optional[str] = d.get("approved_spec_hash")
        self.approved_by: Optional[str] = d.get("approved_by")
        self.approved_at: Optional[str] = d.get("approved_at")
        self.audit_log: List[Dict[str, Any]] = list(d.get("audit_log") or [])

    @classmethod
    def load_or_create(
        cls,
        state_path: Union[str, Path],
        spec: Optional[Dict[str, Any]] = None,
    ) -> "ExperimentWorkflow":
        p = Path(state_path).resolve()
        with file_lock(p):
            if p.exists():
                raw = read_json_safe(p, {})
                wf = cls(p, raw)
                if spec is not None and not wf.spec:
                    wf.set_spec(spec, reason="initial_spec")
                    wf.save()
                return wf
            wf = cls(p, None)
            if spec is not None:
                wf.set_spec(spec, reason="initial_spec")
            wf.save()
            return wf

    def _log(self, event: str, detail: Optional[Dict[str, Any]] = None) -> None:
        self.audit_log.append(
            {
                "ts": _utc_now(),
                "event": event,
                "state": self.state,
                "detail": detail or {},
            }
        )

    def _invalidate_approval(self, reason: str) -> None:
        self.user_approved = False
        self.approved_spec_hash = None
        if self.approval is not None:
            self.approval = {**self.approval, "invalidated": True, "invalidated_reason": reason, "invalidated_at": _utc_now()}

    def _invalidate_downstream(self, reason: str, old_hash: str, new_hash: str) -> None:
        for key in ("summary", "figures", "report", "validation"):
            art = self.artifacts.setdefault(key, {})
            if art.get("path") or art.get("dir") or art.get("md_path") or art.get("result") is not None or key == "validation":
                art["stale"] = True
        if isinstance(self.artifacts.get("validation"), dict):
            self.artifacts["validation"]["passed"] = False
        self._invalidate_approval(reason)
        self.state = "REANALYZE"
        self._log("invalidate_downstream", {"reason": reason, "old_hash": old_hash[:12], "new_hash": new_hash[:12]})

    def set_spec(self, spec: Dict[str, Any], reason: str = "update_spec") -> bool:
        new_spec = copy.deepcopy(spec)
        new_hash = compute_spec_hash(new_spec)
        if not self.original_spec:
            self.original_spec = copy.deepcopy(new_spec)
        changed = bool(self.spec_hash and new_hash != self.spec_hash)
        old_hash = self.spec_hash
        self.spec = new_spec
        self.spec_hash = new_hash
        if changed:
            self._invalidate_downstream(reason, old_hash, new_hash)
        elif not old_hash:
            self._log("init_spec", {"spec_hash": new_hash[:12]})
        return changed

    def _sync_state_from_issues(self) -> None:
        val_art = self.artifacts.get("validation") or {}
        if self.issue_manager.has_open_blockers():
            self.state = "BLOCKED"
        elif self.issue_manager.has_open_confirmations():
            self.state = "NEEDS_CONFIRMATION"
        elif val_art.get("passed") and not val_art.get("stale"):
            self.state = "USER_APPROVAL" if (self.user_approved and self.approval and not self.approval.get("invalidated")) else "REPORT_REVIEW"
        elif self.artifacts.get("report", {}).get("md_path") and not self.artifacts.get("report", {}).get("stale"):
            self.state = "REPORT_REVIEW"
        elif self.artifacts.get("summary", {}).get("path") and not self.artifacts.get("summary", {}).get("stale"):
            self.state = "ANALYZE"

    def run_analysis(
        self,
        spec_or_path: Optional[Union[Dict[str, Any], str, Path]] = None,
        out_json: Optional[Union[str, Path]] = None,
    ) -> Dict[str, Any]:
        if spec_or_path is not None:
            loaded = load_experiment_spec(spec_or_path)
            self.set_spec(loaded, reason="run_analysis_new_spec")
        if not self.spec:
            raise ValueError("工作流缺少结构化实验规格 spec，无法执行分析")

        eff_out = Path(out_json).resolve() if out_json else (self.workspace_dir / "analysis_summary.json")
        prior = self.artifacts.get("summary") or {}
        if prior.get("path") and prior.get("uncertainty_model_version") != UNCERTAINTY_MODEL_VERSION:
            self._invalidate_downstream("uncertainty_model_updated", self.spec_hash, self.spec_hash)
        summary = analyze_experiment(self.spec, out_json=eff_out)

        # 不删除历史：对分析阶段问题执行 auto_resolved / reopened 同步
        self.issue_manager.reconcile_stage_issues(
            stages=("ocr", "units", "analyze", "fit", "derived"),
            fresh_issues=summary.get("issues") or [],
            spec_hash=summary["spec_hash"],
        )

        self.spec_hash = summary["spec_hash"]
        self.artifacts["summary"] = {
            "path": str(eff_out),
            "uncertainty_model_version": UNCERTAINTY_MODEL_VERSION,
            "spec_hash": self.spec_hash,
            "stale": False,
            "updated_at": _utc_now(),
        }
        self._sync_state_from_issues()
        self._log(
            "run_analysis",
            {
                "spec_hash": self.spec_hash[:12],
                "status": summary["status"],
                "counts": self.issue_manager.summary_counts(),
            },
        )
        self.save()
        summary["workflow_state"] = self.state
        summary["state_path"] = str(self.state_path)
        summary["revision"] = self.revision
        summary["concise_issues"] = self.issue_manager.format_concise_report()
        return summary

    def run_plots(
        self,
        out_dir: Optional[Union[str, Path]] = None,
    ) -> Dict[str, Any]:
        sum_info = self.artifacts.get("summary") or {}
        if not sum_info.get("path") or sum_info.get("stale"):
            self.run_analysis()
            sum_info = self.artifacts["summary"]
        eff_dir = Path(out_dir).resolve() if out_dir else (self.workspace_dir / "figures")
        info = plot_experiment_assets(sum_info["path"], out_dir=eff_dir)
        self.artifacts["figures"] = {
            "dir": str(eff_dir),
            "paths": [f["path"] for f in info.get("figures") or []],
            "figures": info.get("figures") or [],
            "spec_hash": self.spec_hash,
            "stale": False,
            "updated_at": _utc_now(),
        }
        self._invalidate_approval("图表已重新生成")
        self._log("run_plots", {"count": info.get("count", 0)})
        self.save()
        return info

    def _result_files(self, directory):
        root = Path(directory).resolve(strict=True)
        if not root.is_relative_to(self.workspace_dir) or root == self.workspace_dir:
            raise ValueError("结果包须位于实验目录的子目录")
        files = {}
        for name in ("input.json", "calculate.py", "environment.json", "results.json"):
            path = root / name
            if path.resolve() != path or not path.is_file() or not path.stat().st_size:
                raise ValueError(f"缺失或无效的结果包文件 {name}")
            files[name] = sha256_file(path)
        return files

    def import_results(self, directory):
        root = Path(directory)
        root = (self.workspace_dir / root).resolve(strict=True)
        files = self._result_files(root)
        source, environment, results = [
            json.loads((root / name).read_text("utf-8-sig"))
            for name in ("input.json", "environment.json", "results.json")
        ]
        if not self.spec or compute_spec_hash(source) != self.spec_hash:
            raise ValueError("结果包输入与项目规格不一致")
        if not isinstance(environment, dict) or not environment.get("python"):
            raise ValueError("缺少 Python 环境记录")
        if not isinstance(results, dict) or not results:
            raise ValueError("结果摘要应包含名称和数值")
        for label, value in results.items():
            if (not label or not all(c.isalnum() or c in " _-()/·" for c in label)
                    or type(value) not in (int, float) or not math.isfinite(value)):
                raise ValueError("请使用普通名称和有限数值")
        if self._result_files(root) != files:
            raise ValueError("导入期间结果包发生变化")
        package = {"directory": str(root), "files": files, "results": results, "spec_hash": self.spec_hash}
        self.artifacts["custom_results"] = package
        self.artifacts["report"]["stale"] = True
        self.artifacts["validation"].update(stale=True, passed=False)
        self._invalidate_approval("已导入自定义结果，请重新生成草稿并复核")
        self._log("import_results", files)
        self.save()
        return package

    def _custom_section(self):
        package = self.artifacts.get("custom_results")
        if not package:
            return ""
        if (package["spec_hash"] != self.spec_hash
                or self._result_files(package["directory"]) != package["files"]):
            raise ValueError("自定义结果已失效，请重算后重新导入")
        lines = ["### 自定义计算结果（外部 Python 计算，需人工复核）"]
        lines.extend(f"- {label} = {value}" for label, value in package["results"].items())
        return "\n".join(lines)

    def _check_result_text(self, text):
        section = self._custom_section()
        if section:
            lines = text.rstrip().splitlines()
            expected = section.splitlines()
            if lines.count(expected[0]) != 1 or lines[-len(expected):] != expected:
                raise ValueError("自定义结果应在报告末尾完整保留一次，请更新草稿")

    def build_draft(
        self,
        out_md: Optional[Union[str, Path]] = None,
        figures: Optional[Sequence[Dict[str, str]]] = None,
        experiment_meta: Optional[Dict[str, Any]] = None,
        include_sections_1_to_3: bool = True,
    ) -> Dict[str, Any]:
        sum_info = self.artifacts.get("summary") or {}
        if not sum_info.get("path") or sum_info.get("stale"):
            self.run_analysis()
            sum_info = self.artifacts["summary"]
        custom = self._custom_section()
        eff_figs = figures if figures is not None else (self.artifacts.get("figures") or {}).get("figures")
        eff_md = Path(out_md).resolve() if out_md else (self.workspace_dir / "experiment_report_draft.md")
        res = generate_report_draft(
            sum_info["path"],
            out_md=eff_md,
            figures=eff_figs,
            experiment_meta=experiment_meta,
            include_sections_1_to_3=include_sections_1_to_3,
        )
        if custom:
            atomic_write_text(eff_md, eff_md.read_text("utf8").rstrip() + "\n\n" + custom + "\n")
            res["bytes"] = eff_md.stat().st_size
        self.artifacts["report"] = {
            "md_path": str(eff_md),
            "spec_hash": self.spec_hash,
            "stale": False,
            "updated_at": _utc_now(),
        }
        self.artifacts["validation"]["stale"] = True
        self.artifacts["validation"]["passed"] = False
        self._invalidate_approval("已生成新报告草稿")
        self._sync_state_from_issues()
        self._log("build_draft", {"md_path": str(eff_md)})
        self.save()
        return res

    def run_validate(
        self,
        md_path: Optional[Union[str, Path]] = None,
        images_dir: Optional[Union[str, Path]] = None,
        profile_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        eff_md = Path(md_path).resolve() if md_path else Path(self.artifacts.get("report", {}).get("md_path") or "")
        if not str(eff_md) or not eff_md.exists():
            raise FileNotFoundError("未找到待校验的 Markdown 报告，请先生成或传入 md_path")
        sum_p = (self.artifacts.get("summary") or {}).get("path")
        eff_img = images_dir or (self.artifacts.get("figures") or {}).get("dir")
        text = eff_md.read_text(encoding="utf-8-sig")
        self._check_result_text(text)
        validated_hash = sha256_text(text)

        # 避免 validate_report 读到旧 state 文件未更新时的 stale，自身已由本方法负责刷新 validation
        val = validate_report(
            md_path=eff_md,
            summary_path=sum_p,
            profile_path=profile_path,
            images_dir=eff_img,
            state_path=None,
            include_workflow_issues=False,
        )
        if not self.artifacts.get("report", {}).get("md_path"):
            self.artifacts["report"]["md_path"] = str(eff_md)
            self.artifacts["report"]["spec_hash"] = self.spec_hash
            self.artifacts["report"]["stale"] = False

        # 将校验问题全部回灌 IssueManager（仅保留当前校验周期产出，且先继承工作流现存阻塞/确认状态）
        self.issue_manager.reconcile_stage_issues(
            stages=("validate", "report", "plot", "glyphs", "render"),
            fresh_issues=[
                it for it in (val.get("issues") or []) if it.get("stage") in ("validate", "report", "plot", "glyphs", "render")
            ],
            spec_hash=self.spec_hash,
        )

        # 若分析层有过期或未解决的 Blocker/Confirmation，同样不得放行通过
        sum_stale = bool((self.artifacts.get("summary") or {}).get("stale"))
        rep_stale = bool((self.artifacts.get("report") or {}).get("stale"))
        eff_passed = (
            bool(val["passed"])
            and not sum_stale
            and not rep_stale
            and self.issue_manager.can_render()
        )
        self.artifacts["validation"] = {
            "passed": eff_passed,
            "report_md_hash": validated_hash,
            "spec_hash": self.spec_hash,
            "stale": False,
            "updated_at": _utc_now(),
            "errors": val.get("errors") or [],
            "warnings": val.get("warnings") or [],
        }
        self._sync_state_from_issues()
        if not eff_passed:
            self.state = "BLOCKED"
        self._log("run_validate", {"passed": eff_passed, "error_count": len(val.get("errors") or [])})
        self.save()

        snap = self.snapshot()
        val["passed"] = eff_passed
        val["can_render"] = snap["can_render"]
        val["workflow_state"] = self.state
        val["issue_counts"] = snap["issue_counts"]
        val["issues"] = snap["issues"]
        return val

    def _record_modification(
        self,
        kind: str,
        target: str,
        original_value: Any,
        corrected_value: Any,
        operation_source: str,
        decision_basis: str,
        reason: str,
    ) -> str:
        mod_id = f"mod_{len(self.modifications) + 1}_{secrets.token_hex(3)}"
        self.modifications.append(
            {
                "id": mod_id,
                "ts": _utc_now(),
                "kind": kind,
                "target": target,
                "original_value": copy.deepcopy(original_value),
                "corrected_value": copy.deepcopy(corrected_value),
                "operation_source": operation_source,
                "decision_basis": decision_basis,
                "reason": reason,
                "reversible": True,
            }
        )
        return mod_id

    def update_data(
        self,
        patch: Dict[str, Any],
        auto_reanalyze: bool = True,
        operation_source: str = "cli",
        decision_basis: Optional[str] = None,
        reason: str = "",
    ) -> Dict[str, Any]:
        """修改测量值/拟合/OCR 数据（绝不覆写 original_spec，记录可逆修改链，并触发失效重算）。"""
        eff_source = str(operation_source or "cli").strip().lower()
        eff_basis = str(decision_basis or _default_basis(eff_source)).strip().lower()
        new_spec = copy.deepcopy(self.spec)

        for top_key in ("title", "constants", "measurements", "fits", "derived", "covariances", "ocr_records", "auto_convert_si", "require_instrument_error"):
            if top_key in patch:
                old_v = new_spec.get(top_key)
                new_spec[top_key] = copy.deepcopy(patch[top_key])
                self._record_modification(
                    kind=f"patch_{top_key}",
                    target=top_key,
                    original_value=old_v,
                    corrected_value=new_spec[top_key],
                    operation_source=eff_source,
                    decision_basis=eff_basis,
                    reason=reason or f"更新 {top_key}",
                )

        meas_updates = patch.get("measurement_updates") or {}
        if isinstance(meas_updates, dict):
            for sym, up in meas_updates.items():
                for m in new_spec.get("measurements") or []:
                    if (m.get("symbol") or m.get("name")) == sym and isinstance(up, dict):
                        old_sub = {k: copy.deepcopy(m.get(k)) for k in up.keys()}
                        m.update(copy.deepcopy(up))
                        self._record_modification(
                            kind="measurement_update",
                            target=f"measurement:{sym}",
                            original_value=old_sub,
                            corrected_value=up,
                            operation_source=eff_source,
                            decision_basis=eff_basis,
                            reason=reason or f"修改测量量 {sym}",
                        )

        fit_updates = patch.get("fit_updates") or {}
        if isinstance(fit_updates, dict):
            for fname, up in fit_updates.items():
                for f in new_spec.get("fits") or []:
                    if (f.get("name") == fname or f.get("alias") == fname) and isinstance(up, dict):
                        old_sub = {k: copy.deepcopy(f.get(k)) for k in up.keys()}
                        f.update(copy.deepcopy(up))
                        self._record_modification(
                            kind="fit_update",
                            target=f"fit:{fname}",
                            original_value=old_sub,
                            corrected_value=up,
                            operation_source=eff_source,
                            decision_basis=eff_basis,
                            reason=reason or f"修改拟合 {fname}",
                        )

        ocr_updates = patch.get("ocr_updates") or []
        if isinstance(ocr_updates, list) and ocr_updates:
            recs = new_spec.setdefault("ocr_records", [])
            for upd in ocr_updates:
                idx = upd.get("index")
                sym = upd.get("target_symbol")
                for rec in recs:
                    matches = rec.get("index") == idx if idx is not None else sym and rec.get("target_symbol") == sym
                    if matches:
                        old_ocr = copy.deepcopy(rec)
                        rec.update(copy.deepcopy(upd))
                        self._record_modification(
                            kind="ocr_update",
                            target=f"ocr:{rec.get('target_symbol') or rec.get('index')}",
                            original_value=old_ocr,
                            corrected_value=upd,
                            operation_source=eff_source,
                            decision_basis=eff_basis,
                            reason=reason or "OCR 数据确认或修正",
                        )
                        if "final_value" in upd and rec.get("target_symbol") and rec.get("value_index") is not None:
                            for m in new_spec.get("measurements") or []:
                                if (m.get("symbol") or m.get("name")) == rec["target_symbol"]:
                                    v_idx = int(rec["value_index"])
                                    vals = list(m.get("values") or [])
                                    if 0 <= v_idx < len(vals):
                                        self.modifications[-1]["measurement_cell"] = {
                                            "symbol": rec["target_symbol"], "index": v_idx,
                                            "before": vals[v_idx], "after": upd["final_value"],
                                        }
                                        vals[v_idx] = upd["final_value"]
                                        m["values"] = vals

        changed = self.set_spec(new_spec, reason=reason or f"update_data:{eff_source}")
        self.save()
        if auto_reanalyze:
            summary = self.run_analysis()
            return {"updated": changed, "reanalyzed": True, "summary": summary, "workflow": self.snapshot()}
        return {"updated": changed, "reanalyzed": False, "workflow": self.snapshot()}

    def revert_modification(
        self,
        mod_id: str,
        operation_source: str = "studio_ui",
        decision_basis: Optional[str] = None,
        auto_reanalyze: bool = True,
    ) -> Dict[str, Any]:
        """撤回历史上的单次可逆修改（还原到 original_value 并自动失效重算）。"""
        eff_source = str(operation_source or "studio_ui").strip().lower()
        eff_basis = str(decision_basis or _default_basis(eff_source)).strip().lower()
        target_mod = next((m for m in self.modifications if m.get("id") == mod_id), None)
        if target_mod is None:
            raise KeyError(f"找不到对应变更记录: {mod_id}")
        if target_mod.get("reverted"):
            raise ValueError("此修改已经撤回")
        if not target_mod.get("reversible", True):
            raise ValueError(f"变更 {mod_id} 不支持撤回")

        new_spec = copy.deepcopy(self.spec)
        kind = target_mod.get("kind")
        tgt = str(target_mod.get("target") or "")
        orig_v = copy.deepcopy(target_mod.get("original_value"))

        if kind == "measurement_update" and tgt.startswith("measurement:"):
            sym = tgt.split(":", 1)[1]
            for m in new_spec.get("measurements") or []:
                if (m.get("symbol") or m.get("name")) == sym and isinstance(orig_v, dict):
                    for k, v in orig_v.items():
                        if v is None:
                            m.pop(k, None)
                        else:
                            m[k] = copy.deepcopy(v)
        elif kind == "fit_update" and tgt.startswith("fit:"):
            fname = tgt.split(":", 1)[1]
            for f in new_spec.get("fits") or []:
                if (f.get("name") == fname or f.get("alias") == fname) and isinstance(orig_v, dict):
                    f.update(copy.deepcopy(orig_v))
        elif kind == "ocr_update" and isinstance(orig_v, dict):
            cell = target_mod.get("measurement_cell")
            if cell:
                measurement = next((m for m in new_spec.get("measurements", [])
                                    if (m.get("symbol") or m.get("name")) == cell["symbol"]), None)
                index = cell["index"]
                if (measurement is None or index >= len(measurement["values"])
                        or measurement["values"][index] != cell["after"]):
                    raise ValueError("测量值已再次修改，请先撤回较新的修正")
                measurement["values"][index] = cell["before"]
            elif orig_v.get("value_index") is not None:
                raise ValueError("历史记录缺少联动测量值的原值，请对照原始数据修正")
            recs = new_spec.get("ocr_records") or []
            for idx, rec in enumerate(recs):
                if rec.get("index") == orig_v.get("index"):
                    recs[idx] = copy.deepcopy(orig_v)
                    break
        elif str(kind).startswith("patch_") and tgt:
            if orig_v is None:
                new_spec.pop(tgt, None)
            else:
                new_spec[tgt] = copy.deepcopy(orig_v)

        target_mod["reverted"] = True
        target_mod["reverted_by"] = {"operation_source": eff_source, "decision_basis": eff_basis, "ts": _utc_now()}
        self.set_spec(new_spec, reason=f"revert:{mod_id}")
        self.save()
        if auto_reanalyze:
            summary = self.run_analysis()
            return {"reverted": mod_id, "reanalyzed": True, "summary": summary, "workflow": self.snapshot()}
        return {"reverted": mod_id, "reanalyzed": False, "workflow": self.snapshot()}

    def resolve_issue(
        self,
        issue_id: str,
        decision: str,
        rationale: str = "",
        operation_source: str = "cli",
        decision_basis: Optional[str] = None,
        user_instruction: str = "",
        auto_reanalyze: bool = True,
    ) -> Dict[str, Any]:
        """
        处理待确认项 / 建议项（Blocker 严禁手动调用本方法强关）：
        - 通道来源由调用层真实身份自动盖章，无法由参数伪造；
        - 异常点与 OCR 决策同步写入可撤回变更记录，并自动失效重算。
        """
        eff_source = str(operation_source or "cli").strip().lower()
        eff_basis = str(decision_basis or _default_basis(eff_source)).strip().lower()
        dec_s = str(decision).strip()
        pending = self.issue_manager.get(issue_id)
        instrument_codes = {"INSTRUMENT_ERROR_REQUIRED", "INSTRUMENT_ERROR_MISSING"}
        instrument_value = None
        omit_instrument = False
        if pending and pending.code in instrument_codes:
            instrument_value = _try_parse_float(dec_s)
            omit_instrument = pending.code == "INSTRUMENT_ERROR_MISSING" and dec_s.lower() in {"ignore", "zero", "use_zero"}
            if not omit_instrument and (instrument_value is None or not math.isfinite(instrument_value) or instrument_value < 0):
                raise ValueError("请输入可核实的非负仪器误差；非严格模式可明确选择 ignore")

        issue = self.issue_manager.resolve(
            issue_id=issue_id,
            decision=decision,
            rationale=rationale,
            operation_source=eff_source,
            decision_basis=eff_basis,
            user_instruction=user_instruction,
        )
        self._log(
            "resolve_issue",
            {"issue_id": issue_id, "code": issue.code, "decision": decision, "operation_source": eff_source},
        )

        spec_mutated = False
        new_spec = copy.deepcopy(self.spec)

        if issue.code == "OUTLIER_DETECTED":
            sym = str(issue.evidence.get("symbol") or "")
            out_indices = [int(o["index"]) for o in (issue.evidence.get("outliers") or [])]
            for m in new_spec.get("measurements") or []:
                if (m.get("symbol") or m.get("name")) == sym:
                    old_sub = {
                        "outlier_policy": m.get("outlier_policy"),
                        "confirmed_exclude_indices": copy.deepcopy(m.get("confirmed_exclude_indices")),
                    }
                    if dec_s.lower() in ("exclude", "剔除", "remove"):
                        m["outlier_policy"] = "exclude"
                        m["confirmed_exclude_indices"] = sorted(
                            set(list(m.get("confirmed_exclude_indices") or []) + out_indices)
                        )
                    else:
                        m["outlier_policy"] = "keep"
                    self._record_modification(
                        kind="measurement_update",
                        target=f"measurement:{sym}",
                        original_value=old_sub,
                        corrected_value={"outlier_policy": m["outlier_policy"], "confirmed_exclude_indices": m.get("confirmed_exclude_indices")},
                        operation_source=eff_source,
                        decision_basis=eff_basis,
                        reason=rationale or user_instruction or f"异常值决策: {dec_s}",
                    )
                    spec_mutated = True

        elif issue.code == "OCR_LOW_CONFIDENCE":
            rec_idx = issue.evidence.get("index")
            target_sym = str(issue.evidence.get("target_symbol") or "")
            parsed_num = _try_parse_float(dec_s)
            for rec in new_spec.get("ocr_records") or []:
                matches = rec.get("index") == rec_idx if rec_idx is not None else target_sym and rec.get("target_symbol") == target_sym
                if matches:
                    old_rec = copy.deepcopy(rec)
                    measurement_cell = None
                    rec["confirmed"] = True
                    if parsed_num is not None:
                        rec["final_value"] = parsed_num
                        rec["value"] = parsed_num
                        v_idx = rec.get("value_index")
                        if target_sym and v_idx is not None:
                            for m in new_spec.get("measurements") or []:
                                if (m.get("symbol") or m.get("name")) == target_sym:
                                    vals = list(m.get("values") or [])
                                    if 0 <= int(v_idx) < len(vals):
                                        measurement_cell = {"symbol": target_sym, "index": int(v_idx),
                                                            "before": vals[int(v_idx)], "after": parsed_num}
                                        vals[int(v_idx)] = parsed_num
                                        m["values"] = vals
                    self._record_modification(
                        kind="ocr_update",
                        target=f"ocr:{target_sym or rec_idx}",
                        original_value=old_rec,
                        corrected_value={"confirmed": True, "final_value": rec.get("final_value")},
                        operation_source=eff_source,
                        decision_basis=eff_basis,
                        reason=rationale or user_instruction or f"OCR 确认: {dec_s}",
                    )
                    if measurement_cell:
                        self.modifications[-1]["measurement_cell"] = measurement_cell
                    spec_mutated = True

        elif issue.code in instrument_codes:
            sym = str(issue.evidence.get("symbol") or "")
            for m in new_spec.get("measurements") or []:
                if (m.get("symbol") or m.get("name")) == sym:
                    keys = ("instrument_error", "ignore_instrument_error")
                    old_sub = {key: m.get(key) for key in keys}
                    if omit_instrument:
                        m["ignore_instrument_error"] = True
                    else:
                        m["instrument_error"] = instrument_value
                        m.pop("ignore_instrument_error", None)
                    self._record_modification(
                        kind="measurement_update",
                        target=f"measurement:{sym}",
                        original_value=old_sub,
                        corrected_value={key: m.get(key) for key in keys},
                        operation_source=eff_source,
                        decision_basis=eff_basis,
                        reason=rationale or user_instruction or f"仪器误差确认: {dec_s}",
                    )
                    spec_mutated = True

        reanalyzed = False
        summary: Optional[Dict[str, Any]] = None
        if spec_mutated:
            self.set_spec(new_spec, reason=f"resolve_{issue.code}")
            if auto_reanalyze:
                summary = self.run_analysis()
                reanalyzed = True

        self._sync_state_from_issues()
        self.save()
        return {
            "resolved_issue": issue.to_dict(),
            "spec_mutated": spec_mutated,
            "reanalyzed": reanalyzed,
            "summary": summary,
            "workflow": self.snapshot(),
        }

    def compute_approval_manifest(
        self,
        md_path: Optional[Union[str, Path]] = None,
        images_dir: Optional[Union[str, Path]] = None,
        attachments: Optional[Sequence[Union[str, Path]]] = None,
        template_path: Optional[Union[str, Path]] = None,
        raw_material_paths: Optional[Sequence[Union[str, Path]]] = None,
        header: Optional[Dict[str, Any]] = None,
        md_text_override: Optional[str] = None,
    ) -> Tuple[Dict[str, Any], str]:
        """汇总与最终 PDF 输出相关的全部不可变 Hash 清单及总 `approval_hash`。"""
        eff_md = Path(md_path).resolve() if md_path else Path(self.artifacts.get("report", {}).get("md_path") or "")
        if md_text_override is not None:
            md_text = md_text_override
        else:
            if not str(eff_md) or not eff_md.exists():
                raise FileNotFoundError("计算审批清单时未找到报告 Markdown 文件")
            md_text = eff_md.read_text(encoding="utf-8-sig")
        report_md_hash = sha256_text(md_text)

        sum_p_str = (self.artifacts.get("summary") or {}).get("path")
        if sum_p_str and Path(sum_p_str).exists():
            analysis_summary_hash = sha256_file(sum_p_str)
        else:
            analysis_summary_hash = ""

        # 图表目录哈希（按文件名排序汇总文件真实内容 Hash，确保任何图表改动立即失效）
        fig_dir_p: Optional[Path] = Path(images_dir).resolve() if images_dir else None
        if fig_dir_p is None and (self.artifacts.get("figures") or {}).get("dir"):
            fig_dir_p = Path(self.artifacts["figures"]["dir"]).resolve()
        fig_hashes: List[Tuple[str, str]] = []
        if fig_dir_p and fig_dir_p.exists() and fig_dir_p.is_dir():
            for fp in review_figures(fig_dir_p):
                fig_hashes.append((fp.name, sha256_file(fp)))
        figures_manifest_hash = sha256_text(json.dumps(fig_hashes, ensure_ascii=False))

        # 附件清单哈希（有序+去重）
        att_items: List[Tuple[str, str]] = []
        for ap in (attachments or []):
            p = Path(ap).expanduser().resolve()
            if p.exists() and p.is_file():
                att_items.append((p.name, sha256_file(p)))
        attachments_manifest_hash = sha256_text(json.dumps(att_items, ensure_ascii=False))

        # 原始投递材料清单哈希
        mat_items: List[Tuple[str, str]] = []
        for mp_item in (raw_material_paths or []):
            p = Path(mp_item).expanduser().resolve()
            if p.exists() and p.is_file():
                mat_items.append((p.name, sha256_file(p)))
        raw_materials_hash = sha256_text(json.dumps(mat_items, ensure_ascii=False))

        # 纸张模板 Hash
        tpl_hash = ""
        background_hash = ""
        if template_path:
            tp = Path(template_path).expanduser().resolve()
            if tp.exists() and tp.is_file():
                tpl_hash = sha256_file(tp)
                from hwlab.config import PaperConfig
                background = PaperConfig.load(tp).background_image
                if background:
                    background_hash = sha256_file(background)

        # 页眉核心信息 Hash（实验名、姓名、学号、日期属于报告实质内容；视觉粗细/随机种子不纳入）
        header_hash = ""
        if header is not None:
            norm_hdr = {str(k): str(v) for k, v in dict(header).items() if v is not None}
            header_hash = sha256_text(json.dumps(norm_hdr, sort_keys=True, ensure_ascii=False))

        manifest = {
            "report_md_hash": report_md_hash,
            "spec_hash": self.spec_hash,
            "raw_materials_hash": raw_materials_hash,
            "analysis_summary_hash": analysis_summary_hash,
            "figures_manifest_hash": figures_manifest_hash,
            "attachments_manifest_hash": attachments_manifest_hash,
            "template_hash": tpl_hash,
            "header_hash": header_hash,
            "background_hash": background_hash,
        }
        if self.artifacts.get("custom_results"):
            self._check_result_text(md_text)
            manifest["custom_results"] = self.artifacts["custom_results"]["files"]
        approval_hash = sha256_text(json.dumps(manifest, sort_keys=True, separators=(",", ":")))
        return manifest, approval_hash

    def _is_approval_valid_now(
        self,
        md_path: Optional[Union[str, Path]] = None,
        images_dir: Optional[Union[str, Path]] = None,
        attachments: Optional[Sequence[Union[str, Path]]] = None,
        template_path: Optional[Union[str, Path]] = None,
        raw_material_paths: Optional[Sequence[Union[str, Path]]] = None,
        header: Optional[Dict[str, Any]] = None,
    ) -> Tuple[bool, Optional[str]]:
        if not self.user_approved or not self.approval or self.approval.get("invalidated"):
            return False, "报告尚未批准或批准已失效"
        try:
            saved_kwargs = self.approval.get("context") or {}
            if md_path and saved_kwargs.get("md_path") and Path(md_path).resolve() != Path(saved_kwargs["md_path"]).resolve():
                return False, "当前报告与审批报告路径不同"
            saved_manifest = self.approval.get("approval_manifest") or {}
            # 仅当审批上下文显式锁定过对应维度时才校验该维度变化；若未传参数（如 snapshot 实时探测）则从 context 还原
            eff_att = attachments if attachments is not None else saved_kwargs.get("attachments")
            if saved_kwargs.get("attachments") is None and not saved_manifest.get("attachments_manifest_hash"):
                if attachments is None:
                    eff_att = None
            elif saved_kwargs.get("attachments") is None and attachments is None:
                eff_att = None
            eff_mat = raw_material_paths if (raw_material_paths is not None and saved_kwargs.get("raw_material_paths") is not None) else saved_kwargs.get("raw_material_paths")
            eff_tpl = template_path if (template_path and saved_kwargs.get("template_path")) else saved_kwargs.get("template_path")
            eff_img = images_dir if (images_dir is not None and (saved_kwargs.get("images_dir") or self.artifacts.get("figures", {}).get("dir"))) else (saved_kwargs.get("images_dir") or self.artifacts.get("figures", {}).get("dir"))
            eff_md = md_path if md_path is not None else saved_kwargs.get("md_path")
            eff_hdr = header if (header is not None and saved_kwargs.get("header") is not None) else saved_kwargs.get("header")
            _, cur_hash = self.compute_approval_manifest(
                md_path=eff_md,
                images_dir=eff_img,
                attachments=eff_att,
                template_path=eff_tpl,
                raw_material_paths=eff_mat,
                header=eff_hdr,
            )
        except Exception as exc:
            return False, f"无法校验审批清单完整性: {exc}"
        if cur_hash != self.approval.get("approval_hash"):
            return False, "审批后检测到报告、数据、图表、附件、页眉或模板发生变化，批准已自动失效，请重新审核。"
        return True, None

    def approve_report(
        self,
        operation_source: str = "studio_ui",
        decision_basis: Optional[str] = None,
        user_quote: str = "",
        md_path: Optional[Union[str, Path]] = None,
        images_dir: Optional[Union[str, Path]] = None,
        attachments: Optional[Sequence[Union[str, Path]]] = None,
        template_path: Optional[Union[str, Path]] = None,
        raw_material_paths: Optional[Sequence[Union[str, Path]]] = None,
        header: Optional[Dict[str, Any]] = None,
        strict_ui_approval: bool = False,
        approved_by: Optional[str] = None,
        expected_hash: Optional[str] = None,
        expected_figures_hash: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        最终手写渲染前的正式审核批准（v0.6.1 单锁防 TOCTOU）：
        - 在同一把跨进程 `file_lock` 内单次读取报告文本、计算 `approval_manifest`，并冻结完整不可变快照目录 `.approved_snapshots/<id>/`；
        - 写完快照后回读 `report.md` 核验 SHA-256 与 `report_md_hash` 严格一致；
        - 若开启 `strict_ui_approval=True`，仅接受 Studio、本地 CLI 或授权采集通道。
        """
        eff_source = str(operation_source or "studio_ui").strip().lower()
        eff_basis = str(decision_basis or _default_basis(eff_source)).strip().lower()
        if approved_by and str(approved_by).strip().lower() != "user":
            raise PermissionError("最终实验报告确认闸门不可由非用户主体代行")
        if eff_source == "mcp_agent" and not user_quote.strip() and not strict_ui_approval:
            raise PermissionError("聊天委托审批需要记录明确的定稿指令")
        if strict_ui_approval and eff_source not in {"studio_ui", "cli", "lan_capture"}:
            raise PermissionError("已开启严格人工审核模式 (strict_ui_approval=true)，请在 Studio 画布点击或终端执行批准。")

        # 审批前严格要求无未决 Blocker/Confirmation、产物未过期、校验必须已通过
        self.assert_ready_for_render(require_validation=True, require_approval=False)

        eff_md = Path(md_path).resolve() if md_path else Path(self.artifacts.get("report", {}).get("md_path") or "")
        if not str(eff_md) or not eff_md.exists():
            raise FileNotFoundError("未找到待批准的报告 Markdown 文件")

        eff_img = Path(images_dir).resolve() if images_dir else (
            Path(self.artifacts["figures"]["dir"]).resolve()
            if (self.artifacts.get("figures") or {}).get("dir")
            else None
        )

        snap_dir = self.workspace_dir / ".approved_snapshots" / secrets.token_hex(16)
        snap_tmp = self.workspace_dir / ".approved_snapshot.tmp"

        with file_lock(self.state_path):
            md_text = eff_md.read_text(encoding="utf-8-sig")
            current_hash = sha256_text(md_text)
            if expected_hash is not None and expected_hash != current_hash:
                raise ValueError("FILE_CONFLICT: 报告已更新，请审阅最新正文")
            if self.artifacts["validation"].get("report_md_hash") != current_hash:
                raise ValueError("校验后的报告已更改，请重新校验")
            manifest, approval_hash = self.compute_approval_manifest(
                md_path=eff_md,
                images_dir=eff_img,
                attachments=attachments,
                template_path=template_path,
                raw_material_paths=raw_material_paths,
                header=header,
                md_text_override=md_text,
            )

            if expected_figures_hash is not None and expected_figures_hash != manifest["figures_manifest_hash"]:
                raise ValueError("审阅后图表已改变，请刷新并重新核对")

            # 每次批准使用独立目录，已启动的渲染可继续读取旧版本。
            if snap_tmp.exists():
                shutil.rmtree(snap_tmp, ignore_errors=True)
            snap_tmp.mkdir(parents=True, exist_ok=True)
            frozen_md = snap_tmp / "report.md"
            atomic_write_text(frozen_md, md_text, encoding="utf-8")

            if manifest["analysis_summary_hash"]:
                summary = self.artifacts["summary"]["path"]
                shutil.copy2(summary, snap_tmp / "analysis_summary.json")
                if sha256_file(snap_tmp / "analysis_summary.json") != manifest["analysis_summary_hash"]:
                    raise ValueError("创建快照期间分析摘要发生变化")
            frozen_fig_dir = snap_tmp / "figures"
            if eff_img and eff_img.exists() and eff_img.is_dir():
                figs = review_figures(eff_img)
                if figs:
                    frozen_fig_dir.mkdir(parents=True, exist_ok=True)
                    for fp in figs:
                        shutil.copy2(fp, frozen_fig_dir / fp.name)

            frozen_att_dir = snap_tmp / "attachments"
            frozen_att_rel: List[str] = []
            if attachments:
                valid_atts = [Path(a).expanduser().resolve() for a in attachments if Path(a).expanduser().resolve().is_file()]
                if valid_atts:
                    frozen_att_dir.mkdir(parents=True, exist_ok=True)
                    for idx, ap in enumerate(valid_atts):
                        dst_att = frozen_att_dir / f"{idx:03d}_{ap.name}"
                        shutil.copy2(ap, dst_att)
                        frozen_att_rel.append(str(snap_dir / "attachments" / dst_att.name))

            frozen_tpl_path = ""
            frozen_background = None
            if template_path:
                tp = Path(template_path).expanduser().resolve()
                if tp.exists() and tp.is_file():
                    shutil.copy2(tp, snap_tmp / f"template{tp.suffix}")
                    frozen_tpl_path = str(snap_dir / f"template{tp.suffix}")
                    if manifest["background_hash"]:
                        from hwlab.config import PaperConfig
                        bg = PaperConfig.load(tp).background_image
                        frozen_background = "background" + bg.suffix
                        shutil.copy2(bg, snap_tmp / frozen_background)

            self._verify_snapshot(snap_tmp, manifest, frozen_att_rel, frozen_tpl_path, frozen_background)
            snap_dir.parent.mkdir(exist_ok=True)
            snap_tmp.rename(snap_dir)

            final_snap_md = snap_dir / "report.md"
            final_snap_figs = snap_dir / "figures"

            now = _utc_now()
            approval_source = "chat_delegated" if eff_source == "mcp_agent" else eff_source
            self.approval = {
                "approval_hash": approval_hash,
                "approval_manifest": manifest,
                "approval_source": approval_source,
                "operation_source": eff_source,
                "decision_basis": eff_basis,
                "user_quote": str(user_quote or ""),
                "snapshot_dir": str(snap_dir),
                "snapshot_md_path": str(final_snap_md),
                "snapshot_figures_dir": str(final_snap_figs) if final_snap_figs.exists() else None,
                "snapshot_attachments": frozen_att_rel,
                "snapshot_template_path": frozen_tpl_path or None,
                "snapshot_background": frozen_background,
                "approved_at": now,
                "invalidated": False,
                "context": {
                    "md_path": str(eff_md),
                    "images_dir": str(eff_img) if eff_img else None,
                    "attachments": [str(Path(a).resolve()) for a in (attachments or [])],
                    "raw_material_paths": [str(Path(m).resolve()) for m in (raw_material_paths or [])],
                    "template_path": str(Path(template_path).resolve()) if template_path else None,
                    "header": {str(k): str(v) for k, v in dict(header).items() if v is not None} if header is not None else None,
                },
            }
            self.user_approved = True
            self.approved_spec_hash = self.spec_hash
            self.approved_by = approval_source
            self.approved_at = now
            self.state = "USER_APPROVAL"
            self._log(
                "approve_report",
                {"approval_hash": approval_hash[:12], "approval_source": approval_source, "decision_basis": eff_basis},
            )
            self.save()
        return self.snapshot()

    @staticmethod
    def _verify_snapshot(directory, manifest, attachments, template, background):
        def digest(items):
            return sha256_text(json.dumps(items, ensure_ascii=False))

        report = directory / "report.md"
        figures = sorted((p for p in (directory / "figures").glob("*") if p.is_file()), key=lambda p: p.name)
        frozen = [directory / "attachments" / Path(p).name for p in attachments]
        if (not report.is_file()
                or sha256_text(report.read_text(encoding="utf-8-sig")) != manifest["report_md_hash"]
                or digest([(p.name, sha256_file(p)) for p in figures]) != manifest["figures_manifest_hash"]
                or digest([(p.name.split("_", 1)[1], sha256_file(p)) for p in frozen]) != manifest["attachments_manifest_hash"]
                or (sha256_file(directory / background) if background else "") != manifest.get("background_hash", "")
                or (sha256_file(directory / Path(template).name) if template else "") != manifest["template_hash"]):
            raise ValueError("审批快照不完整或内容发生变化，请重新审核")

    def assert_ready_for_render(
        self,
        require_validation: bool = True,
        require_approval: bool = False,
        md_path: Optional[Union[str, Path]] = None,
        images_dir: Optional[Union[str, Path]] = None,
        attachments: Optional[Sequence[Union[str, Path]]] = None,
        template_path: Optional[Union[str, Path]] = None,
        raw_material_paths: Optional[Sequence[Union[str, Path]]] = None,
        header: Optional[Dict[str, Any]] = None,
        invalidate_stale: bool = True,
    ) -> Optional[Path]:
        if self.issue_manager.has_open_blockers() or self.issue_manager.has_open_confirmations():
            raise ValueError(
                "存在尚未处理的实验阻断或待确认问题，禁止渲染最终手写 PDF:\n"
                + self.issue_manager.format_concise_report()
            )
        self._custom_section()
        sum_art = self.artifacts.get("summary") or {}
        if sum_art.get("path") and sum_art.get("uncertainty_model_version") != UNCERTAINTY_MODEL_VERSION:
            raise ValueError("不确定度计算模型已更新，请重新分析、更新草稿并重新定稿。")
        if sum_art.get("stale"):
            raise ValueError("实验原始数据已修改且分析结果已过期 (stale=True)，请先重新运行分析并更新报告草稿后再渲染。")
        rep_art = self.artifacts.get("report") or {}
        if rep_art.get("stale"):
            raise ValueError("实验报告草稿已过期 (stale=True)，请先依据最新计算结果更新报告并重跑校验。")
        val_art = self.artifacts.get("validation") or {}
        if require_validation and (val_art.get("stale") or not val_art.get("passed")):
            raise ValueError("实验报告尚未通过最新一次校验闸门，请先执行 validate_report。")

        if require_approval:
            ok, reason = self._is_approval_valid_now(
                md_path=md_path,
                images_dir=images_dir,
                attachments=attachments,
                template_path=template_path,
                raw_material_paths=raw_material_paths,
                header=header,
            )
            if not ok:
                if invalidate_stale:
                    self._invalidate_approval(reason or "批准失效")
                    self.save()
                raise ValueError(f"最终报告尚未通过审核或审核已失效：{reason}")
            snapshot = self.approval
            if not snapshot.get("snapshot_dir") or "background_hash" not in snapshot["approval_manifest"]:
                raise ValueError("缺少完整审批快照，请重新审核")
            directory = Path(snapshot["snapshot_dir"])
            # The verifier hashes files inside this snapshot. Export must use those exact paths.
            for source in snapshot.get("snapshot_attachments", []):
                path = Path(source)
                if path != directory / "attachments" / path.name or path.resolve() != path:
                    raise ValueError("审批快照附件路径已变化，请重新审核")
            summary_hash = snapshot["approval_manifest"].get("analysis_summary_hash")
            if summary_hash and (not (directory / "analysis_summary.json").is_file()
                                 or sha256_file(directory / "analysis_summary.json") != summary_hash):
                raise ValueError("快照分析摘要校验失败，请重新审核")
            self._verify_snapshot(directory, snapshot["approval_manifest"],
                                  snapshot.get("snapshot_attachments", []), snapshot.get("snapshot_template_path"),
                                  snapshot.get("snapshot_background"))
            return directory / "report.md"
        return None

    def snapshot(self) -> Dict[str, Any]:
        val_art = self.artifacts.get("validation") or {}
        sum_art = self.artifacts.get("summary") or {}
        rep_art = self.artifacts.get("report") or {}
        can_render = (
            self.issue_manager.can_render()
            and bool(val_art.get("passed"))
            and not bool(sum_art.get("stale"))
            and not bool(rep_art.get("stale"))
            and not bool(val_art.get("stale"))
        )
        outdated = bool(sum_art.get("path") and sum_art.get("uncertainty_model_version") != UNCERTAINTY_MODEL_VERSION)
        approval_stale_reason: Optional[str] = None
        try:
            self._custom_section()
        except (OSError, ValueError) as exc:
            can_render = False
            approval_stale_reason = str(exc)
        if self.user_approved and self.approval and not self.approval.get("invalidated"):
            ok, reason = self._is_approval_valid_now()
            approval_valid = bool(ok)
            if not ok:
                approval_stale_reason = reason
        else:
            approval_valid = False
        if outdated:
            can_render = approval_valid = False
            approval_stale_reason = "不确定度计算模型已更新，请重新分析、更新草稿并重新定稿。"
        return {
            "revision": self.revision,
            "state": self.state,
            "state_path": str(self.state_path),
            "workspace_dir": str(self.workspace_dir),
            "spec_hash": self.spec_hash,
            "can_render": can_render,
            "approval_valid": approval_valid,
            "approval_stale_reason": approval_stale_reason,
            "ready_for_final_pdf": bool(can_render and approval_valid),
            "user_approved": self.user_approved,
            "approval": self.approval,
            "issue_counts": self.issue_manager.summary_counts(),
            "issues": self.issue_manager.to_dicts(),
            "concise_issues": self.issue_manager.format_concise_report(),
            "modifications": self.modifications,
            "artifacts": self.artifacts,
            "audit_log_count": len(self.audit_log),
        }

    def save(self, expected_revision: Optional[int] = None) -> Path:
        payload = {
            "version": 2,
            "state": self.state,
            "spec_hash": self.spec_hash,
            "original_spec": self.original_spec,
            "spec": self.spec,
            "artifacts": self.artifacts,
            "issues": self.issue_manager.to_dicts(),
            "modifications": self.modifications,
            "approval": self.approval,
            "user_approved": self.user_approved,
            "approved_spec_hash": self.approved_spec_hash,
            "approved_by": self.approved_by,
            "approved_at": self.approved_at,
            "audit_log": self.audit_log,
        }
        exp_rev = self.revision if (expected_revision is None and self.state_path.exists()) else expected_revision
        self.revision = save_json_with_revision(self.state_path, payload, expected_revision=exp_rev)
        return self.state_path
