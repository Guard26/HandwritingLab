"""
HandwritingLab 多轮交互实验助教工作流状态机 (Workflow State Machine)

设计原则：
1. 无问题自动连跑，有问题才暂停集中汇报：仅在存在未决 Blocker / Confirmation 或人工审稿节点才停下；
2. 脏数据失效链条：一旦上游数据、仪器信息、异常点选择或 OCR 确认发生变更，`spec_hash` 改变并立即将下游摘要、图表、报告草稿与校验结果全部标记 `stale=True`，杜绝使用过期结果；
3. 不可绕过的硬闸门：`assert_ready_for_render()` 在任何未决 Blocker / Confirmation 或产物过期时拒绝生成最终手写 PDF；
4. 全程不可变审计日志 `audit_log`：记录每次输入修改、决策理由与批准动作。
"""

from __future__ import annotations

import copy
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

from hwlab.experiment.analyzer import analyze_experiment, compute_spec_hash, load_experiment_spec
from hwlab.experiment.issues import (
    SEVERITY_BLOCKER,
    SEVERITY_CONFIRMATION,
    STATUS_OPEN,
    IssueManager,
)
from hwlab.experiment.plotter import plot_experiment_assets
from hwlab.experiment.report_builder import generate_report_draft, validate_report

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


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _try_parse_float(raw: str) -> Optional[float]:
    try:
        v = float(str(raw).strip())
        return v
    except ValueError:
        return None


class ExperimentWorkflow:
    """持久化物理实验工作流状态机（绑定工作区 `experiment_state.json`）。"""

    def __init__(self, state_path: Union[str, Path], data: Optional[Dict[str, Any]] = None) -> None:
        self.state_path = Path(state_path).resolve()
        self.workspace_dir = self.state_path.parent
        d = copy.deepcopy(data or {})
        self.state: str = str(d.get("state") or "INGEST")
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
        if p.exists():
            raw = json.loads(p.read_text(encoding="utf-8-sig"))
            wf = cls(p, raw)
            if spec is not None and not wf.spec:
                wf.set_spec(spec, reason="initial_spec")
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

    def _invalidate_downstream(self, reason: str, old_hash: str, new_hash: str) -> None:
        for key in ("summary", "figures", "report", "validation"):
            art = self.artifacts.setdefault(key, {})
            if art.get("path") or art.get("dir") or art.get("md_path") or art.get("result") is not None:
                art["stale"] = True
        if isinstance(self.artifacts.get("validation"), dict):
            self.artifacts["validation"]["passed"] = False
        self.user_approved = False
        self.approved_spec_hash = None
        self.state = "REANALYZE"
        self._log("invalidate_downstream", {"reason": reason, "old_hash": old_hash[:12], "new_hash": new_hash[:12]})

    def set_spec(self, spec: Dict[str, Any], reason: str = "update_spec") -> bool:
        new_spec = copy.deepcopy(spec)
        new_hash = compute_spec_hash(new_spec)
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
        if self.issue_manager.has_open_blockers():
            self.state = "BLOCKED"
        elif self.issue_manager.has_open_confirmations():
            self.state = "NEEDS_CONFIRMATION"
        elif self.artifacts.get("validation", {}).get("passed") and not self.artifacts.get("validation", {}).get("stale"):
            self.state = "USER_APPROVAL" if self.user_approved else "REPORT_REVIEW"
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
        summary = analyze_experiment(self.spec, out_json=eff_out)

        # 用最新分析期问题覆盖 analyze/fit/derived/units/ocr 阶段，保留人工已做过的决定
        new_mgr = IssueManager()
        # 保留当前仍在非分析阶段（如 validate/report/glyphs）已有的问题
        for old_it in self.issue_manager.list_issues():
            if old_it.stage in ("validate", "report", "plot", "glyphs", "render"):
                new_mgr.extend_from_dicts([old_it])
        new_mgr.extend_from_dicts(summary.get("issues") or [])
        self.issue_manager = new_mgr

        self.spec_hash = summary["spec_hash"]
        self.artifacts["summary"] = {
            "path": str(eff_out),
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
        self._log("run_plots", {"count": info.get("count", 0)})
        self.save()
        return info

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
        eff_figs = figures if figures is not None else (self.artifacts.get("figures") or {}).get("figures")
        eff_md = Path(out_md).resolve() if out_md else (self.workspace_dir / "experiment_report_draft.md")
        res = generate_report_draft(
            sum_info["path"],
            out_md=eff_md,
            figures=eff_figs,
            experiment_meta=experiment_meta,
            include_sections_1_to_3=include_sections_1_to_3,
        )
        self.artifacts["report"] = {
            "md_path": str(eff_md),
            "spec_hash": self.spec_hash,
            "stale": False,
            "updated_at": _utc_now(),
        }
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
        val = validate_report(
            md_path=eff_md,
            summary_path=sum_p,
            profile_path=profile_path,
            images_dir=eff_img,
            state_path=self.state_path,
        )
        self.artifacts["validation"] = {
            "passed": bool(val["passed"]),
            "spec_hash": self.spec_hash,
            "stale": False,
            "updated_at": _utc_now(),
            "errors": val.get("errors") or [],
            "warnings": val.get("warnings") or [],
        }
        self._sync_state_from_issues()
        if not val["passed"]:
            self.state = "BLOCKED"
        self._log("run_validate", {"passed": bool(val["passed"]), "error_count": len(val.get("errors") or [])})
        self.save()
        val["workflow_state"] = self.state
        return val

    def update_data(self, patch: Dict[str, Any], auto_reanalyze: bool = True) -> Dict[str, Any]:
        """
        修改实验测量数据、拟合参数、仪器精度或 OCR 确认值：
        1. 支持按测量量 `symbol` 做精准部分补丁 (`measurement_updates: {"T": {"values": ..., "instrument_error": ...}}`)；
        2. 支持按 OCR 索引做修正 (`ocr_updates: [{"index": 0, "confirmed": True, "final_value": 1.23}]`)；
        3. 支持直接顶层合并更新 (`measurements`, `fits`, `derived`, `constants`, `ocr_records`)；
        4. 一旦内容变化自动标记全部下游产物 stale=True，并按需立即重算！
        """
        new_spec = copy.deepcopy(self.spec)

        for top_key in ("title", "constants", "measurements", "fits", "derived", "covariances", "ocr_records", "auto_convert_si", "require_instrument_error"):
            if top_key in patch:
                new_spec[top_key] = copy.deepcopy(patch[top_key])

        meas_updates = patch.get("measurement_updates") or {}
        if isinstance(meas_updates, dict):
            for sym, up in meas_updates.items():
                for m in new_spec.get("measurements") or []:
                    if (m.get("symbol") or m.get("name")) == sym and isinstance(up, dict):
                        m.update(copy.deepcopy(up))

        fit_updates = patch.get("fit_updates") or {}
        if isinstance(fit_updates, dict):
            for fname, up in fit_updates.items():
                for f in new_spec.get("fits") or []:
                    if (f.get("name") == fname or f.get("alias") == fname) and isinstance(up, dict):
                        f.update(copy.deepcopy(up))

        ocr_updates = patch.get("ocr_updates") or []
        if isinstance(ocr_updates, list) and ocr_updates:
            recs = new_spec.setdefault("ocr_records", [])
            for upd in ocr_updates:
                idx = upd.get("index")
                sym = upd.get("target_symbol")
                for rec in recs:
                    if (idx is not None and rec.get("index") == idx) or (sym and rec.get("target_symbol") == sym):
                        rec.update(copy.deepcopy(upd))
                        # 同步把确认后的数值写回对应测量值位置
                        if "final_value" in upd and rec.get("target_symbol") and rec.get("value_index") is not None:
                            for m in new_spec.get("measurements") or []:
                                if (m.get("symbol") or m.get("name")) == rec["target_symbol"]:
                                    v_idx = int(rec["value_index"])
                                    vals = list(m.get("values") or [])
                                    if 0 <= v_idx < len(vals):
                                        vals[v_idx] = upd["final_value"]
                                        m["values"] = vals

        changed = self.set_spec(new_spec, reason="user_update_data")
        self.save()
        if auto_reanalyze:
            summary = self.run_analysis()
            return {"updated": changed, "reanalyzed": True, "summary": summary, "workflow": self.snapshot()}
        return {"updated": changed, "reanalyzed": False, "workflow": self.snapshot()}

    def resolve_issue(
        self,
        issue_id: str,
        decision: str,
        rationale: str = "",
        resolved_by: str = "user",
        auto_reanalyze: bool = True,
    ) -> Dict[str, Any]:
        """
        处理单个待确认或阻塞问题：
        - Blocker 严禁由 Agent 私自关闭（resolved_by != "user" 将直接抛 PermissionError）；
        - 对异常点、OCR 低置信度与仪器误差的决策自动回写 spec 并失效重算，避免过期计算结果留存。
        """
        issue = self.issue_manager.resolve(
            issue_id=issue_id,
            decision=decision,
            rationale=rationale,
            resolved_by=resolved_by,
        )
        self._log(
            "resolve_issue",
            {"issue_id": issue_id, "code": issue.code, "decision": decision, "resolved_by": resolved_by},
        )

        spec_mutated = False
        new_spec = copy.deepcopy(self.spec)
        dec_s = str(decision).strip()

        if issue.code == "OUTLIER_DETECTED":
            sym = str(issue.evidence.get("symbol") or "")
            out_indices = [int(o["index"]) for o in (issue.evidence.get("outliers") or [])]
            for m in new_spec.get("measurements") or []:
                if (m.get("symbol") or m.get("name")) == sym:
                    if dec_s.lower() in ("exclude", "剔除", "remove"):
                        m["outlier_policy"] = "exclude"
                        m["confirmed_exclude_indices"] = sorted(
                            set(list(m.get("confirmed_exclude_indices") or []) + out_indices)
                        )
                    else:
                        m["outlier_policy"] = "keep"
                    spec_mutated = True

        elif issue.code == "OCR_LOW_CONFIDENCE":
            rec_idx = issue.evidence.get("index")
            target_sym = str(issue.evidence.get("target_symbol") or "")
            parsed_num = _try_parse_float(dec_s)
            for rec in new_spec.get("ocr_records") or []:
                if rec.get("index") == rec_idx or (target_sym and rec.get("target_symbol") == target_sym):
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
                                        vals[int(v_idx)] = parsed_num
                                        m["values"] = vals
                    spec_mutated = True

        elif issue.code == "INSTRUMENT_ERROR_REQUIRED":
            sym = str(issue.evidence.get("symbol") or "")
            parsed_err = _try_parse_float(dec_s)
            for m in new_spec.get("measurements") or []:
                if (m.get("symbol") or m.get("name")) == sym:
                    if parsed_err is not None:
                        m["instrument_error"] = abs(parsed_err)
                    elif dec_s.lower() in ("zero", "0", "ignore", "use_zero"):
                        m["instrument_error"] = 0.0
                    spec_mutated = True

        reanalyzed = False
        summary: Optional[Dict[str, Any]] = None
        if spec_mutated:
            self.set_spec(new_spec, reason=f"resolve_{issue.code}")
            if auto_reanalyze:
                summary = self.run_analysis()
                # 防止非数据变更导致的已确认提示被重新打开：确保原 issue 维持已解决记录
                reanalyzed = True

        # 若问题不在分析端重算中（如 validate 阶段非致命提醒），同步刷新状态
        self._sync_state_from_issues()
        self.save()
        return {
            "resolved_issue": issue.to_dict(),
            "spec_mutated": spec_mutated,
            "reanalyzed": reanalyzed,
            "summary": summary,
            "workflow": self.snapshot(),
        }

    def approve_report(self, approved_by: str = "user") -> Dict[str, Any]:
        if str(approved_by).strip().lower() != "user":
            raise PermissionError("最终实验报告确认闸门必须由用户本人批准 (approved_by='user')")
        self.assert_ready_for_render(require_validation=True)
        self.user_approved = True
        self.approved_spec_hash = self.spec_hash
        self.approved_by = approved_by
        self.approved_at = _utc_now()
        self.state = "USER_APPROVAL"
        self._log("user_approve_report", {"approved_spec_hash": self.spec_hash[:12]})
        self.save()
        return self.snapshot()

    def assert_ready_for_render(self, require_validation: bool = False) -> None:
        if self.issue_manager.has_open_blockers() or self.issue_manager.has_open_confirmations():
            raise ValueError(
                "存在尚未处理的实验阻断或待确认问题，禁止渲染最终手写 PDF:\n"
                + self.issue_manager.format_concise_report()
            )
        sum_art = self.artifacts.get("summary") or {}
        if sum_art.get("stale"):
            raise ValueError("实验原始数据已修改且分析结果已过期 (stale=True)，请先重新运行分析并更新报告草稿后再渲染。")
        rep_art = self.artifacts.get("report") or {}
        if rep_art.get("stale"):
            raise ValueError("实验报告草稿已过期 (stale=True)，请先依据最新计算结果更新报告并重跑校验。")
        val_art = self.artifacts.get("validation") or {}
        if require_validation and (val_art.get("stale") or not val_art.get("passed")):
            raise ValueError("实验报告尚未通过最新一次校验闸门，请先执行 validate_report。")

    def snapshot(self) -> Dict[str, Any]:
        return {
            "state": self.state,
            "state_path": str(self.state_path),
            "workspace_dir": str(self.workspace_dir),
            "spec_hash": self.spec_hash,
            "can_render": self.issue_manager.can_render() and not bool((self.artifacts.get("summary") or {}).get("stale")),
            "user_approved": self.user_approved,
            "issue_counts": self.issue_manager.summary_counts(),
            "issues": self.issue_manager.to_dicts(),
            "concise_issues": self.issue_manager.format_concise_report(),
            "artifacts": self.artifacts,
            "audit_log_count": len(self.audit_log),
        }

    def save(self) -> Path:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "state": self.state,
            "spec_hash": self.spec_hash,
            "spec": self.spec,
            "artifacts": self.artifacts,
            "issues": self.issue_manager.to_dicts(),
            "user_approved": self.user_approved,
            "approved_spec_hash": self.approved_spec_hash,
            "approved_by": self.approved_by,
            "approved_at": self.approved_at,
            "audit_log": self.audit_log,
        }
        self.state_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return self.state_path
