"""
HandwritingLab 统一问题管理中心 (Issue Manager)

核心设计哲学（v0.6.0）：
1. 问题不是靠改状态消失，而是靠消除根因自然消除：
   - 严禁任何客户端（UI / CLI / MCP）强行关闭 `Blocker`；
   - `Blocker` 仅能通过 `reconcile_stage_issues()` 在重新校验/重算通过后自动转为 `auto_resolved` 并保留完整历史；
   - 若同类问题复发，则自动重开为 `open` 并追加复发记录。
2. 真实操作来源与依据分轨留痕：`operation_source` (`studio_ui / cli / mcp_agent`) + `decision_basis` (`direct_user_ui / direct_user_cli / agent_relayed_chat`)；
3. 问题收集与展示分离：按阶段与严重程度集中排序，输出极简「发现的问题 / 建议」列表。
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Sequence

SEVERITY_BLOCKER = "blocker"
SEVERITY_CONFIRMATION = "confirmation"
SEVERITY_SUGGESTION = "suggestion"

_SEVERITY_ORDER: Dict[str, int] = {
    SEVERITY_BLOCKER: 0,
    SEVERITY_CONFIRMATION: 1,
    SEVERITY_SUGGESTION: 2,
}

STATUS_OPEN = "open"
STATUS_RESOLVED = "resolved"
STATUS_AUTO_RESOLVED = "auto_resolved"
STATUS_ACCEPTED = "accepted"
STATUS_DISMISSED = "dismissed"

_CLOSED_STATUSES = (STATUS_RESOLVED, STATUS_AUTO_RESOLVED, STATUS_ACCEPTED, STATUS_DISMISSED)

_STAGE_ORDER: Dict[str, int] = {
    "ingest": 0,
    "extract": 1,
    "ocr": 2,
    "units": 3,
    "analyze": 4,
    "fit": 5,
    "derived": 6,
    "plot": 7,
    "report": 8,
    "validate": 9,
    "glyphs": 10,
    "render": 11,
}


def _iso_utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _stable_issue_id(stage: str, code: str, source_reference: str) -> str:
    raw = f"{stage}|{code}|{source_reference}".encode("utf-8")
    return "iss_" + hashlib.sha1(raw).hexdigest()[:10]


@dataclass
class Issue:
    id: str
    stage: str
    code: str
    severity: str
    title: str
    message: str
    evidence: Dict[str, Any] = field(default_factory=dict)
    suggested_action: str = ""
    requires_user: bool = False
    status: str = STATUS_OPEN
    resolution: Optional[Dict[str, Any]] = None
    source_reference: str = ""
    history: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "stage": self.stage,
            "code": self.code,
            "severity": self.severity,
            "title": self.title,
            "message": self.message,
            "evidence": self.evidence,
            "suggested_action": self.suggested_action,
            "requires_user": self.requires_user,
            "status": self.status,
            "resolution": self.resolution,
            "source_reference": self.source_reference,
            "history": self.history,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Issue":
        sev = str(data.get("severity") or SEVERITY_SUGGESTION).lower()
        if sev not in _SEVERITY_ORDER:
            sev = SEVERITY_SUGGESTION
        req = data.get("requires_user")
        if req is None:
            req = sev in (SEVERITY_BLOCKER, SEVERITY_CONFIRMATION)
        return cls(
            id=str(
                data.get("id")
                or _stable_issue_id(
                    str(data.get("stage", "analyze")),
                    str(data.get("code", "ISSUE")),
                    str(data.get("source_reference", "")),
                )
            ),
            stage=str(data.get("stage") or "analyze"),
            code=str(data.get("code") or "GENERAL"),
            severity=sev,
            title=str(data.get("title") or data.get("code") or "问题提醒"),
            message=str(data.get("message") or ""),
            evidence=dict(data.get("evidence") or {}),
            suggested_action=str(data.get("suggested_action") or ""),
            requires_user=bool(req),
            status=str(data.get("status") or STATUS_OPEN),
            resolution=dict(data["resolution"]) if isinstance(data.get("resolution"), dict) else None,
            source_reference=str(data.get("source_reference") or ""),
            history=list(data.get("history") or []),
        )


class IssueManager:
    """统一收集、排序、自动消解、保留历史并裁决各模块质量问题。"""

    def __init__(self, issues: Optional[Iterable[Any]] = None) -> None:
        self._items: Dict[str, Issue] = {}
        if issues:
            self.extend_from_dicts(issues)

    def add(
        self,
        stage: str,
        code: str,
        severity: str,
        title: str,
        message: str,
        evidence: Optional[Dict[str, Any]] = None,
        suggested_action: str = "",
        requires_user: Optional[bool] = None,
        source_reference: str = "",
        issue_id: Optional[str] = None,
        reset_on_change: bool = False,
    ) -> Issue:
        sev = str(severity).strip().lower()
        if sev not in _SEVERITY_ORDER:
            raise ValueError(f"非法的问题严重级别: {severity}")
        eff_req = bool(requires_user) if requires_user is not None else (sev in (SEVERITY_BLOCKER, SEVERITY_CONFIRMATION))
        eff_id = issue_id or _stable_issue_id(stage, code, source_reference)
        ev = dict(evidence or {})

        existing = self._items.get(eff_id)
        if existing is not None:
            changed = (existing.evidence != ev) or (existing.message != message)
            existing.stage = stage
            existing.code = code
            existing.severity = sev
            existing.title = title
            existing.message = message
            existing.evidence = ev
            existing.suggested_action = suggested_action
            existing.requires_user = eff_req
            existing.source_reference = source_reference
            if reset_on_change and changed and existing.status != STATUS_OPEN:
                existing.status = STATUS_OPEN
                existing.resolution = None
                existing.history.append({"event": "reopened", "ts": _iso_utc_now(), "reason": "证据变更自动重开"})
            return existing

        item = Issue(
            id=eff_id,
            stage=stage,
            code=code,
            severity=sev,
            title=title,
            message=message,
            evidence=ev,
            suggested_action=suggested_action,
            requires_user=eff_req,
            status=STATUS_OPEN,
            resolution=None,
            source_reference=source_reference,
            history=[{"event": "created", "severity": sev, "ts": _iso_utc_now(), "message": message}],
        )
        self._items[eff_id] = item
        return item

    def extend_from_dicts(self, items: Iterable[Any]) -> None:
        for raw in items:
            if isinstance(raw, Issue):
                self._items[raw.id] = raw
            elif isinstance(raw, dict):
                iss = Issue.from_dict(raw)
                self._items[iss.id] = iss

    def get(self, issue_id: str) -> Optional[Issue]:
        return self._items.get(issue_id)

    def clear_stage(self, stage: str, preserve_resolved: bool = True) -> None:
        to_del = [
            iid
            for iid, it in self._items.items()
            if it.stage == stage and (not preserve_resolved or it.status == STATUS_OPEN)
        ]
        for iid in to_del:
            del self._items[iid]

    def reconcile_stage_issues(
        self,
        stages: Sequence[str],
        fresh_issues: Iterable[Any],
        spec_hash: str = "",
    ) -> Dict[str, int]:
        """
        对指定阶段执行「不删历史 + 自动消除 + 复发重开」同步：
        - 原处于 open 状态且归属 `stages`，但本轮未再检出 -> 自动转为 `auto_resolved` 并记入 history；
        - 本轮重新检出且原处于已关闭状态 (`auto_resolved`/`resolved` 等) -> 自动重开为 `open`；
        - 已由学生决断过的 Confirmation 若未改变则保留历史决议记录。
        """
        stage_set = set(stages)
        fresh_list: List[Issue] = [
            (it if isinstance(it, Issue) else Issue.from_dict(it)) for it in fresh_issues
        ]
        fresh_by_id: Dict[str, Issue] = {it.id: it for it in fresh_list}
        stats = {"auto_resolved": 0, "reopened": 0, "opened": 0}
        now = _iso_utc_now()

        for iid, old_it in list(self._items.items()):
            if old_it.stage not in stage_set:
                continue
            if iid not in fresh_by_id:
                if old_it.status == STATUS_OPEN:
                    old_it.status = STATUS_AUTO_RESOLVED
                    old_it.resolution = {
                        "decision": "auto_resolved",
                        "rationale": "修复根因并重新检查通过，引擎自动消除",
                        "operation_source": "engine",
                        "decision_basis": "recheck_passed",
                        "spec_hash": spec_hash,
                        "resolved_at": now,
                    }
                    old_it.history.append(
                        {"event": "auto_resolved", "spec_hash": spec_hash, "ts": now, "reason": "重新检查通过"}
                    )
                    stats["auto_resolved"] += 1

        for iid, f_it in fresh_by_id.items():
            old_it = self._items.get(iid)
            if old_it is None:
                if not f_it.history:
                    f_it.history = [{"event": "created", "severity": f_it.severity, "spec_hash": spec_hash, "ts": now}]
                self._items[iid] = f_it
                stats["opened"] += 1
            else:
                old_it.stage = f_it.stage
                old_it.code = f_it.code
                old_it.severity = f_it.severity
                old_it.title = f_it.title
                old_it.message = f_it.message
                old_it.evidence = f_it.evidence
                old_it.suggested_action = f_it.suggested_action
                old_it.requires_user = f_it.requires_user
                old_it.source_reference = f_it.source_reference
                if old_it.status in _CLOSED_STATUSES:
                    old_it.status = STATUS_OPEN
                    old_it.resolution = None
                    old_it.history.append(
                        {"event": "reopened", "severity": f_it.severity, "spec_hash": spec_hash, "ts": now, "message": f_it.message}
                    )
                    stats["reopened"] += 1
        return stats

    def list_issues(
        self,
        stage: Optional[str] = None,
        severity: Optional[str] = None,
        status: Optional[str] = None,
    ) -> List[Issue]:
        res: List[Issue] = []
        for it in self._items.values():
            if stage and it.stage != stage:
                continue
            if severity and it.severity != severity:
                continue
            if status and it.status != status:
                continue
            res.append(it)
        res.sort(
            key=lambda x: (
                0 if x.status == STATUS_OPEN else 1,
                _SEVERITY_ORDER.get(x.severity, 9),
                _STAGE_ORDER.get(x.stage, 99),
                x.id,
            )
        )
        return res

    def sorted_issues(self, only_open: bool = True) -> List[Issue]:
        return self.list_issues(status=STATUS_OPEN if only_open else None)

    def resolve(
        self,
        issue_id: str,
        decision: str,
        rationale: str = "",
        operation_source: str = "cli",
        decision_basis: str = "direct_user_cli",
        user_instruction: str = "",
        resolved_by: Optional[str] = None,
        new_status: Optional[str] = None,
    ) -> Issue:
        item = self._items.get(issue_id)
        if item is None:
            raise KeyError(f"找不到对应问题 ID: {issue_id}")

        # v0.6.0 铁律：Blocker 禁止任何客户端手动强关，只能靠修复根因并重算自动消除！
        if item.severity == SEVERITY_BLOCKER:
            raise PermissionError(
                f"Blocker ({item.id}: {item.title}) 禁止手动强行关闭；请先修复数据/公式/报告根因，再重跑分析或校验由引擎自动消除。"
            )

        # 向后兼容老签名中未传 operation_source 但传了 resolved_by 的场景
        eff_source = str(operation_source or "cli").strip().lower()
        eff_basis = str(decision_basis or "direct_user_cli").strip().lower()
        if resolved_by and resolved_by.strip().lower() == "agent" and eff_source == "cli":
            eff_source = "mcp_agent"
            eff_basis = "agent_relayed_chat"

        eff_status = new_status or (STATUS_ACCEPTED if item.severity == SEVERITY_SUGGESTION else STATUS_RESOLVED)
        if eff_status not in (STATUS_RESOLVED, STATUS_ACCEPTED, STATUS_DISMISSED):
            eff_status = STATUS_RESOLVED

        now = _iso_utc_now()
        item.status = eff_status
        item.resolution = {
            "decision": str(decision),
            "rationale": str(rationale or ""),
            "operation_source": eff_source,
            "decision_basis": eff_basis,
            "user_instruction": str(user_instruction or ""),
            "resolved_at": now,
        }
        item.history.append(
            {
                "event": eff_status,
                "decision": str(decision),
                "operation_source": eff_source,
                "decision_basis": eff_basis,
                "ts": now,
            }
        )
        return item

    def has_open_blockers(self) -> bool:
        return any(it.severity == SEVERITY_BLOCKER and it.status == STATUS_OPEN for it in self._items.values())

    def has_open_confirmations(self) -> bool:
        return any(it.severity == SEVERITY_CONFIRMATION and it.status == STATUS_OPEN for it in self._items.values())

    def can_render(self) -> bool:
        return not self.has_open_blockers() and not self.has_open_confirmations()

    def summary_counts(self) -> Dict[str, int]:
        counts = {
            "total": len(self._items),
            "open_blocker": 0,
            "open_confirmation": 0,
            "open_suggestion": 0,
            "resolved": 0,
            "auto_resolved": 0,
        }
        for it in self._items.values():
            if it.status != STATUS_OPEN:
                counts["resolved"] += 1
                if it.status == STATUS_AUTO_RESOLVED:
                    counts["auto_resolved"] += 1
            elif it.severity == SEVERITY_BLOCKER:
                counts["open_blocker"] += 1
            elif it.severity == SEVERITY_CONFIRMATION:
                counts["open_confirmation"] += 1
            else:
                counts["open_suggestion"] += 1
        return counts

    def to_dicts(self) -> List[Dict[str, Any]]:
        return [it.to_dict() for it in self.sorted_issues(only_open=False)]

    def format_concise_report(self, max_items: int = 5) -> str:
        """按极简「发现的问题 / 影响 / 建议」格式集中输出未决问题，避免刷屏。"""
        items = self.sorted_issues(only_open=True)
        if not items:
            return "当前未发现阻塞或待确认问题，可继续审核或生成手写 PDF。"
        lines: List[str] = []
        shown = items[:max_items]
        for idx, it in enumerate(shown, 1):
            tag = {"blocker": "阻断", "confirmation": "待确认", "suggestion": "建议"}.get(it.severity, it.severity)
            lines.append(f"[{idx}][{tag}][{it.id}] **发现的问题：** {it.title} — {it.message}")
            if it.suggested_action:
                lines.append(f"  **建议：** {it.suggested_action}")
        if len(items) > max_items:
            lines.append(f"（另有 {len(items) - max_items} 条低优先级问题已折叠）")
        return "\n".join(lines)
