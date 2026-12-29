from __future__ import annotations

import json
import re
from typing import Any

from tacoagent.graph.coordination import artifact_payload
from tacoagent.graph.patch_status import inspect_workspace_patch
from tacoagent.graph.state import HandoffDeliverable, HandoffScope, TacoGraphState


def _extract_focus(instruction: str) -> list[str]:
    text = str(instruction or "").strip()
    if not text:
        return []
    paths = re.findall(r"(?:[\w.-]+/)+[\w.-]+", text)
    symbols = re.findall(r"\b[A-Za-z_]\w*\b", text)
    keywords = list(dict.fromkeys([s for s in symbols if s.lower() not in {
        "the", "and", "for", "with", "this", "that", "from", "into", "return",
        "value", "none", "true", "false", "code", "find", "search", "research",
        "implement", "fix", "create", "update", "function", "class", "method",
        "import", "module", "file", "use", "using", "test", "tests",
    }]))[:8]
    return list(dict.fromkeys(paths + keywords))[:12]


def _task_subset(state: TacoGraphState, focus: list[str], limit: int = 600) -> str:
    task = str(state.get("task", ""))
    if not task:
        return ""
    if not focus or sum(len(k) for k in focus) < 4:
        base = task[:limit].strip()
        criteria = state.get("acceptance_criteria", [])
        if criteria:
            base += "\n\n验收标准:\n- " + "\n- ".join(str(c) for c in criteria[:3])
        return base
    lowered = task.lower()
    windows: list[tuple[int, int]] = []
    for kw in focus[:6]:
        idx = lowered.find(kw.lower())
        if idx >= 0:
            start = max(0, idx - 80)
            end = min(len(task), idx + len(kw) + 140)
            windows.append((start, end))
    if not windows:
        return task[:limit]
    windows.sort()
    merged: list[tuple[int, int]] = []
    for s, e in windows:
        if merged and s <= merged[-1][1] + 40:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    snippet = "\n...\n".join(task[s:e].strip() for s, e in merged)
    if len(snippet) > limit:
        snippet = snippet[: limit - 3].rstrip() + "..."
    return snippet or task[:limit]


def _prior_handoff_summaries(
    state: TacoGraphState, *, exclude_to: str | None = None, limit: int = 3
) -> list[str]:
    """The most recent handoff summaries first; the window is newest-to-oldest."""
    handoffs = state.get("agent_handoffs", [])
    picked: list[str] = []
    for handoff in reversed(handoffs[-12:]):
        if exclude_to and handoff.get("to_agent") == exclude_to:
            continue
        summary = str(handoff.get("summary") or handoff.get("result") or "").strip()
        if not summary:
            continue
        picked.append(summary[:200])
        if len(picked) >= limit:
            break
    # handoff_session_snapshot 承接上一个 session；只在还有空位时用最新的几条补足
    snapshot = str(state.get("handoff_session_snapshot", "") or "").strip()
    if snapshot and len(picked) < limit:
        try:
            parsed = json.loads(snapshot)
        except (json.JSONDecodeError, TypeError):
            parsed = None
        if isinstance(parsed, list):
            for item in reversed(parsed):
                summary = str(item.get("summary", "")).strip()
                if not summary:
                    continue
                picked.append(summary[:200])
                if len(picked) >= limit:
                    break
    return picked


def _relevant_todos(state: TacoGraphState, instruction: str) -> list[dict[str, Any]]:
    todos = list(state.get("todos", []))
    if not todos:
        return []
    focus = [f.lower() for f in _extract_focus(instruction)]
    if not focus:
        return todos[:6]
    matched = []
    for todo in todos:
        content = str(todo.get("content", "")).lower()
        if any(kw in content for kw in focus) or todo.get("status") in {"in_progress", "blocked"}:
            matched.append(todo)
    return matched[:6] or todos[:6]


def _coordination_scope(state: TacoGraphState) -> dict[str, Any]:
    """Trimmed contract/plan/step artifacts so a specialist acts on the current revision."""
    scope: dict[str, Any] = {}
    contract = state.get("task_contract")
    contract_body = artifact_payload(contract)
    if contract_body:
        scope["task_contract"] = {
            "version": (contract or {}).get("version"),
            "objective": str(contract_body.get("objective", ""))[:400],
            "acceptance_criteria": [
                str(item)[:200] for item in contract_body.get("acceptance_criteria", [])
            ][:6],
            "verification_commands": [
                str(item) for item in contract_body.get("verification_commands", [])
            ][:4],
        }
    plan = state.get("plan_artifact")
    plan_body = artifact_payload(plan)
    if plan_body:
        scope["plan"] = {
            "version": (plan or {}).get("version"),
            "summary": str(plan_body.get("summary", ""))[:400],
            "steps": [
                {
                    "id": str(step.get("id", ""))[:60],
                    "content": str(step.get("content", ""))[:200],
                    "status": str(step.get("status", "")),
                }
                for step in plan_body.get("steps", [])[:8]
            ],
        }
    step = state.get("current_step")
    step_body = artifact_payload(step)
    if step_body:
        scope["current_step"] = {
            "version": (step or {}).get("version"),
            "agent": str(step_body.get("agent", "")),
            "status": str(step_body.get("status", "")),
            "changed_files": [
                str(item)[:200] for item in step_body.get("changed_files", [])
            ][:8],
        }
    return scope


def build_search_scope(state: TacoGraphState, instruction: str) -> HandoffScope:
    focus = _extract_focus(instruction)
    scope: HandoffScope = {
        "task_subset": _task_subset(state, focus),
        "focus": focus,
        "todos_relevant": _relevant_todos(state, instruction),
        "research_notes": str(state.get("research_notes", ""))[:2000],
        "sources": [
            {"title": str(s.get("title", "")), "url": str(s.get("url", ""))}
            for s in state.get("sources", [])[-6:]
        ],
        "prior_handoff_summaries": _prior_handoff_summaries(state, exclude_to="searchAgent"),
        "last_error": str(state.get("last_error", ""))[:800],
        "acceptance_criteria": [str(c) for c in state.get("acceptance_criteria", [])[:3]],
    }
    scope.update(_coordination_scope(state))
    return scope


def build_code_scope(state: TacoGraphState, instruction: str) -> HandoffScope:
    focus = _extract_focus(instruction)
    acceptance_criteria = [str(c) for c in state.get("acceptance_criteria", [])]
    verification_commands = [str(c) for c in state.get("verification_commands", [])]
    verification_feedback = dict(state.get("verification_feedback", {}) or {})
    from tacoagent.core.runtime import current_runtime, require_runtime

    patch = (
        inspect_workspace_patch(require_runtime(state).workspace)
        if current_runtime() or state.get("runtime")
        else {}
    )
    changed = patch.get("production_files_changed")
    changed_list = [str(f) for f in changed] if isinstance(changed, list) else []
    workspace_paths = list(dict.fromkeys(changed_list[:8] + focus))
    scope: HandoffScope = {
        "task_subset": _task_subset(state, focus),
        "focus": focus,
        "todos_relevant": _relevant_todos(state, instruction),
        "acceptance_criteria": acceptance_criteria,
        "verification_commands": verification_commands,
        "verification_feedback": verification_feedback,
        "research_notes": (
            str(state.get("research_notes", ""))[:1000]
            if focus and any(kw in str(state.get("research_notes", "")).lower() for kw in focus)
            else ""
        ),
        "prior_handoff_summaries": _prior_handoff_summaries(state, exclude_to="codeAgent"),
        "last_error": str(state.get("last_error", ""))[:1200],
        "workspace_paths": workspace_paths,
    }
    scope.update(_coordination_scope(state))
    return scope


def classify_specialist_result(result: dict[str, Any]) -> str:
    if not isinstance(result, dict):
        return "failed"
    if result.get("timed_out") or result.get("status") == "timed_out":
        return "blocked"
    if not result.get("ok"):
        error = str(result.get("error") or "")
        if "approval" in error.lower() or "blocked" in error.lower():
            return "blocked"
        return "failed"
    blockers = list(result.get("blockers", []) or [])
    if blockers:
        return "partial"
    return "success"


def extract_deliverables(result: dict[str, Any], agent_name: str) -> HandoffDeliverable:
    deliverables: HandoffDeliverable = {}
    if agent_name == "codeAgent":
        patch = result.get("patch_status", {}) if isinstance(result.get("patch_status"), dict) else {}
        changed = patch.get("production_files_changed")
        if isinstance(changed, list) and changed:
            deliverables["files_changed"] = list(changed)
    tests_run: list[dict[str, Any]] = []
    verification = result.get("actor_verification_results") if agent_name == "codeAgent" else None
    if isinstance(verification, list):
        for item in verification:
            if not isinstance(item, dict):
                continue
            tests_run.append({
                "command": str(item.get("command", "")),
                "status": str(item.get("status", "")),
            })
    if tests_run:
        deliverables["tests_run"] = tests_run
    summary = str(result.get("summary") or "")
    if summary:
        deliverables["notes"] = summary[:300]
    blockers = list(result.get("blockers", []) or [])
    if blockers:
        deliverables["blockers"] = [str(b) for b in blockers][:5]
    return deliverables
