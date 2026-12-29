"""Structured coordination for the multi-agent profile.

Agents hand each other artifacts instead of prose: a task contract, a plan, the
current step's result, and a verification verdict. Every artifact carries a
version and a content hash, so a downstream agent can tell whether it is acting
on the current revision instead of a stale summary.

The same module owns the two decisions that used to be implicit:

* the evidence gate — only a verifier verdict can move the run to ``done``;
* failure routing — a failure is classified as ``environment``, ``plan``,
  ``implementation``, or ``criteria``, and an identical failure repeated twice
  escalates instead of being retried blindly.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from tacoagent.graph.verification_feedback import concise_command_evidence

PHASES = ("planning", "implementing", "verifying", "done", "stopped")
FAILURE_CLASSES = ("environment", "plan", "implementation", "criteria")
# The same failure twice means the previous strategy did not work; the next
# attempt must change strategy, not repeat the instruction.
MAX_IDENTICAL_FAILURES = 2
# Escalation stops the run and reports to the user instead of burning attempts.
MAX_ESCALATION_LEVEL = 2
DEFAULT_STEP_BUDGET = {"max_specialist_calls": 6, "max_step_seconds": 180}
EVIDENCE_LIMIT = 700

_WHITESPACE = re.compile(r"\s+")


def _digest(value: Any) -> str:
    canonical = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha1(canonical.encode("utf-8")).hexdigest()[:12]


def _normalize(text: str) -> str:
    return _WHITESPACE.sub(" ", str(text)).strip().lower()


def build_artifact(
    previous: dict[str, Any] | None, kind: str, payload: dict[str, Any]
) -> dict[str, Any]:
    """Publish the next revision of ``kind`` with a version and content hash."""
    version = int((previous or {}).get("version", 0) or 0) + 1
    return {
        "kind": kind,
        "version": version,
        "hash": _digest({"kind": kind, "version": version, "payload": payload}),
        "payload": payload,
    }


def artifact_payload(artifact: Any) -> dict[str, Any]:
    """Read one artifact body, tolerating an absent or malformed value."""
    if not isinstance(artifact, dict):
        return {}
    payload = artifact.get("payload")
    return dict(payload) if isinstance(payload, dict) else {}


def build_task_contract(
    previous: dict[str, Any] | None,
    *,
    objective: str,
    acceptance_criteria: list[str],
    verification_commands: list[str],
) -> dict[str, Any]:
    return build_artifact(
        previous,
        "task_contract",
        {
            "objective": str(objective or "")[:600],
            "acceptance_criteria": [str(item) for item in acceptance_criteria][:10],
            "verification_commands": [str(item) for item in verification_commands][:6],
        },
    )


def build_plan_artifact(
    previous: dict[str, Any] | None,
    *,
    plan_summary: str,
    todos: list[dict[str, Any]],
) -> dict[str, Any]:
    return build_artifact(
        previous,
        "plan",
        {
            "summary": str(plan_summary or "")[:600],
            "steps": [
                {
                    "id": str(todo.get("id", "")),
                    "content": str(todo.get("content", ""))[:200],
                    "status": str(todo.get("status", "pending")),
                }
                for todo in todos[:12]
            ],
        },
    )


def build_step_artifact(
    previous: dict[str, Any] | None,
    *,
    agent: str,
    instruction: str,
    status: str,
    changed_files: list[str],
) -> dict[str, Any]:
    return build_artifact(
        previous,
        "current_step",
        {
            "agent": agent,
            "instruction": str(instruction or "")[:400],
            "status": status,
            "changed_files": [str(item) for item in changed_files][:10],
        },
    )


def build_verdict_artifact(
    previous: dict[str, Any] | None,
    *,
    passed: bool,
    failure_class: str,
    reason: str,
    evidence: str,
) -> dict[str, Any]:
    return build_artifact(
        previous,
        "verdict",
        {
            "passed": bool(passed),
            "failure_class": failure_class,
            "reason": str(reason or "")[:300],
            "evidence": str(evidence or "")[:EVIDENCE_LIMIT],
        },
    )


def step_budget(state: dict[str, Any]) -> dict[str, int]:
    """Per-step caps: how much one supervisor pass may spend on specialists."""
    configured = state.get("step_budget") if isinstance(state.get("step_budget"), dict) else {}
    budget: dict[str, int] = {}
    for key, default in DEFAULT_STEP_BUDGET.items():
        try:
            budget[key] = max(1, int(configured.get(key, default)))
        except (TypeError, ValueError):
            budget[key] = default
    return budget


def failure_evidence(results: list[dict[str, Any]], *, limit: int = EVIDENCE_LIMIT) -> str:
    """Collect the actionable lines from failing commands, without full logs."""
    blocks: list[str] = []
    for result in results:
        if result.get("status") == "passed":
            continue
        evidence = concise_command_evidence(result, limit=280)
        if not evidence:
            continue
        command = str(result.get("command", "")).strip()
        blocks.append(f"$ {command}\n{evidence}" if command else evidence)
    return "\n".join(blocks)[-limit:]


def assess_failure(
    *,
    verification_status: str,
    results: list[dict[str, Any]],
    required_commands: list[str],
    missing_required: bool,
    required_passed: bool,
    patch_changed: bool,
) -> dict[str, Any]:
    """Classify a failed verification into the class that owns the fix.

    ``environment`` failures are not the implementer's fault and are never
    retried; ``plan`` means no usable change exists yet; ``implementation``
    means the approach is right but the edit is wrong; ``criteria`` means the
    run cannot observe success from the evidence it has.
    """
    statuses = {str(item.get("status", "")) for item in results}
    categories = {str(item.get("category", "")) for item in results}
    evidence = failure_evidence(results)
    environment = verification_status in {"blocked", "timed_out"} or bool(
        statuses & {"blocked", "timed_out"}
        or categories & {"environment_unavailable", "command_timeout"}
    )
    if environment:
        failure_class = "environment"
    elif required_commands and (missing_required or not required_passed):
        failure_class = "implementation" if patch_changed else "plan"
    elif "failed" in statuses:
        failure_class = "implementation" if patch_changed else "plan"
    else:
        failure_class = "criteria"
    failing = sorted(
        f"{item.get('command', '')}|{item.get('status', '')}"
        for item in results
        if item.get("status") != "passed"
    )[:6]
    signature = _digest({
        "class": failure_class,
        "commands": failing,
        "evidence": _normalize(evidence),
    })
    return {
        "failure_class": failure_class,
        "signature": signature,
        "evidence": evidence,
    }


def update_escalation(
    state: dict[str, Any], signature: str
) -> tuple[int, int]:
    """Return ``(repeats, escalation_level)`` for the current failure signature."""
    previous = str(state.get("failure_signature", "") or "")
    repeats = int(state.get("failure_repeats", 0) or 0)
    escalation = int(state.get("escalation_level", 0) or 0)
    if not signature:
        return 0, 0
    if signature == previous:
        repeats += 1
    else:
        repeats = 1
    if repeats >= MAX_IDENTICAL_FAILURES:
        escalation += 1
    return repeats, escalation


def retry_decision(
    *,
    passed: bool,
    failure_class: str,
    repeats: int,
    escalation_level: int,
    attempts: int,
    max_attempts: int,
) -> dict[str, Any]:
    """Decide whether another attempt has new information to act on."""
    if passed:
        return {"should_retry": False, "action": "final", "reason": "verified"}
    if failure_class == "environment":
        return {
            "should_retry": False,
            "action": "report_environment",
            "reason": "verification environment is unavailable; retrying cannot change it",
        }
    if attempts >= max_attempts:
        return {
            "should_retry": False,
            "action": "attempt_budget_exhausted",
            "reason": f"attempt budget of {max_attempts} is exhausted",
        }
    if escalation_level >= MAX_ESCALATION_LEVEL:
        return {
            "should_retry": False,
            "action": "escalate_to_user",
            "reason": "the same failure repeated after a strategy change",
        }
    if failure_class == "criteria" and repeats >= MAX_IDENTICAL_FAILURES:
        return {
            "should_retry": False,
            "action": "criteria_unclear",
            "reason": "success cannot be observed from the available evidence",
        }
    return {
        "should_retry": True,
        "action": "supervisor_retry",
        "reason": f"{failure_class} failure needs a focused correction",
        "strategy": "switch" if escalation_level else "refine",
    }


def escalation_note(
    *,
    failure_class: str,
    repeats: int,
    escalation_level: int,
    evidence: str,
) -> str:
    """The only failure context a replanning supervisor receives."""
    if not failure_class:
        return ""
    lines = [
        f"Failure class: {failure_class}",
        f"Identical failures so far: {repeats}",
        f"Strategy changes so far: {escalation_level}",
    ]
    if escalation_level:
        lines.append(
            "Do not repeat the previous instruction. Change the approach: narrow the "
            "step, pick a different file or module, or gather the missing evidence first."
        )
    if failure_class == "environment":
        lines.append("The environment blocks verification. Report the blocker; do not retry.")
    if failure_class == "criteria":
        lines.append(
            "Acceptance cannot be observed from current evidence. Either produce "
            "observable evidence or state what is unverifiable."
        )
    if evidence:
        lines.append("Evidence:\n" + evidence)
    return "\n".join(lines)
