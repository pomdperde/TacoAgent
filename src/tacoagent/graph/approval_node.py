"""Approval as a graph node instead of a blocking callback.

A blocking callback cannot survive a suspended run, and calling ``interrupt``
inside the actor would replay the whole tool loop when the run resumes. This
node pauses *before* the actor instead. It publishes two channels:

* ``risky_commands`` — what the plan proposes (shown to the user);
* ``approved_commands`` — the exact plan commands the user approved.

The tools consume the second channel. ``interrupt`` mode therefore never pauses
again, and a risky command the plan did not cover is **denied** rather than
silently auto-approved.
"""

from __future__ import annotations

from typing import Any

from tacoagent.core.approval import ApprovalDecision, classify_command_risk, normalize_command
from tacoagent.core.runtime import require_runtime
from tacoagent.graph.node_utils import stream_writer
from tacoagent.graph.state import TacoGraphState

INTERRUPT_KIND = "risky_commands"
DECISION_FIELD = "approval_decision"


def _risky_commands(state: TacoGraphState) -> list[dict[str, str]]:
    risky: list[dict[str, str]] = []
    for command in state.get("verification_commands", []) or []:
        text = str(command).strip()
        reason = classify_command_risk(text)
        if reason:
            risky.append({"command": text, "risk_reason": reason})
    return risky


def _decision(answer: Any) -> ApprovalDecision:
    """Accept the resume payload a UI is most likely to send."""
    if isinstance(answer, ApprovalDecision):
        return answer
    if isinstance(answer, dict):
        return ApprovalDecision(bool(answer.get("approved")), str(answer.get("reason", "")))
    if isinstance(answer, bool):
        return ApprovalDecision(answer, "")
    return ApprovalDecision(False, "The approval answer was not understood")


def _approved_commands(risky: list[dict[str, str]], answer: Any, decision: ApprovalDecision) -> list[str]:
    """Resolve the runtime gate to the commands the user actually approved."""
    plan = [item["command"] for item in risky]
    if not decision.approved:
        return []
    if isinstance(answer, dict) and isinstance(answer.get("approved_commands"), list):
        planned = {normalize_command(command) for command in plan}
        selected = [
            str(command).strip()
            for command in answer["approved_commands"]
            if normalize_command(str(command)) in planned
        ]
        return selected
    return plan


def _payload(
    approved: bool, reason: str, risky: list[dict[str, str]], approved_commands: list[str]
) -> dict[str, Any]:
    return {
        DECISION_FIELD: {
            "approved": approved,
            "reason": reason,
            "risky_commands": risky,
            "approved_commands": approved_commands,
        }
    }


def approval_node(state: TacoGraphState) -> dict[str, Any]:
    """Pause once for risky plan commands and publish the runtime gate."""
    if require_runtime(state).approval_mode != "interrupt":
        return {}
    risky = _risky_commands(state)
    if not risky:
        # Approving the empty plan must not become a blank cheque for runtime
        # commands the user never saw; the scope stays empty and gates them out.
        return _payload(True, "The plan contains no risky command", [], [])
    from langgraph.types import interrupt

    answer = interrupt({"kind": INTERRUPT_KIND, "risky_commands": risky})
    decision = _decision(answer)
    approved_commands = _approved_commands(risky, answer, decision)
    stream_writer()(
        {
            "type": "approval_decision",
            "node": "approval",
            "approved": decision.approved,
            "reason": decision.reason,
            "risky_commands": risky,
            "approved_commands": approved_commands,
        }
    )
    return _payload(decision.approved, decision.reason, risky, approved_commands)
