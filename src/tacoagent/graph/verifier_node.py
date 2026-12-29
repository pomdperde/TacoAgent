from __future__ import annotations

import json
from copy import deepcopy
from time import monotonic
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from tacoagent.core.model import create_model
from tacoagent.core.provider import ProviderClient
from tacoagent.core.runtime import require_runtime
from tacoagent.graph.coordination import (
    artifact_payload,
    assess_failure,
    build_verdict_artifact,
    retry_decision,
    update_escalation,
)
from tacoagent.graph.node_utils import json_object, model_usage_event, stream_writer
from tacoagent.graph.routing import verifier_route
from tacoagent.graph.run_budget import RunBudget
from tacoagent.graph.state import TacoGraphState
from tacoagent.graph.patch_status import inspect_workspace_patch
from tacoagent.graph.verification_env import (
    classify_verification as _verification_status,
    run_docker_commands as _run_docker_commands,
    run_verification_commands as _run_verification_commands,
)
from tacoagent.graph.verification_feedback import (
    build_verification_feedback,
    concise_command_evidence,
)
from tacoagent.memory import MemoryService
from tacoagent.prompt.graph_prompt import VERIFIER_PROMPT


def _required_failure_evidence(
    results: list[dict[str, Any]],
    required_commands: list[str],
    *,
    limit: int = 700,
) -> str:
    """Collect the concrete failure lines for the required target tests.

    Only ``"tests still fail"`` without the actual exception leaves the next
    attempt guessing; an ``ImportError`` or assertion diff is directly
    actionable, so it must travel with the retry instruction.
    """
    blocks: list[str] = []
    for result in results:
        if result.get("status") == "passed":
            continue
        command = str(result.get("command", ""))
        if not any(required in command for required in required_commands):
            continue
        evidence = concise_command_evidence(result, limit=350)
        if evidence:
            blocks.append(evidence)
    if not blocks:
        return ""
    return "\n".join(blocks)[-limit:]


def verifier_node(state: TacoGraphState) -> dict[str, Any]:
    writer = stream_writer()
    writer({"type": "coordination_phase", "node": "verifier", "phase": "verifying"})
    memory = MemoryService.from_state(state).emit(writer, node="verifier")
    budget = RunBudget.from_state(state)
    soft_budget, remaining_run = budget.verifier_soft_budget()
    # Verification only spends what the actor left behind; a retry never
    # extends the instance deadline. The decision is logged, not implied.
    deadline = budget.run_deadline or (monotonic() + remaining_run)
    writer({"type": "verifier_budget", "node": "verifier",
            "soft_budget_seconds": round(soft_budget, 3),
            "remaining_run_seconds": round(remaining_run, 3),
            "deadline_extended": False,
            "extension_policy": "reuse_actor_remainder"})
    command_results = _run_verification_commands(state, deadline=deadline)
    required_commands = [
        str(command).strip()
        for command in state.get("target_test_commands", [])
        if str(command).strip()
    ]

    def _executed(command: str) -> list[dict[str, Any]]:
        # Docker 路径会把多条命令合并成一段脚本，因此用包含关系匹配。
        return [item for item in command_results if command in str(item.get("command", ""))]

    missing_required = [command for command in required_commands if not _executed(command)]
    required_results = [item for command in required_commands for item in _executed(command)]
    required_passed = bool(required_commands) and not missing_required and all(
        item.get("status") == "passed" for item in required_results
    )
    preliminary_feedback = build_verification_feedback(command_results)
    # Context isolation: the verifier judges the contract, the plan, and the
    # actual workspace — never the implementer's own account of its work.
    verifier_input = {
        "task": state.get("task", ""),
        "task_contract": artifact_payload(state.get("task_contract")),
        "plan": artifact_payload(state.get("plan_artifact")),
        "plan_summary": state.get("plan_summary", ""),
        "acceptance_criteria": state.get("acceptance_criteria", []),
        "verification_commands": state.get("verification_commands", []),
        "target_test_commands": required_commands,
        "verification_results": preliminary_feedback,
        "patch_status": inspect_workspace_patch(require_runtime(state).workspace),
        "layered_memory": memory,
    }
    review: dict[str, Any] = {}
    command_statuses = {item["status"] for item in command_results}
    commands_failed = "failed" in command_statuses
    commands_blocked = bool(command_statuses & {"blocked", "timed_out"})
    # Failed or unavailable command evidence is already conclusive. Asking a
    # model to rediscover that conclusion only burns the correction budget.
    should_review = not commands_failed and not commands_blocked and not missing_required
    remaining = max(0, int(deadline - monotonic()))
    if should_review and remaining > 0:
        provider_started = monotonic()
        try:
            response = ProviderClient(
                request_timeout=60,
                deadline=deadline,
                stream_usage=False,
                max_retries=0,
                factory=create_model,
            ).invoke([
                SystemMessage(content=VERIFIER_PROMPT),
                HumanMessage(content=json.dumps(verifier_input, ensure_ascii=False)),
            ])
        except Exception as exc:
            writer({"type": "provider_wait", "node": "verifier",
                    "seconds": round(monotonic() - provider_started, 3),
                    "status": "error", "error": f"{type(exc).__name__}: {exc}"})
        else:
            writer({"type": "provider_wait", "node": "verifier",
                    "seconds": round(monotonic() - provider_started, 3), "status": "ok"})
            writer(model_usage_event(response, node="verifier"))
            review = json_object(response.content)
    patch_status = inspect_workspace_patch(require_runtime(state).workspace)
    model_passed = review.get("passed") is True
    commands_conclusive = not command_results or "passed" in command_statuses
    patch_required = bool(state.get("require_production_patch", False))
    patch_passed = (not patch_required) or bool(patch_status.get("production_files_changed"))
    review_available = bool(review)
    if required_commands:
        # 有官方目标测试时，它是唯一权威判据；模型审查只用于生成反馈，
        # 不能再把未执行或失败的目标测试“审”成通过。
        passed = required_passed and patch_passed
    else:
        passed = model_passed and not commands_failed and not commands_blocked and commands_conclusive and patch_passed
    reason = str(review.get("reason", "Verifier returned no valid assessment"))
    if commands_failed:
        reason = "One or more verification commands ran and failed"
    elif commands_blocked:
        reason = "Verification is blocked by the local environment or command timeout"
    if missing_required:
        reason = "Target FAIL_TO_PASS tests were not executed"
    elif required_commands and not required_passed:
        reason = "Target FAIL_TO_PASS tests failed"
    if patch_required and not patch_passed:
        reason = "No meaningful implementation change was produced"
    todos = deepcopy(state.get("todos", []))
    if passed:
        for todo in todos:
            if todo.get("status") != "blocked":
                todo["status"] = "completed"
    last_error = "" if passed else str(review.get("recommended_next_instruction") or reason)
    if patch_required and not patch_passed:
        last_error = "Create a focused implementation edit that resolves the issue; the current change is empty or contains only supporting artifacts."
    if required_commands and not required_passed:
        parts = ["The required target tests must run and pass before finishing."]
        parts.append("They were not executed." if missing_required else "They still fail.")
        if not missing_required:
            evidence = _required_failure_evidence(command_results, required_commands)
            if evidence:
                # 失败断言必须随重试指令一起回去，否则下一轮只知道“还没过”。
                parts.append("Observed failure:\n" + evidence)
        parts.append("Reproduce and fix them with: " + " ; ".join(required_commands))
        last_error = "\n".join(parts)
    checks = list(review.get("checks", []))
    feedback = build_verification_feedback(
        command_results,
        checks,
        recommended_instruction=last_error,
    )
    if passed:
        verification_status = "passed"
    elif "timed_out" in command_statuses:
        verification_status = "timed_out"
    elif "blocked" in command_statuses:
        verification_status = "blocked"
    elif commands_failed:
        verification_status = "failed"
    elif required_commands and not required_passed:
        # 目标测试缺失或失败都应回到 actor，而不是当成“无法验证”直接收尾。
        verification_status = "failed"
    elif not review_available:
        verification_status = "not_verified"
    else:
        verification_status = "failed"
    attempts = int(state.get("attempts", 0)) + 1
    assessment = (
        {}
        if passed
        else assess_failure(
            verification_status=verification_status,
            results=command_results,
            required_commands=required_commands,
            missing_required=missing_required,
            required_passed=required_passed,
            patch_changed=bool(patch_status.get("production_files_changed")),
        )
    )
    failure_class = str(assessment.get("failure_class", "") or "")
    repeats, escalation = update_escalation(state, str(assessment.get("signature", "") or ""))
    decision = retry_decision(
        passed=passed,
        failure_class=failure_class,
        repeats=repeats,
        escalation_level=escalation,
        attempts=attempts,
        max_attempts=int(state.get("max_attempts", 3) or 3),
    )
    verdict = build_verdict_artifact(
        state.get("verdict") if isinstance(state.get("verdict"), dict) else None,
        passed=passed,
        failure_class=failure_class,
        reason=reason,
        evidence=str(assessment.get("evidence", "") or ""),
    )
    writer({
        "type": "coordination_verdict",
        "node": "verifier",
        "passed": passed,
        "failure_class": failure_class,
        "repeats": repeats,
        "escalation_level": escalation,
        "next_action": decision.get("action", ""),
        "verdict_version": verdict.get("version"),
        "verdict_hash": verdict.get("hash"),
    })
    return {
        "passed": passed,
        "attempts": attempts,
        "verification_results": command_results,
        "verification_checks": checks,
        "verifier_summary": reason,
        "verification_status": verification_status,
        "verification_feedback": feedback,
        "last_error": last_error,
        "todos": todos,
        "patch_status": patch_status,
        # Structured verdict + failure routing consumed by the coordinator.
        "verdict": verdict,
        "failure_class": failure_class,
        "failure_signature": str(assessment.get("signature", "") or ""),
        "failure_repeats": repeats,
        "escalation_level": escalation,
        "retry_decision": decision,
        "coordination_phase": "done" if passed else (
            "implementing" if decision.get("should_retry") else "stopped"
        ),
    }
