from __future__ import annotations

import json
import re
from copy import deepcopy
from time import monotonic, sleep
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from tacoagent.core.model import create_model
from tacoagent.core.provider import ProviderClient, is_timeout_error
from tacoagent.core.runtime import require_runtime
from tacoagent.graph.actor_budget import (
    _bound_tool_args,
    _dynamic_actor_window,
    _extend_soft_deadline,
    _provider_call_timeout,
)
from tacoagent.graph.exploration import DISCOVERY, ExplorationGuard
from tacoagent.graph.actor_context import ACTOR_CONTEXT_TOKEN_LIMIT, compact_actor_messages
from tacoagent.graph.actor_exit import ActorExitReason
from tacoagent.graph.actor_policy import (
    EDIT_TOOLS,
    POLICY_REPROMPT_THRESHOLD,
    _response_stop_reason,
    _tool_calls_are_truncated,
    _tool_policy_rejection,
)
from tacoagent.graph.actor_progress import ProgressDetector
from tacoagent.graph.node_utils import (
    build_todo_update_tool, build_tools, invoke_tool, model_usage_event,
    stream_model, stream_writer,
)
from tacoagent.graph.patch_status import inspect_workspace_patch
from tacoagent.graph.run_budget import RunBudget
from tacoagent.graph.tool_result_context import (
    compact_text as _compact_text,
    prompt_tool_result,
)
from tacoagent.graph.verification_env import DockerCommandRunner
from tacoagent.graph.state import TacoGraphState
from tacoagent.memory import MemoryService
from tacoagent.prompt.graph_prompt import ACTOR_PROMPT, LOOP_POLICY_PROMPT

# pytest / unittest failure headlines, used to tell *which* tests still fail.
_FAILURE_LINE = re.compile(r"^(?:FAILED|ERROR)\b.*|^E\s+\w*(?:Error|Exception)\b.*", re.MULTILINE)


def _failure_signatures(results: list[dict[str, Any]]) -> frozenset[str]:
    """Identify failing tests so a shrinking failure set counts as progress."""
    signatures: set[str] = set()
    for item in results:
        if str(item.get("status")) == "passed":
            continue
        command = str(item.get("command", ""))
        text = f"{item.get('stdout', '')}\n{item.get('stderr', '')}"
        for match in _FAILURE_LINE.finditer(text):
            signatures.add(f"{command}::{match.group(0).strip()[:160]}")
    return frozenset(signatures)


def _verification_succeeded(result: Any, *, has_production_patch: bool) -> bool:
    return (
        isinstance(result, dict)
        and bool(result.get("ok", False))
        and has_production_patch
    )


def _compact_payload(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "task": _compact_text(payload.get("task", ""), 6_000),
        "plan_summary": _compact_text(payload.get("plan_summary", ""), 2_000),
        "todos": payload.get("todos", []),
        "acceptance_criteria": payload.get("acceptance_criteria", []),
        "verification_commands": payload.get("verification_commands", []),
        "verification_feedback": payload.get("verification_feedback", {}),
    }


def _initial_context(payload: dict[str, Any]) -> list[Any]:
    return [
        SystemMessage(content=ACTOR_PROMPT),
        HumanMessage(content=json.dumps(_compact_payload(payload), ensure_ascii=False, default=str)),
        HumanMessage(content=LOOP_POLICY_PROMPT),
    ]


def _compact_reprompt_messages(payload: dict[str, Any], reason: str) -> list[Any]:
    """Reset to bounded task facts after repeated policy blocks."""
    return [
        SystemMessage(content=ACTOR_PROMPT),
        HumanMessage(content=json.dumps(_compact_payload(payload), ensure_ascii=False, default=str)),
        HumanMessage(content=f"{reason}\n\n{LOOP_POLICY_PROMPT}"),
    ]


def _prompt_tool_result(result: Any, *, workspace: Any, tool_name: str) -> dict[str, Any] | Any:
    """Alias kept for callers that import the actor's helper directly."""
    return prompt_tool_result(result, workspace=workspace, tool_name=tool_name)


def _verification_result_from_tool(
    name: str, result: Any, args: dict[str, Any]
) -> dict[str, Any] | None:
    """Normalize a command/test result for verifier reuse."""
    if name not in {"command_run", "test_runner"}:
        return None
    item = result if isinstance(result, dict) else {}
    if item.get("status") in {"passed", "failed", "timed_out", "blocked"}:
        status = str(item["status"])
    elif item.get("timed_out"):
        status = "timed_out"
    elif item.get("approval_denied") or (
        item.get("ok") is False and item.get("exit_code") is None
    ):
        status = "blocked"
    elif item.get("ok"):
        status = "passed"
    else:
        status = "failed"
    if name == "test_runner":
        evidence = item.get("evidence") or []
        stdout = "\n".join(str(line) for line in evidence) if isinstance(evidence, list) else ""
        stderr = str(item.get("error_summary") or item.get("error") or "")
    else:
        stdout = str(item.get("stdout", ""))
        stderr = str(item.get("stderr", item.get("error", "")))
    category = {
        "passed": "command_passed",
        "timed_out": "command_timeout",
        "blocked": "environment_unavailable",
    }.get(status, "command_failed")
    return {
        "command": str(item.get("command", args.get("command", ""))),
        "ok": bool(item.get("ok", False)),
        "status": status,
        "category": category,
        "exit_code": item.get("exit_code"),
        "stdout": stdout,
        "stderr": stderr,
    }


def _take_steer(state: TacoGraphState) -> str | None:
    channel = state.get("user_channel")
    if channel is None:
        return None
    try:
        text = channel.try_get()
    except Exception:
        return None
    text = (text or "").strip()
    if text.startswith("/"):
        return None
    return text or None


def actor_node(state: TacoGraphState) -> dict[str, Any]:
    writer = stream_writer()
    runtime = require_runtime(state)
    memory = MemoryService.from_state(state).emit(writer, node="actor")
    todos = deepcopy(state.get("todos", []))
    tools = build_tools(state) + [build_todo_update_tool(todos)]
    by_name = {tool.name: tool for tool in tools}
    # SWE-bench 场景下本地仓库往往未构建扩展，命令必须放进官方镜像执行，
    # 否则 actor 只能拿到 ModuleNotFoundError 之类的无效反馈。
    docker_runner = DockerCommandRunner.from_state(state)
    payload = {
        "task": state.get("task", ""),
        "plan_summary": state.get("plan_summary", ""),
        "todos": todos,
        "acceptance_criteria": state.get("acceptance_criteria", []),
        "verification_commands": state.get("verification_commands", []),
        "verification_feedback": state.get("verification_feedback", {}),
        "layered_memory": memory,
    }
    messages: list[Any] = _initial_context(payload)
    emitted: list[Any] = []
    actor_verification_results: list[dict[str, Any]] = []
    summary = ""
    actor_started = monotonic()
    budget = RunBudget.from_state(state)
    deadline = budget.run_deadline
    soft_budget, maximum_window = _dynamic_actor_window(
        run_remaining=budget.remaining(actor_started),
        preferred_budget=max(5.0, budget.actor_soft_budget_seconds),
        verifier_reserve=max(0.0, budget.verifier_reserve_seconds),
    )
    soft_deadline = actor_started + soft_budget
    maximum_deadline = deadline if deadline else actor_started + maximum_window
    token_budget = budget.actor_token_budget
    max_turns = budget.actor_max_turns
    provider_timeout = max(1.0, float(state.get("actor_provider_timeout_seconds", 60)))
    provider = ProviderClient(
        request_timeout=provider_timeout,
        deadline=maximum_deadline,
        stream_usage=True,
        max_retries=1,
        factory=create_model,
    )
    guard = ExplorationGuard() if state.get("require_production_patch") else None
    tokens_used = 0
    turn_count = 0
    progress = ProgressDetector(no_progress_turn_limit=budget.no_progress_turn_limit)
    progress_extensions = 0
    provider_timeout_retries = 0
    consecutive_policy_blocks = 0
    use_compact_reprompt = False
    exit_reason = ActorExitReason.NATURAL_COMPLETION
    steer_notes: list[str] = []
    plan_superseded = False

    writer({
        "type": "actor_loop_start", "node": "actor",
        "soft_time_budget_seconds": round(soft_budget, 3),
        "instance_remaining_seconds": round(maximum_window, 3),
        "token_budget": token_budget,
        "max_turns": max_turns,
        "provider_timeout_seconds": provider_timeout,
    })

    for turn_index in range(max_turns):
        steer = _take_steer(state)
        if steer:
            writer({"type": "user_steer", "node": "actor", "content": steer})
            note = HumanMessage(content=(
                "[User steer — new requirement, supersedes the current plan]\n"
                f"{steer}"
            ))
            messages.append(note)
            emitted.append(note)
            steer_notes.append(steer)
            plan_superseded = True
            exit_reason = ActorExitReason.USER_STEER
            break

        now = monotonic()
        if now >= maximum_deadline:
            exit_reason = ActorExitReason.INSTANCE_TIME_BUDGET
            writer({"type": "actor_budget_exhausted", "node": "actor",
                    "budget_type": "instance_time",
                    "elapsed_seconds": round(now - actor_started, 3)})
            break
        if tokens_used >= token_budget:
            exit_reason = ActorExitReason.TOKEN_BUDGET
            writer({"type": "actor_budget_exhausted", "node": "actor",
                    "budget_type": "tokens", "tokens_used": tokens_used,
                    "token_budget": token_budget})
            break
        if now >= soft_deadline and not progress.has_productive_progress:
            exit_reason = ActorExitReason.SOFT_BUDGET_WITHOUT_PROGRESS
            writer({"type": "actor_soft_budget_reached", "node": "actor",
                    "elapsed_seconds": round(now - actor_started, 3),
                    "no_progress_turns": progress.no_progress_turns,
                    "productive_progress": False})
            break

        if use_compact_reprompt:
            messages = _compact_reprompt_messages(
                payload, "Recovery after repeated hard-policy blocks."
            )
            use_compact_reprompt = False

        turn_count = turn_index + 1
        writer({"type": "actor_turn_start", "node": "actor", "turn": turn_count})
        run_remaining = max(0.0, deadline - now) if deadline else None
        call_timeout = _provider_call_timeout(
            configured=provider_timeout,
            phase_remaining=max(1.0, maximum_deadline - now),
            actor_remaining=max(1.0, maximum_deadline - now),
            run_remaining=run_remaining,
        )
        active_tools = tools
        if guard and guard.reserved:
            active_tools = [tool for tool in tools if tool.name not in DISCOVERY]
        agent = provider.build(tools=active_tools)
        provider_started = monotonic()
        try:
            response = stream_model(agent, messages, writer, node="actor")
        except Exception as exc:
            waited = round(monotonic() - provider_started, 3)
            writer({"type": "provider_wait", "node": "actor",
                    "seconds": waited, "status": "error",
                    "request_timeout_seconds": round(call_timeout, 3)})
            is_timeout = is_timeout_error(exc)
            remaining_after_error = maximum_deadline - monotonic()
            has_patch = bool(inspect_workspace_patch(
                runtime.workspace
            ).get("production_files_changed", False))
            delay = provider.retry_delay(
                provider_timeout_retries,
                exc,
                can_retry=lambda error: (
                    is_timeout
                    and not has_patch
                    and remaining_after_error > 5
                ),
            )
            if delay is not None:
                provider_timeout_retries += 1
                use_compact_reprompt = True
                writer({"type": "provider_retry", "node": "actor",
                        "reason": "timeout_without_production_patch",
                        "retry": provider_timeout_retries,
                        "backoff_seconds": round(delay, 3)})
                if delay:
                    sleep(delay)
                continue
            summary = f"Model call failed: {type(exc).__name__}: {exc}"
            writer({"type": "actor_model_error", "node": "actor", "error": summary})
            exit_reason = ActorExitReason.MODEL_ERROR
            break

        provider_wait = round(monotonic() - provider_started, 3)
        writer({"type": "provider_wait", "node": "actor", "seconds": provider_wait,
                "status": "ok", "compact_context": len(messages) == 3,
                "request_timeout_seconds": round(call_timeout, 3)})
        messages.append(response)
        usage = model_usage_event(response, node="actor")
        tokens_used += int(usage["total_tokens"])
        writer(usage)
        emitted.append(response)
        response_text = response.content if isinstance(response.content, str) else str(response.content)
        if response_text.strip():
            summary = response_text
        writer({"type": "ai_message", "node": "actor", "content": response_text})

        calls = getattr(response, "tool_calls", None) or []
        if not calls:
            exit_reason = ActorExitReason.NATURAL_COMPLETION
            break

        turn_made_progress = False
        turn_made_productive = False
        turn_results_start = len(actor_verification_results)
        retries: list[str] = []
        reprompt = False
        for call in calls:
            name = str(call.get("name", ""))
            args = call.get("args", {}) or {}
            writer({"type": "tool_call", "node": "actor", "name": name, "args": args})
            rejection = (
                "Tool call was not executed because the model response was truncated."
                if _tool_calls_are_truncated(response)
                else _tool_policy_rejection(name, args)
            )
            if rejection:
                result = {"ok": False, "error": rejection, "policy_blocked": True}
                consecutive_policy_blocks += 1
                writer({"type": "tool_policy_blocked", "node": "actor", "tool": name,
                        "args": args, "reason": rejection,
                        "blocked_edit": name in EDIT_TOOLS})
                if consecutive_policy_blocks >= POLICY_REPROMPT_THRESHOLD:
                    reprompt = True
            else:
                consecutive_policy_blocks = 0
                bounded_args = _bound_tool_args(name, args, maximum_deadline=maximum_deadline)
                if docker_runner is not None and name in {"command_run", "test_runner"}:
                    result = docker_runner.run(
                        str(bounded_args.get("command", "")),
                        timeout=int(bounded_args.get("timeout_seconds", 60) or 60),
                    )
                elif guard and guard.reserved and name in DISCOVERY:
                    result = {"ok": False, "error": "Discovery paused. Use a focused file_read or edit."}
                else:
                    result = invoke_tool(by_name.get(name), bounded_args)
                if progress.record_tool_result(name, bounded_args, result):
                    turn_made_progress = True
                    if progress.last_result_productive:
                        turn_made_productive = True
                verification = _verification_result_from_tool(name, result, bounded_args)
                if verification is not None:
                    actor_verification_results.append(verification)
                if (
                    name in EDIT_TOOLS
                    and isinstance(result, dict)
                    and not result.get("ok", False)
                    and not result.get("policy_blocked")
                ):
                    retries.append(
                        f"The attempted {name} failed: {result.get('error', result)}. "
                        f"Target context: {json.dumps(result.get('recovery', {}), ensure_ascii=False)}. "
                        "Retry once using line mode with expected_text, stable anchors, or a unified patch hunk."
                    )
                    writer({"type": "edit_retry_required", "node": "actor", "tool": name})
            prompt_result = _prompt_tool_result(
                result, workspace=runtime.workspace, tool_name=name
            )
            tool_message = ToolMessage(
                content=json.dumps(prompt_result, ensure_ascii=False, default=str),
                tool_call_id=str(call.get("id", f"call-{name}")),
                name=name,
            )
            messages.append(tool_message)
            emitted.append(tool_message)
            writer({"type": "tool_result", "node": "actor", "name": name, "result": result})
            writer({"type": "patch_status", **inspect_workspace_patch(runtime.workspace)})
            if reprompt:
                writer({"type": "policy_reprompt", "node": "actor",
                        "blocked_count": consecutive_policy_blocks})
                use_compact_reprompt = True
                consecutive_policy_blocks = 0
                break

        patch = inspect_workspace_patch(runtime.workspace)
        guidance = None
        if guard and patch.get("production_files_changed"):
            guard = None
        if guard:
            guidance = guard.observe(calls, tokens_used, token_budget)
        compacted, compaction_stats = compact_actor_messages(
            messages, token_limit=6000 if guard and guard.reserved else ACTOR_CONTEXT_TOKEN_LIMIT
        )
        if compaction_stats is not None:
            messages = compacted
            writer({"type": "actor_context_compacted", "node": "actor",
                    **compaction_stats})
        if guidance:
            reason, note = guidance
            messages.append(HumanMessage(content=f"{note} Remaining tokens: {token_budget - tokens_used}."))
            writer({"type": "actor_exploration_warning", "node": "actor",
                    "reason": reason, "tokens_used": tokens_used, "token_budget": token_budget})
        writer({"type": "actor_turn_end", "node": "actor", "turn": turn_count,
                "tool_calls": len(calls),
                "stop_reason": _response_stop_reason(response) or "tool_use",
                "made_progress": turn_made_progress,
                "made_productive_progress": turn_made_productive})
        # Tool names only classify activity. A turn that changed files, or that
        # changed which tests fail, advanced the task even without an edit tool.
        if progress.observe_turn(
            changed_files=frozenset(
                patch.get("changed_files") or ()
            ),
            failures=_failure_signatures(actor_verification_results[turn_results_start:]),
        ):
            turn_made_progress = True
            turn_made_productive = True
        if retries:
            messages.append(HumanMessage(content="\n".join(retries)))
        if turn_made_productive:
            old_deadline = soft_deadline
            soft_deadline = _extend_soft_deadline(
                soft_deadline, maximum_deadline=maximum_deadline,
                made_progress=True,
            )
            if soft_deadline > old_deadline:
                progress_extensions += 1
                writer({"type": "progress_extension", "node": "actor",
                        "seconds": round(soft_deadline - old_deadline, 3),
                        "extensions": progress_extensions})
        no_progress_turns = progress.end_turn(turn_made_progress)
        if progress.limit_reached():
            exit_reason = ActorExitReason.NO_PROGRESS
            writer({"type": "no_progress_termination", "node": "actor",
                    "consecutive_turns": no_progress_turns})
            break
    else:
        exit_reason = ActorExitReason.TURN_LIMIT

    patch_status = inspect_workspace_patch(runtime.workspace)
    if docker_runner is not None:
        docker_runner.close()
    actor_usage = {
        "tokens": tokens_used,
        "turns": turn_count,
        "elapsed_ms": int((monotonic() - actor_started) * 1000),
    }
    writer({"type": "actor_loop_end", "node": "actor", "reason": exit_reason.value,
            "usage": actor_usage, "patch_status": patch_status})
    update: dict[str, Any] = {
        "messages": emitted,
        "todos": todos,
        "last_actor_summary": summary,
        "patch_status": patch_status,
        "actor_usage": actor_usage,
        "actor_exit_reason": exit_reason.value,
        "actor_verification_results": actor_verification_results,
        "plan_superseded": plan_superseded,
    }
    if plan_superseded and steer_notes:
        update["task"] = (
            str(state.get("task", "")).rstrip()
            + "\n\n[用户补充需求]\n" + "\n".join(steer_notes)
        )
    return update
