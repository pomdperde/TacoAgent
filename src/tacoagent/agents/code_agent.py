from __future__ import annotations

import json
from copy import deepcopy
from time import monotonic
from typing import Any, Callable

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from tacoagent.core.model import create_model
from tacoagent.core.runtime import require_runtime
from tacoagent.graph.actor_policy import (
    EDIT_TOOLS,
    POLICY_REPROMPT_THRESHOLD,
    _tool_calls_are_truncated,
    _tool_policy_rejection,
)
from tacoagent.graph.node_utils import (
    build_todo_update_tool,
    build_tools,
    invoke_tool,
    stream_model,
)
from tacoagent.graph.patch_status import inspect_workspace_patch
from tacoagent.graph.state import TacoGraphState, TodoItem
from tacoagent.graph.tool_result_context import prompt_tool_result
from tacoagent.memory import MemoryService
from tacoagent.prompt.graph_prompt import CODE_AGENT_PROMPT


def _persist_todos(state: TacoGraphState, todos: list[TodoItem]) -> None:
    runtime = require_runtime(state)
    lines = ["# TacoAgent TODO", ""]
    markers = {"pending": " ", "in_progress": "~", "completed": "x", "blocked": "!"}
    for item in todos:
        status = item.get("status", "pending")
        lines.append(
            f"- [{markers.get(status, ' ')}] {item.get('id', '')}: "
            f"{item.get('content', '')} ({status})"
        )
        if item.get("note"):
            lines.append(f"  - Note: {item['note']}")
    runtime.sandbox.resolve("TODO.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def _content_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            str(item.get("text", "")) if isinstance(item, dict) else str(item)
            for item in content
        )
    return str(content)


def _extract_turns(messages: list[Any]) -> int:
    from langchain_core.messages import AIMessage
    return sum(1 for m in messages if isinstance(m, AIMessage))


def run_code_agent(
    state: TacoGraphState,
    instruction: str,
    *,
    writer: Callable[[dict[str, Any]], None] | None = None,
    max_loops: int = 15,
    specialist_scope: dict[str, Any] | None = None,
    handoff_seq: int | None = None,
    deadline: float | None = None,
) -> dict[str, Any]:
    """Workspace-scoped implementation specialist with optional bounded scope.

    当 specialist_scope 不为 None 时，第一枪 HumanMessage 只用 scope + instruction，
    session_id 按 handoff_seq 隔离；messages 不回传给 supervisor（避免消息膨胀）。
    ``deadline`` 是该步骤的墙钟上限（monotonic 时间戳），由协调层按步预算传入。
    """
    instruction = instruction.strip()
    if not instruction:
        raise ValueError("instruction must not be empty")
    if max_loops <= 0:
        raise ValueError("max_loops must be greater than zero")
    emit = writer or (lambda _event: None)

    session_id = str(state.get("session_id", ""))
    if handoff_seq is not None:
        session_id = f"codeAgent-{handoff_seq}" + (f"|{session_id}" if session_id else "")

    todos = deepcopy(state.get("todos", []))
    todo_tool = build_todo_update_tool(todos)
    tools = build_tools(state) + [todo_tool]
    tools_by_name = {tool.name: tool for tool in tools}
    agent = create_model(stream_usage=True).bind_tools(tools)

    scoped_state: TacoGraphState = dict(state)
    scoped_state["session_id"] = session_id
    if specialist_scope:
        scoped_state["task"] = str(specialist_scope.get("task_subset") or instruction)
    memory = MemoryService.from_state(scoped_state).emit(emit, node="codeAgent")

    context: dict[str, Any] = {"agent": "codeAgent", "directive": instruction}
    if specialist_scope:
        context["scope"] = {k: v for k, v in specialist_scope.items() if v}
    else:
        context.update(
            task=state.get("task", ""),
            session_context=state.get("session_context", ""),
            research_notes=state.get("research_notes", ""),
            sources=state.get("sources", []),
            verification_feedback=state.get("verification_feedback", {}),
            memory=memory,
        )

    messages: list[Any] = [
        SystemMessage(content=CODE_AGENT_PROMPT),
        HumanMessage(content=json.dumps(context, ensure_ascii=False, default=str)),
    ]
    tool_events: list[dict[str, Any]] = []
    summary = ""
    evidence_calls_after_change = 0
    convergence_limit = max(1, int(state.get("actor_convergence_limit", 4)))
    actor_verification_results: list[dict[str, Any]] = []
    tokens_used = 0
    failed = False
    blockers: list[str] = []
    consecutive_policy_blocks = 0
    workspace = require_runtime(state).workspace

    loop_started = monotonic()
    for _ in range(max_loops):
        if deadline is not None and monotonic() >= deadline:
            emit({"type": "step_deadline_reached", "node": "codeAgent"})
            break
        response = stream_model(agent, messages, emit, node="codeAgent")
        messages.append(response)
        usage = getattr(response, "usage_metadata", None) or {}
        tokens_used += int(usage.get("total_tokens", 0) or 0)
        summary = _content_text(response.content)
        calls = getattr(response, "tool_calls", None) or []
        if not calls:
            break
        for call in calls:
            name = str(call.get("name", ""))
            args = call.get("args", {}) or {}
            call_event = {"type": "tool_call", "name": name, "args": args}
            emit(call_event)
            tool_events.append(call_event)
            # Same pre-execution gate as the actor: a truncated response or a
            # protected path never reaches the filesystem.
            rejection = (
                "Tool call was not executed because the model response was truncated."
                if _tool_calls_are_truncated(response)
                else _tool_policy_rejection(name, args)
            )
            if rejection:
                consecutive_policy_blocks += 1
                result: object = {"ok": False, "error": rejection, "policy_blocked": True}
                emit({
                    "type": "tool_policy_blocked", "node": "codeAgent", "tool": name,
                    "args": args, "reason": rejection, "blocked_edit": name in EDIT_TOOLS,
                })
            else:
                consecutive_policy_blocks = 0
                tool = tools_by_name.get(name)
                if tool is None:
                    result = {
                        "ok": False,
                        "error": f"Unknown tool: {name}",
                        "available_tools": sorted(tools_by_name),
                    }
                else:
                    # invoke_tool keeps tool failure context attached, so a
                    # failed file_edit still carries its numbered recovery excerpt.
                    result = invoke_tool(tool, args)
                if name == todo_tool.name:
                    _persist_todos(state, todos)
                if name in {"command_run", "test_runner"} and isinstance(result, dict):
                    actor_verification_results.append({
                        "command": str(result.get("command") or args.get("command", "")),
                        "ok": bool(result.get("ok", False)),
                        "status": str(result.get("status") or (
                            "passed" if result.get("ok") else "failed"
                        )),
                    })
            result_event = {"type": "tool_result", "name": name, "result": result}
            emit(result_event)
            tool_events.append(result_event)
            messages.append(
                ToolMessage(
                    # Oversized results are indexed in task memory; only a
                    # bounded preview is fed back to the model.
                    content=json.dumps(
                        prompt_tool_result(result, workspace=workspace, tool_name=name),
                        ensure_ascii=False,
                        default=str,
                    ),
                    tool_call_id=str(call.get("id", f"call-{name}")),
                    name=name,
                )
            )
            patch_status = inspect_workspace_patch(workspace)
            emit({"type": "patch_status", **patch_status})
            if isinstance(result, dict) and not result.get("ok") and result.get("policy_blocked"):
                failed = True
                err = str(result.get("error", ""))
                if err and err not in blockers:
                    blockers.append(err[:240])
            if patch_status.get("production_files_changed") and name in {
                "file_read", "code_outline", "regex_search",
                "list_workspace_files", "command_run", "explorer", "test_runner",
            }:
                evidence_calls_after_change += 1
        if consecutive_policy_blocks >= POLICY_REPROMPT_THRESHOLD:
            messages.append(HumanMessage(content=(
                "Repeated tool calls were blocked by hard policy. Re-issue complete "
                "tool calls against production files only; tests, fixtures and test "
                "configuration are immutable evidence."
            )))
            emit({
                "type": "policy_reprompt", "node": "codeAgent",
                "blocked_count": consecutive_policy_blocks,
            })
            consecutive_policy_blocks = 0
        if evidence_calls_after_change >= convergence_limit:
            messages.append(HumanMessage(content=(
                "A meaningful implementation change exists. Stop broad exploration. "
                "Use current verification evidence for one focused correction, remove "
                "temporary artifacts, run the smallest relevant check, and finalize."
            )))
            emit({"type": "convergence_required", "node": "codeAgent"})

    patch_status = inspect_workspace_patch(require_runtime(state).workspace)
    elapsed_ms = int((monotonic() - loop_started) * 1000)
    return {
        "ok": not failed,
        "summary": summary,
        "todos": todos,
        "messages": [],  # 隔离：不回传内部消息
        "tool_events": tool_events,
        "patch_status": patch_status,
        "actor_verification_results": actor_verification_results,
        "blockers": blockers,
        "usage": {
            "turns": _extract_turns(messages),
            "tokens": tokens_used,
            "elapsed_ms": elapsed_ms,
        },
    }
