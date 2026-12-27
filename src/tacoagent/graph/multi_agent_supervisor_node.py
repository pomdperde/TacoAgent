from __future__ import annotations

import json
from copy import deepcopy
from time import monotonic
from typing import Any, Callable

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from tacoagent.agents.code_agent import run_code_agent
from tacoagent.agents.search_agent import run_search_agent
from tacoagent.core.model import create_model
from tacoagent.graph.actor_progress import ProgressDetector
from tacoagent.graph.handoff_gate import (
    apply_auto_handoff,
    check_auto_handoff,
    reset_handoff_accum,
)
from tacoagent.graph.handoff_scope import (
    build_code_scope,
    build_search_scope,
    classify_specialist_result,
    extract_deliverables,
)
from tacoagent.graph.node_utils import invoke_tool, stream_model, stream_writer
from tacoagent.graph.planner_support import apply_plan_result, prepare_planner
from tacoagent.graph.run_budget import RunBudget
from tacoagent.graph.state import AgentHandoff, TacoGraphState
from tacoagent.prompt.multi_agent_prompt import PLANNER_PROMPT

# Keeps the supervisor's own loop from starving the rest of the run; the
# instance deadline and the no-progress limit can end it earlier.
SUPERVISOR_MAX_TURNS = 12

Writer = Callable[[dict[str, Any]], None]


class HandoffInput(BaseModel):
    instruction: str = Field(description="Focused instruction for the specialist agent")


def _current_session_turn(state: TacoGraphState) -> int:
    """每个 supervisor session 内的 specialist 调用序号（跨 auto_handoff 重置）。"""
    return int(state.get("handoff_auto_trigger_count", 0) or 0)


def _append_handoff(
    state: TacoGraphState,
    *,
    to_agent: str,
    instruction: str,
    scope: dict[str, Any],
    specialist_result: dict[str, Any],
    turn_index: int,
    session_turn: int,
) -> AgentHandoff:
    handoffs = list(state.get("agent_handoffs", []))
    usage = specialist_result.get("usage", {}) if isinstance(specialist_result.get("usage"), dict) else {}
    status = classify_specialist_result(specialist_result)
    summary = str(specialist_result.get("summary") or "")[:500]
    deliverables = extract_deliverables(specialist_result, to_agent)
    cost = {
        "turns": int(usage.get("turns", 0) or 0),
        "tokens": int(usage.get("tokens", 0) or 0),
        "elapsed_ms": int(usage.get("elapsed_ms", 0) or 0),
    }
    blockers = list(deliverables.get("blockers", []) or [])
    handoff: AgentHandoff = {
        "from_agent": "planner",
        "to_agent": to_agent,
        "instruction": instruction,
        "scope": scope,
        "status": status,
        "summary": summary,
        "deliverables": deliverables,
        "cost": cost,
        "blockers": blockers,
        "turn_index": turn_index,
        "session_turn": session_turn,
        "triggered_auto_handoff": False,
        # 兼容字段
        "result": summary,
    }
    handoffs.append(handoff)
    state["agent_handoffs"] = handoffs
    return handoff


def _call_search_agent_tool(
    state: TacoGraphState,
    writer: Writer,
    instruction: str,
    *,
    turn_index: int,
    session_turn: int,
) -> dict[str, Any]:
    scope = build_search_scope(state, instruction)
    writer({
        "type": "handoff", "from": "planner", "to": "searchAgent",
        "instruction": instruction, "scope": scope,
        "turn_index": turn_index, "session_turn": session_turn,
    })
    result = run_search_agent(
        state, instruction, writer=writer,
        specialist_scope=scope, handoff_seq=session_turn,
    )
    summary = str(result.get("summary", ""))
    prior_notes = str(state.get("research_notes", "")).strip()
    state["research_notes"] = "\n\n".join(part for part in (prior_notes, summary) if part)
    sources = list(state.get("sources", []))
    seen_urls = {item.get("url", "") for item in sources}
    for source in result.get("sources", []):
        url = str(source.get("url", ""))
        if url and url not in seen_urls:
            seen_urls.add(url)
            sources.append(source)
    state["sources"] = sources
    handoff = _append_handoff(
        state, to_agent="searchAgent", instruction=instruction, scope=scope,
        specialist_result=result, turn_index=turn_index, session_turn=session_turn,
    )
    triggered = check_auto_handoff(state, handoff)
    if triggered:
        apply_auto_handoff(state, triggered)
        handoff["triggered_auto_handoff"] = True
        writer({"type": "auto_handoff_trigger", **dict(triggered)})
    return {
        "status": classify_specialist_result(result),
        "summary": summary[:500],
        "sources_added": len(result.get("sources", [])),
        "cost": handoff.get("cost") or {},
        "auto_handoff_triggered": bool(triggered),
    }


def _call_code_agent_tool(
    state: TacoGraphState,
    writer: Writer,
    instruction: str,
    *,
    turn_index: int,
    session_turn: int,
) -> dict[str, Any]:
    scope = build_code_scope(state, instruction)
    writer({
        "type": "handoff", "from": "planner", "to": "codeAgent",
        "instruction": instruction, "scope": scope,
        "turn_index": turn_index, "session_turn": session_turn,
    })
    result = run_code_agent(
        state, instruction, writer=writer,
        specialist_scope=scope, handoff_seq=session_turn,
    )
    summary = str(result.get("summary", ""))
    state["todos"] = result.get("todos", state.get("todos", []))
    state["code_agent_summary"] = summary
    state["last_actor_summary"] = summary
    handoff = _append_handoff(
        state, to_agent="codeAgent", instruction=instruction, scope=scope,
        specialist_result=result, turn_index=turn_index, session_turn=session_turn,
    )
    triggered = check_auto_handoff(state, handoff)
    if triggered:
        apply_auto_handoff(state, triggered)
        handoff["triggered_auto_handoff"] = True
        writer({"type": "auto_handoff_trigger", **dict(triggered)})
    return {
        "status": classify_specialist_result(result),
        "summary": summary[:500],
        "patch_files": list(
            result.get("patch_status", {}).get("production_files_changed", [])
            if isinstance(result.get("patch_status"), dict) else []
        ),
        "cost": handoff.get("cost") or {},
        "auto_handoff_triggered": bool(triggered),
    }


def multi_agent_supervisor_node(state: TacoGraphState) -> dict[str, Any]:
    """Supervise planning, research, and implementation through tool handoffs.

    每次 specialist 返回后用 `handoff_gate` 检查 cost 阈值；触发则压缩
    当前 session 的 handoff 历史为 snapshot、重置 accum、递增 session_turn。
    """
    from tacoagent.graph.actor_node import _take_steer

    writer = stream_writer()
    # 初始化 handoff cost accum —— 若 state 里已有（压缩节点恢复的）就沿用
    if not state.get("handoff_cost_accum"):
        reset_handoff_accum(state)
    todo_tool, planner_input = prepare_planner(
        state,
        node="multi_agent_supervisor",
        include_specialist_context=True,
    )
    working: TacoGraphState = dict(state)
    working["todos"] = deepcopy(state.get("todos", []))
    working["sources"] = deepcopy(state.get("sources", []))
    working["agent_handoffs"] = deepcopy(state.get("agent_handoffs", []))
    working["messages"] = list(state.get("messages", []))
    working["handoff_cost_accum"] = dict(state.get("handoff_cost_accum") or {})
    working["handoff_auto_trigger_count"] = int(state.get("handoff_auto_trigger_count", 0) or 0)
    working["handoff_session_snapshot"] = str(state.get("handoff_session_snapshot", "") or "")
    plan_written = False
    # supervisor 循环内的序号（每次 session_turn 重置）
    turn_index = 0
    # 上一次 auto_handoff 之后新 session 里的序号
    session_local_turn = 0

    def call_search_agent(instruction: str) -> dict[str, Any]:
        if not plan_written:
            return {"ok": False, "error": "TodoWriteTool must be called before delegation"}
        if working.get("disable_web_search"):
            return {"ok": False, "error": "Web search is disabled for this run"}
        nonlocal turn_index, session_local_turn
        turn_index += 1
        session_local_turn += 1
        session_turn = _current_session_turn(working)
        return _call_search_agent_tool(
            working, writer, instruction,
            turn_index=turn_index, session_turn=session_turn,
        )

    def call_code_agent(instruction: str) -> dict[str, Any]:
        if not plan_written:
            return {"ok": False, "error": "TodoWriteTool must be called before delegation"}
        nonlocal turn_index, session_local_turn
        turn_index += 1
        session_local_turn += 1
        session_turn = _current_session_turn(working)
        return _call_code_agent_tool(
            working, writer, instruction,
            turn_index=turn_index, session_turn=session_turn,
        )

    search_tool = StructuredTool.from_function(
        func=call_search_agent,
        name="CallSearchAgentTool",
        description="Delegate focused web or document research to searchAgent.",
        args_schema=HandoffInput,
    )
    code_tool = StructuredTool.from_function(
        func=call_code_agent,
        name="CallCodeAgentTool",
        description="Delegate workspace implementation to codeAgent.",
        args_schema=HandoffInput,
    )
    tools = [todo_tool, search_tool, code_tool]
    by_name = {tool.name: tool for tool in tools}
    agent = create_model(stream_usage=True).bind_tools(tools)
    messages: list[Any] = [
        SystemMessage(content=PLANNER_PROMPT),
        HumanMessage(content=json.dumps(planner_input, ensure_ascii=False, default=str)),
    ]
    # The supervisor loop shares the run's budget instead of a bare turn count:
    # the instance deadline can end it, and repeated identical handoffs count as
    # no progress rather than silently burning the remaining turns.
    budget = RunBudget.from_state(state)
    max_turns = min(SUPERVISOR_MAX_TURNS, budget.actor_max_turns)
    detector = ProgressDetector(no_progress_turn_limit=budget.no_progress_turn_limit)
    deadline = budget.run_deadline
    exit_reason = "turn_limit"
    writer({
        "type": "supervisor_budget",
        "node": "multi_agent_supervisor",
        "max_turns": max_turns,
        "no_progress_turn_limit": budget.no_progress_turn_limit,
        "deadline_set": bool(deadline),
        "remaining_seconds": round(budget.remaining() or 0.0, 3),
    })
    output_messages: list[Any] = []
    summary = ""
    model_turns = 0

    for _ in range(max_turns):
        if deadline and monotonic() >= deadline:
            exit_reason = "instance_time_budget"
            break
        model_turns += 1
        steer = _take_steer(state)
        made_progress = False
        if steer:
            writer({"type": "user_steer", "node": "multi_agent_supervisor", "content": steer})
            note = HumanMessage(content=(
                "[User steer — new requirement, adjust the plan accordingly]\n"
                f"{steer}"
            ))
            messages.append(note)
            output_messages.append(note)
            # A steer is new information even when no tool runs this turn.
            made_progress = True
        response = stream_model(agent, messages, writer, node="multi_agent_supervisor")
        messages.append(response)
        output_messages.append(response)
        summary = response.content if isinstance(response.content, str) else str(response.content)
        calls = getattr(response, "tool_calls", None) or []
        if not calls:
            exit_reason = "natural_completion"
            break
        for call in calls:
            name = str(call.get("name", ""))
            args = call.get("args", {}) or {}
            writer({"type": "tool_call", "name": name, "args": args})
            before_len = len(working.get("messages", []))
            result = invoke_tool(by_name.get(name), args)
            if name == todo_tool.name and isinstance(result, dict) and result.get("todos"):
                plan_written = True
                apply_plan_result(
                    working, result, repository=planner_input.get("repository")
                )
            added = list(working.get("messages", []))[before_len:]
            output_messages.extend(added)
            tool_message = ToolMessage(
                content=json.dumps(result, ensure_ascii=False, default=str),
                tool_call_id=str(call.get("id", f"call-{name}")),
                name=name,
            )
            messages.append(tool_message)
            output_messages.append(tool_message)
            writer({"type": "tool_result", "name": name, "result": result})
            made_progress = detector.record_tool_result(name, args, result) or made_progress
            # auto_handoff 触发后 session_local_turn 重置，让下一个 specialist 的 scope 里
            # prior_handoff_summaries 看到 snapshot 内容
            if result.get("auto_handoff_triggered"):
                session_local_turn = 0
        detector.end_turn(made_progress)
        if detector.limit_reached():
            exit_reason = "no_progress"
            break
    writer({
        "type": "supervisor_exit",
        "node": "multi_agent_supervisor",
        "reason": exit_reason,
        "model_turns": model_turns,
        "handoff_turns": turn_index,
        "no_progress_turns": detector.no_progress_turns,
        "remaining_seconds": round(budget.remaining() or 0.0, 3),
    })

    return {
        "plan_summary": working.get("plan_summary", state.get("plan_summary", "")),
        "todos": working.get("todos", []),
        "acceptance_criteria": working.get("acceptance_criteria", state.get("acceptance_criteria", [])),
        "verification_commands": working.get("verification_commands", state.get("verification_commands", [])),
        "research_notes": working.get("research_notes", ""),
        "sources": working.get("sources", []),
        "agent_handoffs": working.get("agent_handoffs", []),
        "code_agent_summary": working.get("code_agent_summary", ""),
        "last_actor_summary": working.get("last_actor_summary", ""),
        "messages": output_messages,
        "supervisor_summary": summary,
        "context_next_node": "verifier",
        "verification_feedback": working.get("verification_feedback", state.get("verification_feedback", {})),
        # auto handoff 状态字段
        "handoff_cost_accum": working.get("handoff_cost_accum", {}),
        "handoff_auto_trigger_count": working.get("handoff_auto_trigger_count", 0),
        "handoff_session_snapshot": working.get("handoff_session_snapshot", ""),
    }
