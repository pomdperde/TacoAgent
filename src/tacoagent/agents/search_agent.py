from __future__ import annotations

import json
from time import monotonic
from typing import Any, Callable

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from tacoagent.core.model import create_model
from tacoagent.graph.node_utils import stream_model
from tacoagent.graph.state import TacoGraphState
from tacoagent.memory import MemoryService
from tacoagent.prompt.graph_prompt import SEARCH_AGENT_PROMPT
from tacoagent.tools.web_search_tool import WebSearchTool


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


def run_search_agent(
    state: TacoGraphState,
    instruction: str,
    *,
    writer: Callable[[dict[str, Any]], None] | None = None,
    max_loops: int = 8,
    specialist_scope: dict[str, Any] | None = None,
    handoff_seq: int | None = None,
    deadline: float | None = None,
) -> dict[str, Any]:
    """Focused research specialist with optional bounded scope.

    当 specialist_scope 不为 None 时，第一枪 HumanMessage 只用 scope + instruction，
    session_id 按 handoff_seq 隔离；messages 不回传给 supervisor。
    ``deadline`` 是该步骤的墙钟上限（monotonic 时间戳），可由协调层按步预算传入。
    """
    instruction = instruction.strip()
    if not instruction:
        raise ValueError("instruction must not be empty")
    if max_loops <= 0:
        raise ValueError("max_loops must be greater than zero")
    emit = writer or (lambda _event: None)

    session_id = str(state.get("session_id", ""))
    if handoff_seq is not None:
        session_id = f"searchAgent-{handoff_seq}" + (f"|{session_id}" if session_id else "")

    from tacoagent.core.runtime import current_runtime

    scoped_state: TacoGraphState = dict(state)
    scoped_state["session_id"] = session_id
    binding = current_runtime()
    if binding is not None:
        MemoryService.from_runtime(binding, state=scoped_state).emit(
            emit, node="searchAgent"
        )

    web_search = WebSearchTool()
    agent = create_model(stream_usage=True).bind_tools([web_search])

    context: dict[str, Any] = {"agent": "searchAgent", "directive": instruction}
    if specialist_scope:
        context["scope"] = {k: v for k, v in specialist_scope.items() if v}
    else:
        context.update(
            task=state.get("task", ""),
            existing_research_notes=state.get("research_notes", ""),
            existing_sources=state.get("sources", []),
        )

    messages: list[Any] = [
        SystemMessage(content=SEARCH_AGENT_PROMPT),
        HumanMessage(content=json.dumps(context, ensure_ascii=False)),
    ]
    queries: list[str] = []
    answers: list[str] = []
    sources: list[dict[str, str]] = []
    seen_urls: set[str] = set()
    tool_events: list[dict[str, Any]] = []
    summary = ""
    tokens_used = 0

    loop_started = monotonic()
    for _ in range(max_loops):
        if deadline is not None and monotonic() >= deadline:
            emit({"type": "step_deadline_reached", "node": "searchAgent"})
            break
        response = stream_model(agent, messages, emit, node="searchAgent")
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
            if name != web_search.name:
                result: dict[str, Any] = {
                    "ok": False,
                    "error": f"Unknown search tool: {name}",
                }
            else:
                result = web_search.invoke(args)
            query = str(result.get("query") or args.get("query", ""))
            if query:
                queries.append(query)
            answer = str(result.get("answer", ""))
            if answer:
                answers.append(answer)
            for item in result.get("results", []):
                url = str(item.get("url", ""))
                if url and url not in seen_urls:
                    seen_urls.add(url)
                    sources.append({"title": str(item.get("title", "")), "url": url})
            result_event = {
                "type": "search_results",
                "name": name,
                "query": query,
                "result": result,
            }
            emit(result_event)
            tool_events.append(result_event)
            messages.append(
                ToolMessage(
                    content=json.dumps(result, ensure_ascii=False, default=str),
                    tool_call_id=str(call.get("id", "search-call")),
                    name=name,
                )
            )

    if not summary:
        summary = "\n\n".join(answers)
    elapsed_ms = int((monotonic() - loop_started) * 1000)
    return {
        "ok": True,
        "summary": summary,
        "queries": queries,
        "sources": sources,
        "messages": [],
        "tool_events": tool_events,
        "usage": {
            "turns": _extract_turns(messages),
            "tokens": tokens_used,
            "elapsed_ms": elapsed_ms,
        },
    }
