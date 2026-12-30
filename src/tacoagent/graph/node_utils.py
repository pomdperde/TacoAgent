from __future__ import annotations

from typing import Any, Callable

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from tacoagent.core.approval import ApprovalScope
from tacoagent.core.model import iter_model_stream
from tacoagent.core.provider import usage_event
from tacoagent.core.run_log import bind_node
from tacoagent.core.runtime import require_runtime
from tacoagent.graph.state import TacoGraphState, TodoItem
from tacoagent.tools import build_structured_tools


Writer = Callable[[dict[str, Any]], None]


def model_usage_event(response: object, *, node: str) -> dict[str, Any]:
    """Normalize provider-reported model usage for evaluation and tracing."""
    return usage_event(response, node=node)


class TodoPayload(BaseModel):
    id: str
    content: str
    status: str = Field(pattern="^(pending|in_progress|completed|blocked)$")
    note: str = ""


class TodoWriteInput(BaseModel):
    plan_summary: str
    todos: list[TodoPayload]
    acceptance_criteria: list[str]
    verification_commands: list[str]


class TodoUpdateInput(BaseModel):
    id: str
    status: str = Field(pattern="^(pending|in_progress|completed|blocked)$")
    note: str = ""


def stream_writer() -> Writer:
    try:
        from langgraph.config import get_stream_writer

        return get_stream_writer()
    except Exception:
        return lambda _event: None


def stream_model(
    agent: Any,
    messages: Any,
    writer: Writer,
    *,
    node: str,
    phase: str | None = None,
) -> Any:
    """Run a model call, emitting live ``ai_delta`` events as text arrives."""
    response: Any = None
    with bind_node(node):
        for kind, value in iter_model_stream(agent, messages):
            if kind == "delta":
                event: dict[str, Any] = {"type": "ai_delta", "node": node, "delta": value}
                if phase is not None:
                    event["phase"] = phase
                writer(event)
            else:
                response = value
    return response


def json_object(content: object) -> dict[str, Any]:
    import json
    text = content if isinstance(content, str) else str(content)
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        text = "\n".join(lines[1:-1]).strip()
    try:
        value = json.loads(text)
    except (TypeError, json.JSONDecodeError):
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            return {}
        try:
            value = json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return {}
    return value if isinstance(value, dict) else {}


def _runtime_workspace(state: TacoGraphState):
    return require_runtime(state).workspace


def build_tools(state: TacoGraphState) -> list[StructuredTool]:
    runtime = require_runtime(state)
    return build_structured_tools(
        runtime.workspace,
        task_name=state.get("task", "graph task"),
        approval_mode=_effective_approval_mode(state, runtime.approval_mode),
        approval_handler=runtime.approval_handler,
        approved_commands=_approval_scope(state, runtime.approval_mode).approved_commands,
    )


def _effective_approval_mode(state: TacoGraphState, configured: str) -> str:
    """Tools never pause again once the graph approval node has decided.

    ``interrupt`` is kept (rather than rewritten to ``auto``) so the command
    tool still enforces the approved command scope; a denied or missing
    decision degrades to ``deny``.
    """
    if configured != "interrupt":
        return configured
    decision = state.get("approval_decision") or {}
    return "interrupt" if decision.get("approved") else "deny"


def _approval_scope(state: TacoGraphState, configured: str) -> ApprovalScope:
    if configured != "interrupt":
        return ApprovalScope()
    decision = state.get("approval_decision") or {}
    return ApprovalScope.from_commands(decision.get("approved_commands"))


def build_read_only_tools(state: TacoGraphState) -> list[StructuredTool]:
    allowed = {"glob_search", "list_workspace_files", "file_read", "regex_search", "memory_get"}
    return [tool for tool in build_tools(state) if tool.name in allowed]


def build_todo_write_tool() -> StructuredTool:
    def write_plan(
        plan_summary: str,
        todos: list[TodoPayload],
        acceptance_criteria: list[str],
        verification_commands: list[str],
    ) -> dict[str, Any]:
        return {
            "plan_summary": plan_summary,
            "todos": [
                item.model_dump() if isinstance(item, BaseModel) else dict(item)
                for item in todos
            ],
            "acceptance_criteria": acceptance_criteria,
            "verification_commands": verification_commands,
        }

    return StructuredTool.from_function(
        func=write_plan,
        name="TodoWriteTool",
        description="Publish or revise the structured implementation plan.",
        args_schema=TodoWriteInput,
    )


def build_todo_update_tool(todos: list[TodoItem]) -> StructuredTool:
    def update_todo(id: str, status: str, note: str = "") -> dict[str, Any]:
        for item in todos:
            if item["id"] == id:
                item["status"] = status
                item["note"] = note
                return {"ok": True, "todo": dict(item)}
        return {"ok": False, "error": f"Unknown todo id: {id}"}

    return StructuredTool.from_function(
        func=update_todo,
        name="TodoUpdateTool",
        description="Update one todo's progress status and note.",
        args_schema=TodoUpdateInput,
    )


def invoke_tool(tool: StructuredTool | None, args: dict[str, Any]) -> object:
    if tool is None:
        return {"ok": False, "error": "Unknown tool"}
    try:
        return tool.invoke(args)
    except Exception as exc:
        result = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        recovery = getattr(exc, "recovery", None)
        if isinstance(recovery, dict) and recovery:
            result["recovery"] = recovery
        return result
