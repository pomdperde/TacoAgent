from __future__ import annotations

from copy import deepcopy
from typing import Any

from langchain_core.tools import StructuredTool

from tacoagent.core.runtime import require_runtime
from tacoagent.graph.node_utils import build_todo_write_tool, invoke_tool, stream_writer
from tacoagent.graph.repo_probe import probe_repository
from tacoagent.graph.state import TacoGraphState
from tacoagent.memory import MemoryService

# Sources are prompt context, not state: recent entries are enough to continue.
MAX_PROMPT_SOURCES = 20


def prepare_planner(
    state: TacoGraphState,
    *,
    node: str,
    include_specialist_context: bool = False,
) -> tuple[StructuredTool, dict[str, Any]]:
    """Build the memory snapshot, Todo tool, and shared planner input."""
    memory = MemoryService.from_state(state).emit(stream_writer(), node=node)
    prompt_memory = deepcopy(memory)
    prompt_memory.get("working_memory", {})["task"] = "(see top-level task)"
    planner_input: dict[str, Any] = {
        "task": state.get("task", ""),
        "current_plan": state.get("plan_summary", ""),
        "todos": state.get("todos", []),
        "last_error": state.get("last_error", ""),
        "layered_memory": prompt_memory,
        # Read-only workspace facts: the detected test command beats a guess.
        "repository": probe_repository(require_runtime(state).workspace),
    }
    if include_specialist_context:
        # The prompt only needs recent sources; the full list stays in state so
        # repeated supervisor turns do not grow the prompt linearly.
        sources = list(state.get("sources", []))
        planner_input.update(
            research_notes=state.get("research_notes", ""),
            sources=sources[-MAX_PROMPT_SOURCES:],
            sources_omitted=max(0, len(sources) - MAX_PROMPT_SOURCES),
        )
    return build_todo_write_tool(), planner_input


def execute_plan_call(
    tool: StructuredTool, calls: list[dict[str, Any]]
) -> dict[str, Any]:
    """Execute the TodoWriteTool call contained in an LLM response."""
    call = next((item for item in calls if item.get("name") == tool.name), None)
    result = invoke_tool(tool, call.get("args", {}) or {}) if call else {}
    return validate_plan_result(result)


def validate_plan_result(result: object) -> dict[str, Any]:
    if not isinstance(result, dict) or not result.get("todos"):
        raise ValueError("Planner did not return a valid TodoWriteTool plan")
    return result


def _verification_commands(
    plan: dict[str, Any], repository: dict[str, Any] | None
) -> list[str]:
    """Fall back to the repository's own test command when the plan has none."""
    commands = [
        str(item).strip()
        for item in plan.get("verification_commands", [])
        if str(item).strip()
    ]
    if commands:
        return commands
    detected = (repository or {}).get("test_commands") or []
    return [str(detected[0])] if detected else []


def apply_plan_result(
    target: TacoGraphState,
    result: object,
    *,
    repository: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate a published plan and copy its normalized fields into state."""
    plan = validate_plan_result(result)
    target["plan_summary"] = str(plan.get("plan_summary", ""))
    target["todos"] = list(plan["todos"])
    target["acceptance_criteria"] = list(plan.get("acceptance_criteria", []))
    target["verification_commands"] = _verification_commands(plan, repository)
    return plan


def plan_state_update(
    result: object,
    *,
    next_node: str,
    repository: dict[str, Any] | None = None,
) -> dict[str, Any]:
    plan = validate_plan_result(result)
    return {
        "plan_summary": str(plan.get("plan_summary", "")),
        "todos": list(plan["todos"]),
        "acceptance_criteria": list(plan.get("acceptance_criteria", [])),
        "verification_commands": _verification_commands(plan, repository),
        "context_next_node": next_node,
        "plan_superseded": False,
    }
