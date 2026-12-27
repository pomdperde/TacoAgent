"""Node lifecycle instrumentation shared by every compiled workflow.

The wrapper turns any graph node into an observed node: it emits ``node_start``
and ``node_output`` stream events, folds the packed ``context`` channel into a
flat view, and re-packs the returned delta. Keeping it outside the workflow
builders means the topology modules stay declarative.
"""

from __future__ import annotations

from dataclasses import replace
from time import perf_counter
from typing import Any, Callable

from langgraph.types import Command

from tacoagent.core.trace import trace_now
from tacoagent.graph.state import TacoGraphState, node_view, pack_context


def node_instruction(name: str, state: TacoGraphState) -> str:
    if name in {"single_agent_planner", "multi_agent_supervisor"}:
        return str(state.get("last_error") or state.get("task", ""))
    if name == "actor":
        return str(state.get("plan_summary", ""))
    if name == "verifier":
        return str(
            state.get("last_actor_summary")
            or "; ".join(state.get("verification_commands", []))
        )
    if name == "context_monitor":
        return "Estimate context tokens and select the next graph node."
    if name == "context_compressor":
        return "Compress graph messages and durable task context."
    if name == "final":
        return "Format the terminal task and verification result."
    return str(state.get("task", ""))


def _result_payload(output: Any) -> Any:
    """Make a node result safe to log, exposing a Command's chosen goto."""
    if isinstance(output, Command):
        payload = dict(output.update or {})
        if output.goto:
            payload["goto"] = output.goto
        return payload
    return output


def observed_node(
    name: str, node: Callable[[TacoGraphState], Any]
) -> Callable[[TacoGraphState], Any]:
    """Wrap a graph node with real-time lifecycle output events."""

    def observed(state: TacoGraphState) -> Any:
        try:
            from langgraph.config import get_stream_writer

            writer = get_stream_writer()
        except Exception:
            writer = lambda _event: None
        started_at = trace_now()
        started = perf_counter()
        state = node_view(state)
        instruction = node_instruction(name, state)
        writer(
            {
                "type": "node_start",
                "node": name,
                "started_at": started_at,
                "task_goal": state.get("task", ""),
                "input_instruction": instruction,
                "task_status": "running",
            }
        )
        try:
            output = node(state)
        except Exception as exc:
            writer(
                {
                    "type": "node_output",
                    "node": name,
                    "started_at": started_at,
                    "ended_at": trace_now(),
                    "duration_ms": round((perf_counter() - started) * 1000, 3),
                    "task_goal": state.get("task", ""),
                    "input_instruction": instruction,
                    "return_result": {"error": f"{type(exc).__name__}: {exc}"},
                    "task_status": "failed",
                }
            )
            raise
        payload = _result_payload(output)
        writer(
            {
                "type": "node_output",
                "node": name,
                "started_at": started_at,
                "ended_at": trace_now(),
                "duration_ms": round((perf_counter() - started) * 1000, 3),
                "task_goal": state.get("task", ""),
                "input_instruction": instruction,
                "return_result": payload,
                "output": payload,
                "task_status": "completed",
            }
        )
        # A dynamic-routing node answers with ``Command(update=..., goto=...)``;
        # only the update belongs in the state channels.
        if isinstance(output, Command):
            return replace(output, update=pack_context(output.update or {}))
        return pack_context(output)

    return observed
